"""Single GPU queue for the five preregistered 50-epoch graph assets."""
from pathlib import Path
import argparse,ctypes,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from gpu_lock import gpu_lock
STATE=ROOT/'logs/pretraining_queue_state.json'

def save(value):
    tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');tmp.replace(STATE)

def alive(pid):
    k=ctypes.windll.kernel32;k.OpenProcess.restype=ctypes.c_void_p
    handle=k.OpenProcess(0x1000,False,pid)
    if not handle:return False
    code=ctypes.c_ulong();k.GetExitCodeProcess(ctypes.c_void_p(handle),ctypes.byref(code));k.CloseHandle(ctypes.c_void_p(handle))
    return code.value==259

def complete(graph):
    folder=ROOT/'graphs'/('full_primekg' if graph=='full' else 'refined/'+graph)
    state=folder/'PrimeKG-TrainingState.json'
    if not state.exists():return False
    x=json.loads(state.read_text(encoding='utf-8'))
    return x.get('completed_epochs')==50 and x.get('reason')=='complete'

def main():
    p=argparse.ArgumentParser();p.add_argument('--existing-full-pid',type=int);args=p.parse_args()
    lock=ROOT/'logs/pretraining_queue.lock'
    if lock.exists():
        owner=int(lock.read_text(encoding='utf-8').strip())
        if alive(owner):raise RuntimeError(f'Pretraining queue already active PID {owner}')
        lock.unlink()  # Reclaim only a dead owner; live/reused PIDs are conservative blockers.
    with lock.open('x',encoding='utf-8') as f:f.write(str(os.getpid()))
    guard=gpu_lock(ROOT,role='pretraining_queue')
    guard.__enter__()
    try:
        if args.existing_full_pid:
            save({'status':'RUNNING','graph':'full','worker_pid':os.getpid(),'child_pid':args.existing_full_pid})
            while alive(args.existing_full_pid):time.sleep(5)
            if not complete('full'):raise RuntimeError('Existing full pretraining ended before 50 epochs; inspect log and resume queue')
        for graph in ['full','NACC','ADNI','AIBL','PPMI']:
            if complete(graph):continue
            folder=ROOT/'graphs'/('full_primekg' if graph=='full' else 'refined/'+graph)
            command=[sys.executable,str(ROOT/'code/pretrain_graphs.py'),'--graph',graph]
            if (folder/'PrimeKG-DistMult-last.pt').exists():command.append('--resume')
            log=ROOT/'logs'/('unattended_PrimeKG.log' if graph=='full' else 'unattended_DemRKG_'+graph+'.log')
            with log.open('a',encoding='utf-8') as f:
                child=subprocess.Popen(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                save({'status':'RUNNING','graph':graph,'worker_pid':os.getpid(),'child_pid':child.pid})
                code=child.wait()
            if code or not complete(graph):raise RuntimeError(f'{graph} pretraining failed exit={code}; inspect {log}')
        save({'status':'COMPLETE','graphs':['full','NACC','ADNI','AIBL','PPMI'],'worker_pid':os.getpid()})
    except Exception as e:
        save({'status':'FAILED','error':str(e),'worker_pid':os.getpid()});raise
    finally:
        guard.__exit__(None,None,None)
        lock.unlink(missing_ok=True)

if __name__=='__main__':main()
