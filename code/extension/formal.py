"""Formal matrix entry point. Never repeat a started test."""
import argparse, csv, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))

def setup(args):
    from pilot_core import read
    import torch
    from datetime import datetime
    args.start=time.perf_counter()
    args.epochs=200
    args.extracted=[]
    args.check=False
    args.formal=True
    args.split_manifest=ROOT/f'data/splits/{args.cohort}_split.json'
    args.workspace=ROOT/'data/clinical/clinical_sheet_dataset'/args.cohort
    args.query_path=ROOT/f'data/queries/{args.cohort}.json'
    parent=ROOT/f'runs/extension/formal/{args.cohort}/{args.method}/seed_{args.seed}'
    args.lock=parent/'test.started'
    if args.lock.exists() or any(parent.glob('*/predictions_test.csv')):
        raise RuntimeError('Refusing repeated test')
    if (args.cohort,args.method,args.seed)!=('AIBL','C',11):
        gate=ROOT/'runs/extension/formal/AIBL/C/seed_11'
        if not any(gate.glob('*/qa_pass.json')):
            raise RuntimeError('AIBL C 11 acceptance missing')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    args.output=parent/stamp
    args.output.mkdir(parents=True,exist_ok=False)
    print(args.output,flush=True)
    sys.stdout=(args.output/'stdout.log').open('x',encoding='utf8',buffering=1)
    sys.stderr=(args.output/'stderr.log').open('x',encoding='utf8',buffering=1)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.cuda.reset_peak_memory_stats()
    rows=read(args.split_manifest)['records']
    if len({(r['patient_id'],r['split']) for r in rows})!=len({r['patient_id'] for r in rows}):
        raise ValueError('patient overlap')

def test_once(args,model,loader,device,records,idx,cfg):
    from clinicalKG.run.common.kg_ablation import predict
    from task4_training import scores
    from pilot_core import save
    import numpy as np
    assert args.epochs==200 and len(idx)>0
    with args.lock.open('x') as lock:
        lock.write(args.output.name)
    labels,probs=predict(model,loader,device)
    np.testing.assert_array_equal(labels,[records[i]['label'] for i in idx])
    with (args.output/'predictions_test.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['patient_id','record_id','y_true','y_pred']+[f'prob_{i}' for i in range(probs.shape[1])])
        for i,y,p in zip(idx,labels,probs):
            writer.writerow([records[i]['patient_id'],records[i]['record_id'],int(y),int(p.argmax()),*map(float,p)])
    cfg['test_evaluation_count']=1
    save(args.output/'config.json',cfg)
    return scores(labels,probs)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',required=True,choices=('NACC','ADNI','AIBL','PPMI'))
    p.add_argument('--method',required=True,choices=list('CDEF'))
    p.add_argument('--seed',required=True,type=int,choices=(11,23,37,51,67))
    args=p.parse_args()
    setup(args)
    from pilot import execute
    execute(args)
