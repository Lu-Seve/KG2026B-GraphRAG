"""Validation timing only. Reuse notebook adapter with no optimization or test inputs."""
import os,sys,time,json,inspect
import numpy as np
import torch
from torch import nn
import graph,pilot,pilot_core
from graph import ROOT
from pilot_core import read,save
from no_query import install_no_query_guard
from zip_mri import ZipMRIDataset

class Fusion(nn.Module):
    def __init__(self,core,width):
        super().__init__()
        self.core=core
        self.project=nn.Linear(width,128)
    def forward(self,x,s,m):
        return self.core(x,self.project(s).masked_fill(m.unsqueeze(-1),0.),m)

def measure(step,n,b):
    times=[]
    for i in range(30+600):
        ix=[(j+i*b)%n for j in range(b)]
        torch.cuda.synchronize()
        start=time.perf_counter()
        p=step(ix)
        torch.cuda.synchronize()
        if i>=30:
            times.append((time.perf_counter()-start)*1000)
    assert p.isfinite().all()
    runs=np.array(times).reshape(3,200)
    return dict(median_ms=np.median(times),p95_ms=np.percentile(times,95),
                records_s=b*1000/np.mean(times),rounds_records_s=list(b*1000/runs.mean(1)),ms=times)

def namespace():
    for frame in inspect.stack():
        if 'nii' in frame.frame.f_globals:
            return frame.frame.f_globals
    raise ValueError('notebook not found')

def prepare_table(c,a,names,anchors,out):
    if a in 'AB':
        base=ROOT/'graphs'/('full_primekg' if a=='A' else 'refined/'+c)
        mapping=read(base/'PrimeKG-Entity2ID.json')
        values=np.load(base/'PrimeKG-Embeddings.npy')
        return {n:values[mapping[n]] for n in names}
    return graph.prepare(c,a,names,out,anchors)

@torch.no_grad()
def benchmark(args,kw,records,assets,indices):
    c=args.cohort
    train,val,test=indices
    assert not len(test)
    q=read(assets['PATIENT_QUERY_DICT'])
    nodes=lambda i:[v for v in q[records[i]['filename']]['input_nodes'] if v!='[PAD]']
    anchors=sorted({v for i in train for v in nodes(i)})
    names=sorted({v for i in val for v in nodes(i)})
    raw=ZipMRIDataset(ROOT,c)
    lookup={r['filename']:i for i,r in enumerate(raw.rows)}
    volumes=torch.stack([raw[lookup[records[i]['filename']]] for i in val])
    ns=namespace()
    cnn=ns['nii'].eval()
    x,_,mask,_=kw['val_loader'].dataset.tensors
    x,mask=x.cuda(),mask.cuda().bool()
    example=cnn(volumes[:4].cuda())
    offset=min(range(x.shape[1]-63),key=lambda k:(x[:4,k:k+64]-example).abs().max().item())
    torch.testing.assert_close(x[:4,offset:offset+64],example,rtol=.001,atol=.001)
    ids={n:i+1 for i,n in enumerate(names)}
    seq=torch.zeros_like(mask,dtype=torch.long)
    for j,i in enumerate(val):
        for k,v in enumerate(q[records[i]['filename']]['input_nodes'][:mask.shape[1]]):
            if v!='[PAD]': seq[j,k]=ids[v]
    assert torch.equal(seq==0,mask)
    original=graph.MODEL
    for a in os.getenv('BENCH_ARMS','ABCDEF'):
        out=args.output/a
        out.mkdir()
        graph.MODEL=out/'qwen'
        graph.MODEL.mkdir()
        for path in original.iterdir():
            (graph.MODEL/path.name).hardlink_to(path)
        result=dict(cohort=c,arm=a,n=len(val),gpu=torch.cuda.get_device_name(),offset=offset)
        for mode in ['cold','warm']:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t=time.perf_counter()
            values=prepare_table(c,a,names,anchors,out/mode)
            table=torch.tensor(np.stack([np.zeros_like(values[names[0]])]+[values[n] for n in names]),device='cuda')
            torch.cuda.synchronize()
            result[mode+'_seconds']=time.perf_counter()-t
            result[mode+'_peak_mib']=torch.cuda.max_memory_allocated()/2**20
        core=install_no_query_guard(kw['make_model']())
        if a in 'AB':
            model=core
            ck=ROOT/'runs'/c/('PrimeKGL' if a=='A' else 'DemRKGL')/'seed_11/model_last.pt'
            state=torch.load(ck,map_location='cpu',weights_only=True)['model_state_dict']
        else:
            model=Fusion(core,table.shape[1])
            ck=sorted((ROOT/'runs/extension/pilot'/c/a/'seed_11').glob('*/model_last.pt'))[-1]
            state=torch.load(ck,map_location='cpu',weights_only=True)
        model.load_state_dict(state)
        model.cuda().eval()
        result['checkpoint']=ck.relative_to(ROOT).as_posix()
        result['parameters']=sum(p.numel() for p in model.parameters())
        embedded=table[seq]
        def classifier(ix):
            return model(x[ix],embedded[ix],mask[ix]).softmax(-1)
        def pipeline(ix):
            features=x[ix]
            features[:,offset:offset+64]=cnn(volumes[ix].cuda())
            return model(features,table[seq[ix]],mask[ix]).softmax(-1)
        torch.testing.assert_close(classifier([0]),pipeline([0]),rtol=.001,atol=.001)
        torch.cuda.reset_peak_memory_stats()
        for label,step in [('classifier',classifier),('pipeline',pipeline)]:
            for batch in [1,4]:
                result[f'{label}_{batch}']=measure(step,len(val),batch)
        result['online_peak_mib']=torch.cuda.max_memory_allocated()/2**20
        save(out/'timing.json',result)
        print('completed',a,flush=True)
        del model,core,embedded,table
        torch.cuda.empty_cache()

def setup(args,root):
    args.method='benchmark'
    original_setup(args,root)

if __name__=='__main__':
    os.environ['HF_HOME']=str(ROOT/'graphs/extension/hf')
    os.environ['HF_HUB_OFFLINE']='1'
    original_setup=pilot_core.setup
    pilot_core.setup=setup
    pilot_core.train=benchmark
    sys.argv.extend(['--method','C'])
    pilot.main()
