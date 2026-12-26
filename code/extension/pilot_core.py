"""Validation-only extension. Test rows are excluded before notebook preprocessing."""
import csv, json, sys, time, tempfile, hashlib, traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def save(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def setup(args,root):
    args.start=time.perf_counter()
    args.seed,args.epochs=11,10
    args.formal=False
    args.extracted=[]
    args.split_manifest=root/f'data/splits/{args.cohort}_split.json'
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    mode='check' if args.check else 'pilot'
    args.output=root/'runs/extension'/mode/args.cohort/args.method/'seed_11'/stamp
    args.output.mkdir(parents=True,exist_ok=False)
    print(args.output,flush=True)
    sys.stdout=(args.output/'stdout.log').open('x',encoding='utf8',buffering=1)
    sys.stderr=(args.output/'stderr.log').open('x',encoding='utf8',buffering=1)
    args.temp=tempfile.TemporaryDirectory(dir=root/'logs/extension')
    args.workspace=Path(args.temp.name)
    args.query_path=args.workspace/'queries.json'
    import os, atexit
    atexit.register(os.chdir,root)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.cuda.reset_peak_memory_stats()
    rows=read(args.split_manifest)['records']
    if len({(r['patient_id'],r['split']) for r in rows})!=len({r['patient_id'] for r in rows}):
        raise ValueError('patient overlap')
    rows=[r for r in rows if r['split'] in ('Train','Val')]
    queries=read(root/f'data/queries/{args.cohort}.json')
    save(args.workspace/'queries.json',{r['filename']:queries[r['filename']] for r in rows})
    for file in sorted({r['clinical_file'] for r in rows}):
        source=root/'data/clinical/clinical_sheet_dataset'/args.cohort/file
        allowed={int(r['row_index']):r['filename'] for r in rows if r['clinical_file']==file}
        with source.open(encoding='utf-8-sig',newline='') as src,(args.workspace/file).open('w',encoding='utf8',newline='') as dst:
            records=csv.reader(src)
            writer=csv.writer(dst)
            writer.writerow(next(records))
            for idx,row in enumerate(records):
                if idx in allowed:
                    if allowed[idx] not in row: raise ValueError('row identity')
                    writer.writerow(row)

def train(args,kw,records,assets,indices):
    from clinicalKG.run.common.kg_ablation import seed_everything,predict
    from no_query import install_no_query_guard
    from task4_training import scores
    out=args.output
    train_idx,val_idx,test_idx=indices
    assert len(test_idx)==len(kw['test_loader'].dataset)
    assert bool(len(test_idx))==args.formal
    assert Counter(args.extracted)==Counter(r['filename'] for r in records)
    queries=read(assets['PATIENT_QUERY_DICT'])
    lookup=read(assets['ENTITY2ID_FILE'])
    base=np.load(assets['ENTITY_EMB_NPY'])
    names=sorted({n for q in queries.values() for n in q['input_nodes'] if n!='[PAD]'})
    assert set(names)<=set(lookup)
    ids={n:i+1 for i,n in enumerate(names)}
    cfg=dict(cohort=args.cohort,method=args.method,seed=args.seed,epochs=args.epochs,
             test_evaluation_count=0,split_sha256=sha(args.split_manifest),
             assets={k:sha(v) for k,v in assets.items()},gpu=torch.cuda.get_device_name(),
             learning_rate=kw['learning_rate'],weight_decay=kw['weight_decay'],
             source_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
    prepared={}
    splits=[('train',train_idx),('val',val_idx)]
    if args.formal: splits.append(('test',test_idx))
    for split,index in splits:
        dl=kw[split+'_loader']
        x,s,m,y=dl.dataset.tensors
        actual=s.cpu().numpy()
        expected=np.zeros(tuple(m.shape),dtype='int64')
        for j,i in enumerate(index):
            row=records[i]
            assert row['label']==y[j].item()
            nodes=queries[row['filename']]['input_nodes']
            for k,n in enumerate(nodes[:m.shape[1]]):
                if n!='[PAD]':
                    expected[j,k]=ids[n]
                    np.testing.assert_array_equal(actual[j,k],base[lookup[n]])
        np.testing.assert_array_equal(m.cpu().numpy(),expected==0)
        cfg[split]=dict(n=len(index),nonempty=int((expected>0).any(1).sum()),batch=dl.batch_size)
        prepared[split]=(x,expected,m,y)
    save(out/'config.json',cfg)
    if args.check:
        save(out/'check.json',dict(status='PASS',seconds=time.perf_counter()-args.start))
        return
    import graph
    start=time.perf_counter()
    vectors=graph.prepare(args.cohort,args.method,names,out,anchors=sorted({n for i in train_idx for n in queries[records[i]["filename"]]["input_nodes"] if n!="[PAD]"}))
    cfg['graph_seconds']=time.perf_counter()-start
    table=torch.tensor(np.stack([np.zeros_like(vectors[names[0]])]+[vectors[n] for n in names]),dtype=torch.float32,device=kw['device'])
    assert table.isfinite().all()
    cfg['table_sha256']=hashlib.sha256(table.cpu().numpy().tobytes()).hexdigest()
    loaders={}
    for key,(x,seq,m,y) in prepared.items():
        ds=TensorDataset(x,table[seq],m,y)
        loaders[key]=DataLoader(ds,batch_size=cfg[key]['batch'],shuffle=key=='train',generator=torch.Generator().manual_seed(args.seed))
    seed_everything(args.seed)
    class Fusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.core=install_no_query_guard(kw['make_model']())
            self.project=nn.Linear(table.shape[1],base.shape[1])
        def forward(self,x,seq,mask):
            projected=self.project(seq).masked_fill(mask.bool().unsqueeze(-1),0.)
            return self.core(x,projected,mask)
    model=Fusion().to(kw['device'])
    cfg['parameters']=sum(p.numel() for p in model.parameters())
    cfg['trainable']=sum(p.numel() for p in model.parameters() if p.requires_grad)
    save(out/'config.json',cfg)
    optimizer=torch.optim.Adam(model.parameters(),lr=kw['learning_rate'],weight_decay=kw['weight_decay'])
    loss=nn.CrossEntropyLoss()
    torch.cuda.synchronize()
    with (out/'metrics_epoch.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('epoch train_loss val_loss train_accuracy val_accuracy val_macro_f1 val_auc seconds'.split())
        for epoch in range(1,args.epochs+1):
            start=time.perf_counter()
            tr=kw['train_epoch'](model,loaders['train'],optimizer,loss,kw['device'])
            va=kw['validate_epoch'](model,loaders['val'],loss,kw['device'])
            torch.cuda.synchronize()
            vals=[epoch,tr[0],va[0],tr[5],va[5],va[2],va[1],time.perf_counter()-start]
            if not np.isfinite(vals).all(): raise FloatingPointError(vals)
            writer.writerow(vals)
            f.flush()
    labels,probs=predict(model,loaders['val'],kw['device'])
    np.testing.assert_array_equal(labels,[records[i]['label'] for i in val_idx])
    with (out/'predictions_val.csv').open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['patient_id','record_id','y_true','y_pred']+[f'prob_{i}' for i in range(probs.shape[1])])
        for i,y,p in zip(val_idx,labels,probs):
            writer.writerow([records[i]['patient_id'],records[i]['record_id'],int(y),int(p.argmax()),*map(float,p)])
    model.eval()
    with torch.no_grad():
        x,s,m,_=loaders['val'].dataset.tensors
        delta=(model(x,s,m)-model(x,s.roll(1,0),m)).abs().max().item()
        if not delta>0:raise RuntimeError('No knowledge effect')
    torch.save(model.state_dict(),out/'model_last.pt')
    result=dict(val=scores(labels,probs),shuffle_max_logit_delta=delta)
    if args.formal:
        from formal import test_once
        result['test']=test_once(args,model,loaders['test'],kw['device'],records,test_idx,cfg)
    result.update(seconds=time.perf_counter()-args.start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    save(out/'metrics_final.json',result)


