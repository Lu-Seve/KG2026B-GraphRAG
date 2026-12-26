"""Saved-probability analysis. Never constructs a model or an inference loader."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import recall_score

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
import analyze_results as baseline


def permutation(frames, labels, n=10000, seed=20261224):
    """Swap entire patient blocks across both arms and all seeds at once."""
    base=frames[baseline.METHODS[0],baseline.SEEDS[0]]
    ids=['patient_id','record_id','y_true']
    patients, index=np.unique(base.patient_id, return_inverse=True)
    shape=(2,5,len(labels),len(labels))
    counts=np.zeros((len(patients),*shape),dtype=np.int64)
    for i,arm in enumerate(baseline.METHODS):
        for j,s in enumerate(baseline.SEEDS):
            f=frames[arm,s]
            if not base[ids].equals(f[ids]):
                raise ValueError("Pairing mismatch")
            np.add.at(counts[:,i,j],(index,f.y_true.to_numpy(),f.y_pred.to_numpy()),1)
    total=counts.sum(axis=0)
    delta=(counts[:,::-1]-counts).reshape(len(patients),-1)
    def effect(c):
        return np.abs(np.diff(baseline.fixed_macro_f1(c).mean(axis=-1),axis=-1))
    observed=effect(total)
    rng=np.random.default_rng(seed)
    extreme=0
    for offset in range(0,n,128):
        swap=rng.integers(0,2,size=(min(n-offset,128),len(patients)))
        sample=total+(swap@delta).reshape(-1,*shape)
        extreme+=np.count_nonzero(effect(sample)>=observed-1e-14)
    return (1+extreme)/(1+n)


def holm(values):
    order=np.argsort(values)
    corrected=np.empty(len(values))
    corrected[order]=np.minimum(1,np.maximum.accumulate(np.asarray(values)[order]*np.arange(len(values),0,-1)))
    return corrected


def compare(cohort, left, right):
    labels=list(range(4 if cohort=='PPMI' else 3))
    frames={}
    scores=[]
    for arm,path in zip(baseline.METHODS,(left,right)):
        for s in baseline.SEEDS:
            folder=path/f'seed_{s}'
            if path.name!='DemRKGL':
                import hashlib
                receipts=list(folder.glob('*/qa_pass.json'))
                if len(receipts)!=1:
                    raise ValueError(f'Expected a unique receipt for {folder}')
                receipt=json.loads(receipts[0].read_text())
                folder=receipts[0].parent
                assert (receipt['status'],receipt['cohort'],receipt['method'],receipt['seed'])==('PASS',cohort,path.name,s)
                for name,digest in receipt['files'].items():
                    assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest
            f=baseline.read_predictions(folder/'predictions_test.csv')
            metrics=baseline.prediction_metrics(f,labels)
            metrics['recall']=recall_score(f.y_true,f.y_pred,labels=labels,average=None,zero_division=0).tolist()
            scores.append(dict(folder=str(path),seed=s,**metrics))
            frames[arm,s]=f
    return dict(cohort=cohort,per_seed=scores,p=permutation(frames,labels),
                **baseline.paired_patient_bootstrap(frames,labels))


if __name__=='__main__':
    if not __debug__:raise RuntimeError("Assertions required")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('formal',type=Path,help='Audited tree: cohort/method/seed_N')
    cli.add_argument('--control',choices=['DemRKGL','D','E','F'],default='DemRKGL')
    cli.add_argument('--out',required=True,type=Path)
    args=cli.parse_args()
    control=ROOT/'runs' if args.control=='DemRKGL' else args.formal
    results=[compare(c,control/c/args.control,args.formal/c/'C') for c in baseline.COHORTS]
    if args.control=='DemRKGL':
        for row,p in zip(results,holm([r['p'] for r in results])):
            row['holm_p']=float(p)
    with args.out.open('x',encoding='utf8') as fp:
        json.dump(dict(direction='C minus '+args.control,results=results),fp,indent=2,allow_nan=False)

