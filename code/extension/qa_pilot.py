"""Independently recompute every saved validation score and fail closed on missing trials."""
import hashlib, json, time, csv
from pathlib import Path
import numpy as np
from qa_stats import ROOT,baseline

def audit(folder):
    cohort,arm,_,stamp=folder.parts[-4:]
    cfg=json.loads((folder/'config.json').read_text())
    result=json.loads((folder/'metrics_final.json').read_text())
    retrieval=json.loads((folder/'retrieval.json').read_text())
    assert retrieval and not list(folder.glob('*test*'))
    assert (cfg['cohort'],cfg['method'],cfg['seed'],cfg['epochs'],cfg['test_evaluation_count'])==(cohort,arm,11,10,0)
    split=ROOT/'data/splits'/f'{cohort}_split.json'
    assert cfg['split_sha256']==hashlib.sha256(split.read_bytes()).hexdigest()
    rows=json.loads(split.read_text(encoding='utf8'))['records']
    assert len(set(r['patient_id'] for r in rows))==len(set((r['patient_id'],r['split']) for r in rows))
    expected=[(str(r['patient_id']),str(r['record_id']),int(r['label'])) for r in rows if r['split']=='Val']
    pred=baseline.read_predictions(folder/'predictions_val.csv')
    assert list(pred[['patient_id','record_id','y_true']].itertuples(index=False,name=None))==expected
    metrics=baseline.prediction_metrics(pred,list(range(4 if cohort=='PPMI' else 3)))
    for k,v in metrics.items():
        np.testing.assert_allclose(v,result['val'][k],atol=1e-6)
    with (folder/'metrics_epoch.csv').open() as fp:
        epochs=list(csv.DictReader(fp))
    assert [int(r['epoch']) for r in epochs]==list(range(1,11))
    assert all(float(r['seconds'])>0 and np.isfinite(list(map(float,r.values()))).all() for r in epochs)
    np.testing.assert_allclose(float(epochs[-1]['val_macro_f1']),metrics['macro_f1'],atol=1e-6)
    assert all(0<result[k]<np.inf for k in ('seconds','peak_mib','shuffle_max_logit_delta'))
    return dict(cohort=cohort,arm=arm,stamp=stamp,metrics=metrics,
                epoch_seconds=sum(float(r['seconds']) for r in epochs),total_seconds=result['seconds'],
                peak_mib=result['peak_mib'],train=cfg['train'],val=cfg['val'])

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions required')
    records=[]
    for f in sorted((ROOT/'runs/extension/pilot').glob('*/*/seed_11/*/metrics_final.json')):
        records.append(audit(f.parent))
    out=ROOT/f'logs/extension/qa/pilot_{time.time_ns()}.json'
    out.write_text(json.dumps(records,indent=2))
    print(out,len(records))
    assert {(r['cohort'],r['arm']) for r in records}>={(c,m) for c in ('AIBL','PPMI') for m in 'CDEF'}
