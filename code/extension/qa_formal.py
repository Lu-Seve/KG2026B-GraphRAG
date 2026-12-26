"""Audit one completed timestamp directory. No inference, no training."""
import hashlib, json, sys, csv
from pathlib import Path
import numpy as np
from qa_stats import ROOT, baseline


def digest(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()


def audit(folder):
    cohort,arm,seed_name,stamp=folder.relative_to(ROOT/'runs/extension/formal').parts
    seed=int(seed_name.removeprefix('seed_'))
    assert cohort in baseline.COHORTS and arm in list('CDEF') and seed in baseline.SEEDS
    cfg=json.loads((folder/'config.json').read_text())
    result=json.loads((folder/'metrics_final.json').read_text())
    retrieval=json.loads((folder/'retrieval.json').read_text())
    assert (cfg['cohort'],cfg['method'],cfg['seed'],cfg['epochs'],cfg['test_evaluation_count'])==(cohort,arm,seed,200,1)
    split=ROOT/'data/splits'/f'{cohort}_split.json'
    original=json.loads((ROOT/'logs/extension/qa/original_sha256.json').read_text())
    assert cfg['split_sha256']==digest(split)==original[split.relative_to(ROOT).as_posix()]
    rows=json.loads(split.read_text(encoding='utf8'))['records']
    assert len(set(r['patient_id'] for r in rows))==len(set((r['patient_id'],r['split']) for r in rows))
    query=ROOT/f'data/queries/{cohort}.json'
    assert digest(query)==original[query.relative_to(ROOT).as_posix()]
    queries=json.loads(query.read_text(encoding='utf8'))
    names=sorted({n for r in rows if r['split']=='Train' for n in queries[r['filename']]['input_nodes'] if n!='[PAD]'})
    assert hashlib.sha256(json.dumps(names).encode()).hexdigest()==retrieval['anchors_hash']
    assert retrieval['graph_hash']==digest(ROOT/f'graphs/refined/{cohort}/edges.csv')
    assert retrieval['arm']==arm and retrieval['cohort']==cohort
    if arm=='D':assert retrieval['two_hop_paths']==0
    if arm in ('C','E'):assert retrieval['two_hop_paths']>0
    for tag in ('test','val'):
        expected=[(str(r['patient_id']),str(r['record_id']),int(r['label'])) for r in rows if r['split']==tag.title()]
        pred=baseline.read_predictions(folder/f'predictions_{tag}.csv')
        assert list(pred[['patient_id','record_id','y_true']].itertuples(index=False,name=None))==expected
        metrics=baseline.prediction_metrics(pred,list(range(4 if cohort=='PPMI' else 3)))
        for k,v in metrics.items():
            np.testing.assert_allclose(v,result[tag][k],atol=1e-6)
    with (folder/'metrics_epoch.csv').open() as fp:
        epochs=list(csv.DictReader(fp))
    assert [int(r['epoch']) for r in epochs]==list(range(1,201))
    assert all(float(r['seconds'])>0 and np.isfinite(list(map(float,r.values()))).all() for r in epochs)
    np.testing.assert_allclose(float(epochs[-1]['val_macro_f1']),metrics['macro_f1'],atol=1e-6)
    assert all(0<result[k]<np.inf for k in ('seconds','peak_mib'))
    files=('metrics_epoch.csv','metrics_final.json','predictions_val.csv','predictions_test.csv',
           'model_last.pt','retrieval.json','config.json')
    return dict(status='PASS',cohort=cohort,method=arm,seed=seed,stamp=stamp,
                files={f:digest(folder/f) for f in files})


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    folder=Path(sys.argv[1]).resolve()
    report=audit(folder)
    target=folder/'qa_pass.json'
    if target.exists():
        assert json.loads(target.read_text())==report
    else:
        with target.open('x') as fp:json.dump(report,fp,indent=2)
    print('PASS',target)
