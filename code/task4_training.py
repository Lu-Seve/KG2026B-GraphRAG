"""Fixed-label training/export; independent test is evaluated exactly once."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score,f1_score,precision_score,roc_auc_score

def scores(y,p):
    labels=list(range(p.shape[1])); pred=p.argmax(axis=1)
    return {'accuracy':float(accuracy_score(y,pred)), 'macro_f1':float(f1_score(y,pred,labels=labels,average='macro',zero_division=0)),
            'precision':float(precision_score(y,pred,labels=labels,average='macro',zero_division=0)),
            'auc':float(roc_auc_score(y,p,multi_class='ovr',labels=labels,average='macro'))}

def run_final(args,kw,records,val_idx,test_idx,assets):
    from clinicalKG.run.common.kg_ablation import seed_everything,predict
    seed_everything(args.seed)
    train=kw['train_loader']
    train=DataLoader(train.dataset,batch_size=train.batch_size,shuffle=True,num_workers=0,
                     generator=torch.Generator().manual_seed(args.seed))
    model=kw['make_model']()
    optimizer=torch.optim.Adam(model.parameters(),lr=kw['learning_rate'],weight_decay=kw['weight_decay'])
    criterion=torch.nn.CrossEntropyLoss()
    config={'cohort':args.cohort,'method':args.method,'seed':args.seed,'epochs':args.epochs,
            'class_labels':list(range(4 if args.cohort=='PPMI' else 3)),
            'cnn_seed':2026,'cnn_mode':'fixed random initialization; eval; frozen',
            'determinism':{'cudnn_deterministic':bool(torch.backends.cudnn.deterministic),
                           'cudnn_benchmark':bool(torch.backends.cudnn.benchmark),
                           'deterministic_algorithms':bool(torch.are_deterministic_algorithms_enabled())},
            'runtime':{'device':str(kw['device']),'torch':str(torch.__version__),
                       'mha_fastpath':bool(torch.backends.mha.get_fastpath_enabled()),
                       'mkldnn_enabled':bool(torch.backends.mkldnn.enabled)},
            'test_evaluation_count':0,'model_selection':'final_epoch','evaluation_split':'test',
            'split_sha256':hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
            'assets':{k:{'path':str(v),'sha256':hashlib.sha256(v.read_bytes()).hexdigest()} for k,v in assets.items()},
            'classifier_path':'same PrimeKGL notebook for both arms','evaluation':'test once after epoch 200',
            'learning_rate':kw['learning_rate'],'weight_decay':kw['weight_decay']}
    code_root=Path(__file__).resolve().parent
    source_files=[code_root/name for name in ('train_archived_demrkg.py','task4_training.py','no_query.py','zip_mri.py')]
    source_files += [code_root/f'upstream/clinicalKG/PrimeKGL/{args.cohort}/{args.cohort}_model.py',
                     code_root/f'upstream/clinicalKG/PrimeKGL/{args.cohort}/{args.cohort}三模态+PrimeKG.ipynb']
    config['source_sha256']={str(p.relative_to(code_root.parent)).replace(chr(92),'/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    config['empty_query_policy']='zero knowledge context; no fabricated entity'
    config['transform_fit']='Train only; frozen split manifest'
    (args.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    history={k:[] for k in ('train_loss','val_loss','train_accuracy','val_accuracy','val_macro_f1','val_auc')}
    with (args.output/'metrics_epoch.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['epoch',*history])
        for epoch in range(1,args.epochs+1):
            tr=kw['train_epoch'](model,train,optimizer,criterion,kw['device'])
            va=kw['validate_epoch'](model,kw['val_loader'],criterion,kw['device'])
            vals=[tr[0],va[0],tr[5],va[5],va[2],va[1]]
            if not np.isfinite(vals).all(): raise FloatingPointError('Nonfinite epoch metrics')
            for key,value in zip(history,vals): history[key].append(float(value))
            writer.writerow([epoch,*vals]); f.flush()
            print(f'epoch={epoch}/200 train_loss={tr[0]:.6f} val_macro_f1={va[2]:.6f}',flush=True)
    torch.save({'model_state_dict':model.state_dict(),'epoch':args.epochs,'config':config},args.output/'model_last.pt')
    results={}
    for split,idx in [('val',val_idx),('test',test_idx)]:
        y,p=predict(model,kw[split+'_loader'],kw['device'])
        if len(y)!=len(idx) or not np.array_equal(y,[records[i]['label'] for i in idx]): raise ValueError('Prediction identity/order differs')
        with (args.output/f'predictions_{split}.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['patient_id','record_id','y_true','y_pred',*[f'prob_{i}' for i in range(p.shape[1])]])
            for i,label,probs in zip(idx,y,p): w.writerow([records[i]['patient_id'],records[i]['record_id'],int(label),int(probs.argmax()),*map(float,probs)])
        results[split]=scores(y,p)
    (args.output/'metrics_final.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    config['test_evaluation_count']=1
    (args.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    torch.save({'model_state_dict':model.state_dict(),'epoch':args.epochs,'config':config},args.output/'model_last.pt')
    print(json.dumps(results),flush=True)
    return [results],{'model':model,'labels':y,'probabilities':p,'history':dict(history,train_auc=[],val_auc=history['val_auc'])}
