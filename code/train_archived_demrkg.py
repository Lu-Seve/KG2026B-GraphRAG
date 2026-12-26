"""Unified PrimeKGL notebook path for both graph arms; final-test export adapter."""
from pathlib import Path
import argparse, ast, csv, hashlib, json, os, sys
if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
SEEDS = (11,23,37,51,67)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',required=True,choices=('NACC','ADNI','AIBL','PPMI'))
    p.add_argument('--method',required=True,choices=('PrimeKGL','DemRKGL'))
    p.add_argument('--seed',required=True,type=int,choices=SEEDS)
    p.add_argument('--epochs',type=int,default=200,choices=(200,))
    p.add_argument('--split-manifest',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    os.environ['CLINICALKG_PROJECT_ROOT']=str(ROOT/'data/clinical/clinical_sheet_dataset')
    os.environ['CLINICALKG_SEED_COUNT']='5'
    os.environ['KG_ABLATION_SEEDS']=str(args.seed)
    os.environ['MPLBACKEND']='Agg'
    sys.path.insert(0,str(ROOT/'code/upstream'))
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from clinicalKG.run.common import config, experiment_split, kg_ablation
    from clinicalKG.run.common.classification_worker import training_cells, adapt_source
    from zip_mri import ZipMRIDataset
    manifest=json.loads(args.split_manifest.read_text(encoding='utf-8'))
    if manifest['cohort']!=args.cohort or manifest['split_unit']!='patient':
        raise ValueError('Wrong split manifest')
    records=manifest['records']
    graph=ROOT/'graphs'/('full_primekg' if args.method=='PrimeKGL' else 'refined/'+args.cohort)
    assets={'ENTITY_EMB_NPY':graph/'PrimeKG-Embeddings.npy','ENTITY2ID_FILE':graph/'PrimeKG-Entity2ID.json',
            'PATIENT_QUERY_DICT':ROOT/'data/queries'/f'{args.cohort}.json'}
    for path in assets.values():
        if not path.is_file(): raise FileNotFoundError(path)
    args.output.mkdir(parents=True,exist_ok=True)
    previous=[p.name for p in args.output.iterdir() if p.name not in ('stdout.log','stderr.log')]
    if previous:raise FileExistsError(f'Existing run artifacts require preservation before rerun: {previous}')
    if (args.output/'predictions_test.csv').exists(): raise FileExistsError('Test already evaluated; preserve evidence before rerunning')
    def indices(dataset,labels,root=None):
        if dataset!=args.cohort or len(labels)!=len(records): raise ValueError('Cohort/order length differs')
        if not np.array_equal(np.asarray(labels),[r['label'] for r in records]): raise ValueError('Label order differs')
        return tuple(np.asarray([i for i,r in enumerate(records) if r['split']==s],dtype=int) for s in ('Train','Val','Test'))
    experiment_split.cohort_frame=lambda dataset,root=None: pd.DataFrame({'_label':[r['label'] for r in records]})
    experiment_split.cohort_indices=indices
    experiment_split.original_record_indices=lambda labels: indices(args.cohort,labels)
    def resolve(dataset,graph_name,filename):
        if 'Embeddings' in filename: return str(assets['ENTITY_EMB_NPY'])
        if 'Entity2ID' in filename: return str(assets['ENTITY2ID_FILE'])
        if 'Entities' in filename: return str(assets['PATIENT_QUERY_DICT'])
        raise ValueError(filename)
    config.resolve_graph_asset=resolve
    def extract(*values,**kwargs):
        ds=ZipMRIDataset(ROOT,args.cohort)
        if isinstance(values[0],list):
            names=[Path(v).name for v in values[0]]
            lookup={r['filename']:r for r in ds.rows}
            ds.rows=[lookup[n] for n in names]
        else:
            ds.rows=[r for r in ds.rows if r['clinical_file'].casefold()==str(values[1]).casefold()]
        loader=DataLoader(ds,batch_size=4,shuffle=False,num_workers=0)
        net=namespace['nii']; outputs=[]
        with torch.no_grad():
            for batch in loader: outputs.append(net(batch.to(namespace['device'])).detach().cpu())
        return torch.cat(outputs)
    def exists(path):
        return Path(path).name in {r['filename'] for r in records} or Path(path).exists()
    def run(**kw):
        from task4_training import run_final
        from no_query import install_no_query_guard
        original_make=kw['make_model']
        kw['make_model']=lambda:install_no_query_guard(original_make())
        train_idx,val_idx,test_idx=indices(args.cohort,[r['label'] for r in records])
        return run_final(args,kw,records,val_idx,test_idx,assets)
    kg_ablation.run_ablation=run
    os.chdir(ROOT/'data/clinical/clinical_sheet_dataset'/args.cohort)
    namespace={'__name__':'__main__','__file__':str(config.notebook_path(args.cohort,'PrimeKG')),
               '_task4_extract':extract,'_task4_exists':exists}
    for cell,source in training_cells(args.cohort,'PrimeKG'):
        if args.cohort=='PPMI': source=source.replace('[:120]', '[:]')
        tree=adapt_source(source,args.cohort,'PrimeKG')
        # Preserve the all-padding indicator until the explicit zero-context guard.
        tree.body=[n for n in tree.body if not (isinstance(n,ast.Assign) and any(isinstance(t,ast.Subscript) and isinstance(t.value,ast.Name) and t.value.id=='kg_mask' and 'all_padded_idx' in ast.unparse(t) for t in n.targets))]
        for node in ast.walk(tree):
            if args.cohort=='PPMI' and isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='get_patient_embedding_seq' and node.args and isinstance(node.args[0],ast.Name) and node.args[0].id=='pid':
                node.args[0]=ast.parse('r.iloc[1]',mode='eval').body
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in assets:
                node.value=ast.Constant(str(assets[node.targets[0].id]))
            if isinstance(node,ast.FunctionDef) and node.name in ('extract_mri_features','extract_mri_features_from_list'):
                node.body=ast.parse('return _task4_extract('+','.join(a.arg for a in node.args.args)+')').body
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Attribute) and isinstance(node.func.value.value,ast.Name) and node.func.value.value.id=='os' and node.func.value.attr=='path' and node.func.attr=='exists':
                node.func=ast.Name(id='_task4_exists',ctx=ast.Load())
        print(f'Unified PrimeKGL path {args.cohort}/{args.method} cell {cell}',flush=True)
        exec(compile(ast.fix_missing_locations(tree),str(namespace['__file__'])+f':cell{cell}','exec'),namespace)

if __name__=='__main__': main()



