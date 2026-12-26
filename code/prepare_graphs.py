"""Reuse official notebook seed/refinement/query algorithms without training."""
from pathlib import Path
import ast, csv, json, os, sys
if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[1]
os.environ['CLINICALKG_PROJECT_ROOT']=str(ROOT/'data/clinical/clinical_sheet_dataset')
os.environ['CLINICALKG_RAW_KG']=str(ROOT/'graphs/full_primekg/kg.csv')
sys.path.insert(0,str(ROOT/'code/upstream'))

def execute(path,index,namespace,overrides):
    book=json.loads(path.read_text(encoding='utf-8'))
    source=''.join(book['cells'][index]['source'])
    tree=ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and node.value=='kg.csv':
            node.value=str(ROOT/'graphs/full_primekg/kg.csv')
        if 'Step3-Build-PPMI' in path.name and isinstance(node,ast.FunctionDef) and node.name=='get_pid':
            node.body=ast.parse("return str(row.get('filename',row.iloc[1])).strip()").body
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in overrides:
            node.value=ast.Constant(str(overrides[node.targets[0].id]))
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='list' and len(node.args)==1 and isinstance(node.args[0],ast.Call) and isinstance(node.args[0].func,ast.Name) and node.args[0].func.id=='set':
            node.func.id='sorted'
    exec(compile(ast.fix_missing_locations(tree),str(path)+f':cell{index}','exec'),namespace)

def prepare(cohort, resume=False):
    import numpy as np,pandas as pd
    from clinicalKG.run.common import experiment_split as splits
    from clinicalKG.run.common.paths import raw_primekg_path, asset_path
    manifest=json.loads((ROOT/f'data/splits/{cohort}_split.json').read_text(encoding='utf-8'))
    assignments={r['patient_id']:r['split'] for r in manifest['records']}
    def training_rows(dataset,frame):
        return np.array([assignments.get(p)=='Train' for p in splits.patient_ids(dataset,frame)])
    def export(dataset,destination=None):
        frame=pd.DataFrame([{'PatientID':r['patient_id'],'Label':r['label'],'Split':r['split']} for r in manifest['records']])
        if destination: frame.to_csv(destination,index=False)
        return frame
    splits.training_rows=training_rows
    splits.export_manifest=export
    out=ROOT/'graphs/refined'/cohort
    out.mkdir(parents=True,exist_ok=True)
    seed=out/f'{cohort}_Seed_DementiaHKG.csv'
    base=ROOT/'code/demrkg_upstream/clinicalKG/KAMT_DemRKG'/cohort
    common={'__name__':'__main__','WORK_DIR':out,'DATASET_DIR':ROOT/'data/clinical/clinical_sheet_dataset'/cohort,
            'DATASET':cohort,'CLINICALKG_ROOT':ROOT/'code/upstream/clinicalKG',
            'SHARED_PRIMEKG':ROOT/'graphs/full_primekg','raw_primekg_path':raw_primekg_path,'asset_path':asset_path}
    if not resume or not seed.exists(): execute(base/f'{cohort}_KAMT_DemRKG_seed_mapping.ipynb',2,dict(common),{'OUTPUT_CSV_PATH':seed})
    if not seed.exists(): raise FileNotFoundError(seed)
    namespace=dict(common)
    if not resume or not (out/'edges.csv').exists(): execute(base/f'{cohort}_KAMT_DemRKG_build.ipynb',2,namespace,{'OUTPUT_HKG_PATH':out/'edges.csv'})
    if not (out/'edges.csv').exists(): raise FileNotFoundError(out/'edges.csv')
    query=ROOT/'data/queries'/f'{cohort}.json';query.parent.mkdir(parents=True,exist_ok=True)
    mapping=ROOT/'code/upstream/clinicalKG/PrimeKGL'/cohort/f'Step3-Build-{cohort}-PrimeKG.ipynb'
    execute(mapping,3,dict(common),{'SEED_CSV_PATH':seed,'OUTPUT_DICT_PATH':query,
                                  'OUTPUT_SPLIT_PATH':out/'mapping_split.csv',
                                  'OUTPUT_GRAPH_PATH':ROOT/'graphs/full_primekg/PrimeKG-G.csv'})
    if not query.exists(): raise FileNotFoundError(query)
    queries=json.loads(query.read_text(encoding='utf-8'))
    expected={r['filename'] for r in manifest['records']}
    missing_keys=expected-set(queries)
    if missing_keys: raise ValueError(f'Query records silently missing: {sorted(missing_keys)}')
    if cohort=='PPMI' and len(queries)!=len(manifest['records']): raise ValueError('PPMI query record keys are not one-to-one')
    import hashlib
    frame=pd.read_csv(out/'edges.csv')
    entities=sorted(set(frame['x_name'])|set(frame['y_name']))
    (out/'entities.json').write_text(json.dumps({v:i for i,v in enumerate(entities)},ensure_ascii=False,indent=2),encoding='utf-8')
    config={'cohort':cohort,'official_branch':'clinicalKG-DemRKGL','commit':'7bed9e5196155540db028e7eef7fbe274e0e885d',
            'top_k':5 if cohort in ('ADNI','NACC') else 6,'query_source':'PrimeKGL official mapping shared by both arms',
            'dedup_order':'sorted','edges_sha256':hashlib.sha256((out/'edges.csv').read_bytes()).hexdigest(),
            'query_sha256':hashlib.sha256(query.read_bytes()).hexdigest(),
            'split_sha256':hashlib.sha256((ROOT/f'data/splits/{cohort}_split.json').read_bytes()).hexdigest(),
            'normative_fit':'training patients only; frozen manifest',
            'raw_sha256':hashlib.sha256(raw_primekg_path().read_bytes()).hexdigest()}
    (out/'refinement_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--cohort',required=True,choices=['ADNI','AIBL','NACC','PPMI'])
    p.add_argument('--resume',action='store_true');args=p.parse_args();prepare(args.cohort,args.resume)



