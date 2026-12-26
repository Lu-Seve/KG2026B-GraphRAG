"""Audit every frozen record and preserve empty-query cases as NA."""
from pathlib import Path
import csv,hashlib,json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def audit():
    source=json.loads((ROOT/'graphs/full_primekg/source_statistics.json').read_text(encoding='utf-8'))
    rows=[];details=[]
    for cohort in ['NACC','ADNI','AIBL','PPMI']:
        graph=ROOT/'graphs/refined'/cohort
        manifest_path=ROOT/f'data/splits/{cohort}_split.json';query_path=ROOT/f'data/queries/{cohort}.json'
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'));queries=json.loads(query_path.read_text(encoding='utf-8'))
        frame=pd.read_csv(graph/'edges.csv',usecols=['x_name','y_name','relation'])
        indexed=set(frame.x_name)|set(frame.y_name)
        entities=json.loads((graph/'entities.json').read_text(encoding='utf-8'))
        assert indexed==set(entities) and sorted(entities.values())==list(range(len(indexed)))
        req_n=hit_n=nonempty=0;missing_all=set();empty=[]
        for r in manifest['records']:
            if r['filename'] not in queries: raise ValueError('Missing query for '+r['record_id'])
            requested=set(queries[r['filename']]['input_nodes'])-{'[PAD]'}
            hit=requested&indexed;missing=requested-indexed
            req_n+=len(requested);hit_n+=len(hit);nonempty+=bool(requested);missing_all|=missing
            if not requested:empty.append(r['record_id'])
            details.append({'cohort':cohort,'record_id':r['record_id'],'patient_id':r['patient_id'],'split':r['split'],
                            'requested':len(requested),'hit':len(hit),'coverage_pct':100*len(hit)/len(requested) if requested else 'NA',
                            'missing_entities':json.dumps(sorted(missing),ensure_ascii=False)})
        rows.append({'cohort':cohort,'original_nodes':source['unique_named_entities'],'original_edges':source['edges'],
                     'refined_nodes':len(indexed),'refined_edges':len(frame),'edge_retention_pct':100*len(frame)/source['edges'],
                     'relation_types':frame.relation.nunique(),'query_entities_requested':req_n,'query_entities_hit':hit_n,
                     'query_coverage_pct':100*hit_n/req_n if req_n else 'NA','missing_entities':json.dumps(sorted(missing_all),ensure_ascii=False),
                     'total_records':len(manifest['records']),'nonempty_query_records':nonempty,'nonempty_query_record_pct':100*nonempty/len(manifest['records'])})
        (ROOT/f'analysis/{cohort}_empty_query_records.json').write_text(json.dumps(empty,ensure_ascii=False,indent=2),encoding='utf-8')
        config=json.loads((graph/'refinement_config.json').read_text(encoding='utf-8'))
        config.update({'split_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),'query_sha256':hashlib.sha256(query_path.read_bytes()).hexdigest(),
                       'normative_fit':'training patients only; frozen manifest','coverage_aggregation':'sum of per-record distinct requested entities; empty records NA',
                       'query_key':'unique MRI filename','complete':True})
        (graph/'refinement_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        print(rows[-1])
    for filename,values in [('refinement_stats.csv',rows),('refinement_record_coverage.csv',details)]:
        with (ROOT/'analysis'/filename).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)

if __name__=='__main__':audit()

