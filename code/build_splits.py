"""Freeze patient-grouped manifests using the upstream modal-stratum algorithm."""
from pathlib import Path
import argparse, csv, hashlib, json, sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code/upstream'))
from clinicalKG.run.common.experiment_split import fixed_patient_partition, COHORTS

def build(root=ROOT):
    with (root / 'data/clinical/records_remote_inventory.csv').open(encoding='utf-8-sig', newline='') as f:
        records = list(csv.DictReader(f))
    for cohort, groups in COHORTS.items():
        rows = []
        for filename, label in groups:
            group = sorted((r for r in records if r['cohort'] == cohort and r['clinical_file'] == filename), key=lambda r: int(r['row_index']))
            for r in group:
                if r['remote_matches'] != '1':
                    raise ValueError(f'Nonunique remote MRI match: {cohort}/{filename}')
                rows.append(dict(r, label=label, record_id=f"{filename}:{r['row_index']}:{r['filename']}"))
        if not rows:
            raise ValueError(f'No data for {cohort}')
        partition = fixed_patient_partition([r['patient_id'] for r in rows], [r['label'] for r in rows])
        manifest = {'cohort': cohort, 'split_unit': 'patient', 'seed': None,
                    'split_random_states': [32,30], 'source': 'clinical inventory; MRI content verification pending',
                    'records': [dict(r, split=str(p)) for r,p in zip(rows,partition)]}
        for name,title in [('train','Train'),('val','Val'),('test','Test')]:
            subset = [r for r,p in zip(rows,partition) if p == title]
            manifest[name+'_patients'] = sorted({r['patient_id'] for r in subset})
            manifest[name+'_records'] = [r['record_id'] for r in subset]
        sets = [set(manifest[k+'_patients']) for k in ('train','val','test')]
        assert not any(sets[i] & sets[j] for i in range(3) for j in range(i))
        dest = root / 'data/splits' / (cohort+'_split.json')
        text = json.dumps(manifest, ensure_ascii=False, indent=2)+'\n'
        if dest.exists() and dest.read_text(encoding='utf-8') != text:
            raise FileExistsError(f'Refusing to overwrite frozen split: {dest}')
        dest.write_text(text, encoding='utf-8')
        print(cohort, len(rows), [len(s) for s in sets], hashlib.sha256(text.encode()).hexdigest())

if __name__ == '__main__':
    build()

