"""Resume only missing extension runs. Stop on failed QA or ambiguous one-shot state."""
import csv, hashlib, os, subprocess, sys
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/extension/formal'
LOG=ROOT/'logs/extension'
os.chdir(ROOT)
os.environ.update(HF_HOME=str(ROOT/'graphs/extension/hf'),MPLCONFIGDIR=str(LOG/'mpl'))
with (LOG/'protocol.csv').open(encoding='utf-8-sig') as src:
    for row in csv.DictReader(src):
        if hashlib.sha256(Path(row['Path']).read_bytes()).hexdigest()!=row['Hash'].lower():
            raise ValueError(row)
if not any((BASE/'AIBL/C/seed_11').glob('*/qa_pass.json')):
    raise RuntimeError('Missing independent single-run acceptance')
log=LOG/('matrix_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.log')
with log.open('x',encoding='utf8',buffering=1) as stream:
    for arm in 'CDEF':
        for seed in (11,23,37,51,67):
            for cohort in ['AIBL','PPMI','ADNI','NACC']:
                folder=BASE/cohort/arm/f'seed_{seed}'
                lock=folder/'test.started'
                print(datetime.now(),folder,file=stream)
                if not lock.exists():
                    subprocess.run([sys.executable,'-X','utf8','code/extension/formal.py','--cohort',cohort,
                                    '--method',arm,'--seed',str(seed)],stdout=stream,stderr=stream,check=True)
                run=folder/lock.read_text().strip()
                subprocess.run([sys.executable,'-X','utf8','code/extension/qa_formal.py',str(run)],
                               stdout=stream,stderr=stream,check=True)
    print('DONE',file=stream)
