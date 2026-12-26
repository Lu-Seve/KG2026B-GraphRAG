"""Snapshot immutable artifacts before extension and verify them later."""
import hashlib, json, sys, time
from pathlib import Path
root=Path(__file__).resolve().parents[2]
base=root/'logs/extension/qa'
manifest=base/'original_sha256.json'
def files():
    yield root/'run_manifest.csv'
    for folder in ('runs','submission','analysis','figures','report','data/splits','data/queries','logs'):
        for f in (root/folder).rglob('*'):
            if f.is_file() and 'extension' not in f.parts and 'archive' not in f.parts:
                yield f
    yield from (root/'code').glob('*.py')
def digest(f):
    with f.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()
if __name__=='__main__':
    if '--init' in sys.argv:
        hashes={p.relative_to(root).as_posix():digest(p) for p in files()}
        with manifest.open('x') as fp:json.dump(hashes,fp,indent=2)
    hashes=json.loads(manifest.read_text())
    errors=[k for k,v in hashes.items() if not (root/k).is_file() or digest(root/k)!=v]
    result={'files':len(hashes),'changed_or_missing':errors}
    print(result)
    (base/f'verify_{time.time_ns()}.json').write_text(json.dumps(result))
    sys.exit(bool(errors))
