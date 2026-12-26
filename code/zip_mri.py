"""Read one MRI ZIP member at a time; preserve upstream float32 center crop."""
from pathlib import Path
import csv, hashlib, json, tempfile, zipfile
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset

PREPROCESS_VERSION = 'upstream-float32-center-crop64-v1'

class ZipMRIDataset(Dataset):
    def __init__(self, root, cohort, clinical_file=None):
        self.root = Path(root).resolve()
        with (self.root / 'data/clinical/records_remote_inventory.csv').open(encoding='utf-8-sig', newline='') as f:
            self.rows = [r for r in csv.DictReader(f) if r['cohort'] == cohort and (clinical_file is None or r['clinical_file'] == clinical_file)]
        if not self.rows:
            raise ValueError('No inventoried MRI records')
        self.cache = self.root / 'data/images/cache' / PREPROCESS_VERSION
        self.cache.mkdir(parents=True, exist_ok=True)
        self.temp = self.root / 'data/images/tmp'
        self.temp.mkdir(parents=True, exist_ok=True)
        self.file_list = [r['filename'] for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        archive = self.root / 'data/images/archives' / row['archive']
        if not archive.is_file():
            raise FileNotFoundError(archive)
        # Bind cache to archive metadata and exact member CRC/length, not filename alone.
        with zipfile.ZipFile(archive) as z:
            info = z.getinfo(row['archive_member'])
            identity = [PREPROCESS_VERSION, row['archive'], archive.stat().st_size,
                        archive.stat().st_mtime_ns, info.filename, info.CRC, info.file_size]
            key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
            dest = self.cache / (key + '.npy')
            if not dest.exists():
                with tempfile.TemporaryDirectory(dir=self.temp) as scratch:
                    nii = Path(scratch) / 'image.nii'
                    with z.open(info) as src, nii.open('wb') as dst:
                        import shutil
                        shutil.copyfileobj(src, dst)
                    volume = nib.load(nii).get_fdata().astype(np.float32)
                    if volume.ndim != 3 or min(volume.shape) < 64:
                        raise ValueError(f'Invalid 64-crop volume: {volume.shape}')
                    starts = [(d - 64) // 2 for d in volume.shape]
                    crop = np.ascontiguousarray(volume[tuple(slice(s, s + 64) for s in starts)])
                    if not np.isfinite(crop).all():
                        raise ValueError('Nonfinite MRI intensities')
                    with tempfile.NamedTemporaryFile(dir=self.cache, suffix='.npy', delete=False) as f:
                        np.save(f, crop)
                        temp_name = Path(f.name)
                    temp_name.replace(dest)
        return torch.from_numpy(np.load(dest)).unsqueeze(0)

