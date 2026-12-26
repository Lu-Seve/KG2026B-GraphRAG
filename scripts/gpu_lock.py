"""Shared nonblocking GPU job lock; a killed owner releases the OS byte lock."""
import contextlib
import ctypes
import json
import os
from pathlib import Path


def alive(pid):
    if os.name != 'nt':
        try:
            os.kill(int(pid), 0)
            return True
        except (ProcessLookupError, ValueError):
            return False
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return False
    code = ctypes.c_ulong()
    kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
    kernel.CloseHandle(ctypes.c_void_p(handle))
    return code.value == 259


@contextlib.contextmanager
def gpu_lock(root, role):
    """Use as ``with gpu_lock(ROOT, role='pretraining_queue'): ...``."""
    root = Path(root)
    path = root / 'logs/gpu_training.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    owner = root / 'logs/gpu_training_owner.json'
    with path.open('a+b') as handle:
        if path.stat().st_size == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner.write_text(json.dumps({'pid': os.getpid(), 'role': role}), encoding='utf-8')
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
            # Metadata is informational; an old metadata file never grants ownership.
            try:
                if json.loads(owner.read_text(encoding='utf-8')).get('pid') == os.getpid():
                    owner.unlink()
            except FileNotFoundError:
                pass
