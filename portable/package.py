"""Assemble one Windows runtime for both CPU and CUDA. Only ship explicitly selected files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIST = ROOT / 'dist' / 'portable'
FILES = """analysis.py app.py baseline.py calibration.py codec.py ctq_cuda.py devices.py
engine.py environment.py guard.py jobs.py layouts.py native_engine.py portable_paths.py
probe_runtime.py proof.py report.py settings.py tracking.py worker.py index.html report.html
setup.js style.css ui.js assets/calibration.safetensors assets/moss.ico assets/moss.svg""".split()


SDK_NOTICES = {'WebView2-LICENSE.txt':'LICENSE.txt','WebView2-NOTICE.txt':'NOTICE.txt'}


def assemble():
    base = DIST / 'MOSS-Image-Quantizer-Portable'
    app = base / 'app'
    for folder in ('app/assets', 'models', 'output', 'data'):
        (base / folder).mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copyfile(ROOT / name, app / name)
    (app / 'portable.txt').write_text('Portable', encoding='ascii')
    shutil.copyfile(DIST / 'launcher.exe', base / 'MOSS Image Quantizer.exe')
    shutil.copyfile(HERE / 'Launch.cmd', base / 'Launch.cmd')
    shutil.copyfile(HERE / 'README.txt', base / 'README.txt')
    shutil.copyfile(HERE / 'THIRD-PARTY.txt', base / 'THIRD-PARTY.txt')
    for target, source in SDK_NOTICES.items():
        shutil.copyfile(DIST / 'sdk' / source, base / target)
    return base


def check(base):
    # Import tests alone can silently use the build PC's installed VC runtime.
    for name in ('vcruntime140.dll', 'vcruntime140_1.dll', 'vcruntime140_threads.dll',
                 'msvcp140.dll', 'msvcp140_atomic_wait.dll', 'concrt140.dll'):
        if not (base / 'runtime' / name).is_file():
            raise FileNotFoundError('Missing bundled runtime file: ' + name)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', PYTHONPATH='', PYTHONHOME='')
    result = subprocess.check_output([base / 'runtime/python.exe', '-X', 'utf8', '-B', '-s',
                                      base / 'app/probe_runtime.py', 'native', ''],
                                     env=env, cwd=base, text=True, encoding='utf8', timeout=180)
    probe = json.loads(result.rsplit('MOSS_PROBE=', 1)[1])
    print(base.name, probe, flush=True)
    if (probe.get('error') or not all(probe.get(k) for k in ('fp8', 'int8', 'native', 'low'))
            or not probe.get('cuda') or probe.get('cuda_initialized')):
        raise RuntimeError('Check the portable runtime')


def archive(base):
    target = DIST / (base.name + '-Windows-x64.zip')
    allowed = {base / 'app' / p for p in FILES + ['portable.txt']}
    allowed.update(base / f for f in ('README.txt', 'THIRD-PARTY.txt', 'Launch.cmd', 'MOSS Image Quantizer.exe'))
    allowed.update(base / f for f in SDK_NOTICES)
    temp = target.with_suffix('.tmp')
    resolved=base.resolve()
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for name in ('models', 'output', 'data'):
            z.mkdir(base.name + '/' + name + '/')
        for path in sorted(allowed | set((base / 'runtime').rglob('*'))):
            if path.is_symlink() or not path.resolve().is_relative_to(resolved):
                raise ValueError(path)
            if path.is_dir() or '__pycache__' in path.parts:
                continue
            if path.suffix.lower() in ('.ckpt', '.gguf', '.safetensors', '.pt', '.pth') and (
                    path.name not in ('calibration.safetensors', 'distutils-precedence.pth')):
                raise ValueError(path)
            z.write(path, path.relative_to(DIST))
    with zipfile.ZipFile(temp) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(bad)
    temp.replace(target)
    with target.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    target.with_suffix('.zip.sha256').write_text(f'{digest}  {target.name}\n', encoding='ascii')
    print(target, target.stat().st_size, digest, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip', action='store_true')
    args = parser.parse_args()
    package = assemble()
    check(package)
    if args.zip:
        archive(package)
