"""Find Windows installations without modifying or importing another user's environment."""
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from settings import ROOT,MODELS
from portable_paths import EDITION, PYTHON, DATA
from devices import discover as gpu_list,execution,needs_cal,MIN_ADVANCED_MIB,MIN_SIMPLE_MIB

def clean(value):
    return str(value or '').strip().strip('"').strip()

def local_path(value):
    return Path(os.path.expandvars(clean(value))).expanduser()

def unique(paths):
    return list(dict.fromkeys(paths))

def fixed_roots():
    """Probe only known paths on local fixed volumes. Avoid network and removable drives."""
    if os.name!='nt':return []
    import ctypes
    api=ctypes.windll.kernel32
    mask=api.GetLogicalDrives()
    roots=[Path(chr(65+i)+':/') for i in range(26) if mask & (1<<i)]
    return [p for p in roots if api.GetDriveTypeW(str(p))==3]

def search_bases():
    paths=[ROOT,*ROOT.parents,Path.home(),Path.home()/'Documents',Path.home()/'Desktop',Path.home()/'Downloads']
    for drive in fixed_roots():
        paths.extend([drive,drive/'AI',drive/'StableDiffusion'])
    return unique(paths)

def libraries():
    candidates=[]
    cfg=Path(os.environ.get('APPDATA') or Path.home()/'AppData/Roaming')/'StabilityMatrix/library.json'
    try:
        p=json.loads(cfg.read_text(encoding='utf-8-sig')).get('LibraryPath')
        if p:candidates.append(Path(p))
    except (OSError,ValueError,AttributeError):pass
    for base in search_bases():
        candidates.extend((base/'StabilityMatrix'/'Data',base/'StabilityMatrix'))
        if base.name.lower()=='packages':candidates.append(base.parent)
    return unique(p for p in candidates if (p/'Packages').is_dir())

def normalize_comfy(p):
    if (p/'ComfyUI'/'comfy'/'sd.py').is_file():return p/'ComfyUI'
    if p.name.lower()=='comfy' and (p/'sd.py').exists():return p.parent
    return p

def python_options(root):
    for base in (root,root.parent):
        for folder in ('venv','.venv','env'):
            yield base/folder/'Scripts/python.exe'
        for folder in ('python_embeded','python_embedded'):
            yield base/folder/'python.exe'

def is_comfy_root(p):
    # Bundled libraries in unrelated UIs can also include comfy/sd.py.
    return all((p/part).is_file() for part in ('comfy/sd.py','folder_paths.py','execution.py'))

def roots(extra=()):
    paths=list(extra)
    for base in search_bases():
        if (base/'comfy'/'sd.py').is_file():paths.append(base)
        paths.extend([base/'ComfyUI',base/'ComfyUI_windows_portable'/'ComfyUI',base/'ComfyUI_portable'/'ComfyUI'])
        if not base.is_dir():continue
        try:
            paths.extend(p for p in sorted(base.glob('ComfyUI*')) if p.is_dir())
        except OSError:pass
    for lib in libraries():
        try:paths.extend(sorted((lib/'Packages').glob('*'),key=lambda p:p.name.lower()))
        except OSError:pass
    return unique(p for p in map(normalize_comfy,paths) if is_comfy_root(p))

def site_paths(py):
    if not py:return []
    exe=Path(py)
    root=exe.parent.parent if exe.parent.name.lower()=='scripts' else exe.parent
    return [root/'Lib/site-packages',root/'lib/site-packages']

def contains(path,*tokens):
    try:text=path.read_text(encoding='utf8',errors='replace')
    except OSError:return False
    return all(key in text for key in tokens)

def comfy_features(root):
    cf=root/'comfy'
    sd=cf/'sd.py'
    ok=(is_comfy_root(root) and contains(sd,'MOSS_IMAGE','def load_diffusion_model(','disable_dynamic') and
        contains(cf/'ldm/moss_image/model.py','class MOSSImage','modulated_rms_norm'))
    q=cf/'quant_ops.py'
    return dict(moss=ok,int8=contains(q,'int8_tensorwise'),w6=contains(q,'w6a8_int8'),
                w4=contains(q,'asym_w4a8_int8'),fp8=contains(q,'float8_e4m3fn'))

def candidates(extra=()):
    choices=[]
    for p in roots(extra):
        features=comfy_features(p)
        py=next((str(x) for x in python_options(p) if x.is_file()),'')
        choices.append(dict(comfy=str(p),python=py,moss=features['moss'],mixed=features['w6'] and features['w4']))
    return sorted(choices,key=lambda x:(not (x['python'] and x['moss']),not x['mixed'],not x['python']))

def find_ctq(py=''):
    locations=[os.environ.get('MOSS_CTQ'),shutil.which('ctq')]
    for exe in (py,sys.executable):
        if not exe:continue
        base=Path(exe).parent
        locations.extend([base/'ctq.exe',base/'Scripts/ctq.exe'])
    for folder in ('miniconda3','anaconda3','miniforge3'):
        locations.append(Path.home()/folder/'Scripts/ctq.exe')
    return next((str(p) for p in locations if p and Path(p).exists()),'')

def initial(saved=None, *, scan=False):
    prev=dict(saved or {})
    if EDITION:
        comfy=clean(prev.get('comfy'))
        py=clean(prev.get('python'))
        if not comfy or not is_comfy_root(Path(comfy)) or not py or not Path(py).is_file():
            comfy,py='',str(PYTHON)
        gpu='cpu' if EDITION=='CPU' else prev.get('gpu') or 'auto'
        opts=candidates() if scan else []
        return dict(comfy=comfy,python=py,ctq='',gpu=gpu),opts
    specified=clean(os.environ.get('MOSS_COMFY') or prev.get('comfy'))
    path=normalize_comfy(local_path(specified)) if specified else None
    choices=candidates([path] if path else [])
    local_python=ROOT/'.venv'/'Scripts'/'python.exe'
    if not path and choices and 'comfy' not in prev and not local_python.is_file():
        path=Path(choices[0]['comfy'])
    py=clean(os.environ.get('MOSS_PYTHON') or (prev.get('python') if not os.environ.get('MOSS_COMFY') else ''))
    if not py and path:py=next((str(p) for p in python_options(path) if p.is_file()),'')
    if not py and not path and 'python' not in prev:py=str(local_python) if local_python.is_file() else sys.executable
    cfg=dict(comfy=str(path or ''),python=py,ctq='',
             gpu=clean(os.environ.get('MOSS_GPU') or prev.get('gpu')) or 'auto')
    return cfg,choices

def model_candidates(root='',extra=''):
    """Search named model folders to a bounded depth, never recurse through a checkpoint collection."""
    bases=[MODELS]
    if extra:bases.insert(0,local_path(extra))
    if root:bases.append(local_path(root)/'models')
    if not EDITION:bases.extend(lib/'Models' for lib in libraries())
    buckets={'source':[],'te':[],'vae':[]}
    for base in unique(bases):
        if not base.is_dir():continue
        folders=[base]
        for name in ('diffusion_models','DiffusionModels','unet','text_encoders','TextEncoders','clip','vae'):
            sub=base/name
            if sub.is_dir():folders.append(sub)
        for loc in unique(folders):
            for folder in unique([loc,loc/'MOSS-Image',loc/'MOSS_Image',loc/'MOSS']):
                if not folder.is_dir():continue
                try:
                    for f in sorted(folder.glob('*.safetensors')):
                        name=f.stem.lower()
                        if not f.is_file():continue
                        if 'moss' in name and 'bf16' in name:buckets['source'].append(str(f))
                        if 'qwen' in name and ('3.5' in name or '3_5' in name) and '9b' in name:buckets['te'].append(str(f))
                        if 'flux2' in name and ('vae' in name or 'ae' in name):buckets['vae'].append(str(f))
                except OSError:continue
    for k,items in buckets.items():
        by_path={}
        for f in items:
            try:by_path.setdefault(Path(f).resolve(),f)
            except (OSError,RuntimeError):continue
        buckets[k]=list(by_path.values())
    buckets['source'].sort(key=lambda s:('moss_image_base_bf16' not in Path(s).stem.lower(),'moss_image_sft_bf16' not in Path(s).stem.lower()))
    return buckets

def package_for_ctq(path,worker_py):
    if not path:return {}
    p=local_path(path)
    if not p.is_absolute() or not p.exists():return {}
    if p.is_dir():
        module=p/'convert_to_quant' if (p/'convert_to_quant/__init__.py').is_file() else p
        if module.name.lower()!='convert_to_quant':return {}
        py=module.parents[2]/'python.exe' if module.parent.name.lower()=='site-packages' else Path(worker_py)
        if not py.is_file():py=py.parent/'Scripts/python.exe'
        if not py.is_file():py=Path(worker_py)
    else:
        if p.name.lower() not in ('python.exe','ctq.exe'):return {}
        py=p if p.name.lower()=='python.exe' else next((q for q in (
            p.parent/'python.exe',p.parent.parent/'python.exe',Path(worker_py)) if q.is_file()),Path(worker_py))
        module=next((root/'convert_to_quant' for root in site_paths(py) if (root/'convert_to_quant/__init__.py').is_file()),None)
        if not module and p.name.lower()=='ctq.exe':
            # A user-site launcher may not be inside the interpreter's prefix.
            module=p.parent.parent/'site-packages'/'convert_to_quant'
    if not module or not (module/'__init__.py').is_file():return {}
    if not contains(module/'cli/main.py','--manual-seed','--calib-samples','--device','--convrot'):return {}
    return dict(ctq_package=str(module),ctq_python=str(py))

def validated(values):
    cfg={k:clean(values.get(k)) for k in ('comfy','python','ctq','gpu')}
    cfg['gpu']=cfg['gpu'] or 'auto'
    if EDITION:
        if not cfg['comfy']:cfg['python']=str(PYTHON)
        if EDITION=='CPU':cfg['gpu']='cpu'
        cfg['ctq']=''
    if cfg['comfy']:
        p=normalize_comfy(local_path(cfg['comfy']))
        if not p.is_absolute():raise ValueError('ComfyUI folder / ComfyUI の場所をフルパスで指定してください')
        cfg['comfy']=str(p)
        if not cfg['python']:cfg['python']=next((str(q) for q in python_options(p) if q.is_file()),'')
    for k in ('python','ctq'):
        if cfg[k]:
            path=local_path(cfg[k])
            if not path.is_absolute():raise ValueError('Absolute path required / フルパスを指定してください')
            if k=='python' and path.name.lower()!='python.exe':
                raise ValueError('Select python.exe / Python の python.exe を選択してください')
            cfg[k]=str(path)
    return cfg

def version(root):
    try:
        text=(root/'comfyui_version.py').read_text(encoding='utf8')
        m=re.search(r"""__version__\s*=\s*['"]([^'"]+)""",text)
        if m:return m.group(1)
    except OSError:pass
    return ''

def probe(python,mode,package=''):
    args=[str(python),'-B','-s',str(ROOT/'probe_runtime.py'),mode,str(package)]
    try:
        proc=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180 if EDITION else 75,cwd=ROOT,
            env={**os.environ,'PYTHONUTF8':'1','CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'},
            encoding='utf8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith('MOSS_PROBE='):return json.loads(line[11:])
        return {'error':proc.stdout[-500:] or 'Python probe failed'}
    except (OSError,subprocess.SubprocessError,ValueError) as exc:return {'error':str(exc)}

def bundled_probe(reuse):
    # Cache only successful package imports. Device state and prompt data are checked live.
    import hashlib
    import time
    from jobs import read_json,write_json
    cache=DATA/'runtime-check.json'
    site=PYTHON.parent/'Lib/site-packages'
    files=[PYTHON, ROOT/'probe_runtime.py', PYTHON.parent/'python313._pth',
           site/'torch/version.py',site/'torch/lib/torch_cpu.dll',site/'numpy/__init__.py',
           site/'packaging/__init__.py',site/'comfy_kitchen/__init__.py',
           site/'safetensors/_safetensors_rust.pyd']
    if EDITION in ('Portable','NVIDIA'):
        files.extend([site/'torch/lib/torch_cuda.dll',PYTHON.parent/'vcruntime140_threads.dll'])
    try:
        key=hashlib.sha256((EDITION+os.environ.get('COMPUTERNAME','')+sys.version).encode())
        for file in files:
            stat=file.stat()
            key.update(f'{stat.st_size}:{stat.st_mtime_ns};'.encode())
        signature=key.hexdigest()
    except OSError:
        return probe(PYTHON,'native')
    try:
        if reuse and 0<=time.time()-cache.stat().st_mtime<86400:
            saved=read_json(cache)
            if saved['signature']==signature and isinstance(saved['result'],dict):
                return dict(saved['result'],cached=True)
        cache.unlink(missing_ok=True)
    except (OSError,ValueError,TypeError,KeyError):pass
    result=probe(PYTHON,'native')
    if result.get('native') and not result.get('error'):
        try:write_json(cache,dict(signature=signature,result={k:v for k,v in result.items() if k!='base'}))
        except OSError:pass
    return result

def diagnose(values, *, reuse=False):
    """Run only for settings the user has chosen. Do not load models or start CUDA."""
    cfg=validated(values)
    root=Path(cfg['comfy'])
    flags=comfy_features(root) if cfg['comfy'] else dict.fromkeys(('moss','int8','w6','w4','fp8'),False)
    ct=package_for_ctq(cfg['ctq'],cfg['python'])
    if EDITION and not cfg['comfy']:
        runtime=bundled_probe(reuse)
        cpu={}
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            worker=pool.submit(probe,cfg['python'],'worker' if cfg['comfy'] else 'native',ct.get('ctq_package','')) if cfg['python'] and Path(cfg['python']).is_file() else None
            secondary=None
            if ct and Path(ct['ctq_python']).is_file():
                if Path(ct['ctq_python'])==Path(cfg['python']):secondary=worker
                else:secondary=pool.submit(probe,ct['ctq_python'],'ctq',ct['ctq_package'])
            runtime=worker.result() if worker else {}
            cpu=secondary.result() if secondary else {}
    if ct:ct['ctq_base']=cpu.get('base',ct['ctq_python'])
    cards=[] if EDITION=='CPU' else gpu_list()
    # Honor a fixed GPU on its own PC. On another PC restore Auto for this session only.
    if EDITION and reuse and cfg['gpu'] not in ('auto','cpu') and not any(
            cfg['gpu'] in (g['uuid'],str(g['index'])) for g in cards):
        cfg=dict(cfg,gpu='auto')
    pdh=False
    if cards and cfg['gpu']!='cpu':
        try:
            from guard import Monitor
            check=Monitor()
            try:check.sample();pdh=True
            finally:check.close()
        except (OSError,AttributeError,RuntimeError):pass
    versions={**runtime.get('versions',{}),'comfy':version(root) if cfg['comfy'] else '',
              'ctq':cpu.get('ctq_version') or runtime.get('ctq_version',''),
              'ctq_cpu_torch':cpu.get('versions',{}).get('torch',''),
              'ctq_cpu_python':cpu.get('versions',{}).get('python','')}
    basic=bool(runtime.get('torch') and runtime.get('safetensors') and runtime.get('python'))
    from devices import select
    try:selected=select(cards,cfg['gpu'])
    except ValueError as e:
        selected=None
        runtime['error']=str(e)
    cuda=bool(basic and runtime.get('cuda') and selected)
    if cuda and str(versions.get('cuda','')).startswith('13.'):
        driver=selected.get('driver','').split('.')[0]
        if driver.isdigit() and int(driver)<580:
            cuda=False
            runtime['error']='CUDA 13 requires a newer NVIDIA driver / NVIDIA ドライバーを更新してください'
    capability=selected.get('capability') if selected else None
    if cuda and capability is not None and capability<7.5 and str(versions.get('cuda','')).startswith('13.'):
        cuda=False
    if cuda and cfg['gpu']=='auto' and selected['total']<MIN_SIMPLE_MIB:
        cuda=False
    low_memory=bool(cuda and selected['total']<MIN_ADVANCED_MIB)
    common=bool(basic and runtime.get('int8') and flags['moss'] and flags['int8'] and runtime.get('images'))
    native=False
    if not cfg['comfy'] and runtime.get('native'):
        from settings import check_embeddings
        try:
            check_embeddings([])
            native=True
            common=bool(basic and runtime.get('int8'))
        except (ValueError,OSError) as exc:
            runtime['error']=str(exc)
    formats=dict(fp8=bool(basic and runtime.get('fp8')),int8=bool(basic and runtime.get('int8')))
    formats['hq']=formats['quality']=common and cuda and not low_memory and (capability is None or capability>=8)
    formats['balanced']=bool(formats['hq'] and runtime.get('low') and (native or flags['w6']))
    formats['compact']=bool(formats['balanced'] and (native or flags['w4']))
    return dict(config=cfg,features=flags,versions=versions,cached=runtime.get('cached',False),python=basic,cuda=cuda,low_memory=low_memory,
                native=native,compare=bool(not native and formats['hq'] and pdh),minimum=MIN_ADVANCED_MIB,
                formats=formats,ctq_cpu=bool(ct and cpu.get('ctq')),ctq_cuda=bool(ct and runtime.get('ctq') and cuda),
                ctq=ct,devices=cards,counters=pdh,errors=[x for x in
                [runtime.get('error'),runtime.get('ctq_error'),cpu.get('error'),cpu.get('ctq_error')] if x])

def require(c,details,diagnosis,cards=None):
    if not diagnosis or not diagnosis.get('python'):
        raise ValueError('Check Python and PyTorch in Settings / 環境設定で Python と PyTorch を確認してください')
    cfg=diagnosis['config']
    if not Path(cfg['python']).is_file():raise ValueError('Python not found / 環境設定で Python を選び直してください')
    advanced=needs_cal(c) or c['compare']
    if advanced and not cfg['comfy'] and not c['compare']:
        if not diagnosis.get('native'):
            raise ValueError('Check PyTorch, comfy-kitchen and calibration data / PyTorch、comfy-kitchen と同梱データを確認してください')
    elif advanced and not diagnosis['features']['moss']:
        raise ValueError('ComfyUI with MOSS-Image support required / MOSS-Image 対応の ComfyUI を選んでください')
    if cfg['gpu'] not in ('auto','cpu') and not diagnosis['cuda']:
        raise ValueError('Selected GPU unavailable / 選択した GPU を利用できません。実行環境を確認してください')
    if advanced and not diagnosis['cuda']:
        raise ValueError('CUDA required for this operation / この処理には CUDA 版の PyTorch と NVIDIA GPU が必要です')
    device=execution(c,diagnosis['devices'] if cards is None else cards,cfg['gpu'] if diagnosis['cuda'] else 'cpu')
    for mode in c['modes']:
        if not diagnosis['formats'].get(mode) or (c['compare'] and not diagnosis['features']['fp8'] and mode=='fp8'):
            raise ValueError(f'{mode.upper()} unavailable / 実行環境でこの形式の依存関係を確認してください')
    if c['compare']:
        if not diagnosis['counters']:raise ValueError('Windows GPU counters unavailable / GPU 負荷カウンターを利用できません')
        if not diagnosis['compare']:raise ValueError('Missing MOSS components / MOSS の比較に必要な機能がありません')
        if c['include_ctq'] and not details['control'] and not diagnosis['ctq_'+c['ctq_device']]:
            raise ValueError('Check ctq or select an existing reference / ctq の環境を確認するか、既存の比較用ファイルを選んでください')
    return {**cfg,**device,**diagnosis['ctq'],'versions':diagnosis['versions'],'counters':diagnosis['counters']}
