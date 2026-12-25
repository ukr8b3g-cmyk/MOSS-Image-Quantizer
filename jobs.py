"""Destination planning and strictly scoped ownership of disposable model files."""
import json, os, shutil, stat, tempfile, time
from pathlib import Path
from contextlib import contextmanager
from functools import lru_cache
from proof import stamp
from settings import FORMATS, paths, stem, validate
from baseline import inspect,verify_control,verify_source,provenance,header
from layouts import verify_candidate

def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))

def write_json(path,value):
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,encoding='utf8',delete=False) as f:
        tmp=Path(f.name)
        try:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        except Exception:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:tmp.replace(path)
    finally:tmp.unlink(missing_ok=True)

@lru_cache(maxsize=16)
def _auxiliary_matches(kind,file,stat_key):
    # Bound the UI cache to a few booleans. The job runs a fresh check in its own process.
    h=header(file)
    if kind=='te':
        # Match ComfyUI's Qwen3.5 detection by layer type and hidden width, not filename or vocabulary size.
        return any(k.endswith('layers.0.input_layernorm.weight') and v.get('shape')==[4096] for k,v in h.items()) and any(
            k.endswith('layers.0.linear_attn.A_log') for k in h) and any(k.endswith('embed_tokens.weight') for k in h)
    return any(k.endswith('decoder.conv_in.weight') and v.get('shape',[0,0])[1:2]==[32] for k,v in h.items())

def verify_auxiliary(c):
    if c['compare'] or (not c['reuse'] and set(c['modes'])-{'int8','fp8'}):
        if not _auxiliary_matches('te',c['te'],stamp(c['te'])):
            raise ValueError('Select a Qwen3.5-9B text encoder / テキストエンコーダーには Qwen3.5-9B を選択してください')
    if c['compare']:
        if not _auxiliary_matches('vae',c['vae'],stamp(c['vae'])):
            raise ValueError('Select the FLUX.2 VAE / FLUX.2 の VAE を選択してください')

@lru_cache(maxsize=16)
def _inspect_source(file,stat_key):
    return inspect(file)

def plan(c,check=True,*,native=False):
    """A missing control is always temporary. Never infer an ownership right from a file name."""
    src=Path(c['source'])
    if not c['source'] or src.suffix.lower()!='.safetensors' or not src.is_file():
        raise ValueError(f"Choose a BF16 .safetensors file / 入力モデルを選択してください {c['source']}")
    _inspect_source(src,stamp(src))
    reuse=c['reuse']
    compare=c['compare']
    dest=Path(c['dest'])
    if not dest.is_absolute():raise ValueError('Absolute folder required / 保存先をフルパスで指定してください')
    existing=dest
    while not existing.exists() and existing!=existing.parent:existing=existing.parent
    if not existing.is_dir():raise ValueError('Folder unavailable / フォルダーを確認してください')
    files=paths(c)
    control=Path(c['baseline']) if compare and c['include_ctq'] and c['baseline'] else None
    unverified=[]
    if check:
        validate(c,existing=reuse,native=native)
        if native and not compare:
            from devices import needs_cal
            from settings import check_embeddings
            if needs_cal(c):check_embeddings(c['cal'])
        else:
            verify_auxiliary(c)
        known=[src]
        if control:
            if src.samefile(control):raise ValueError('Reference equals source / 入力と比較用に同じモデルは使えません')
            verify_control(control)
            known.append(control)
        if reuse:
            for mode,file in files.items():
                if any(file.samefile(p) for p in known):raise ValueError('Duplicate model / 同じモデルが複数の役割に指定されています')
                verify_candidate(file,mode)
                known.append(file)
        for p in known[1:]:
            result=verify_source(src,p,preview=True,allow_unverified=c['allow_unverified'])
            if result=='unverified':unverified.append(p.name)
    elif compare:
        for p in ([control] if control else [])+(list(files.values()) if reuse else []):
            try:
                if p.is_file() and not provenance(p):unverified.append(p.name)
            except (OSError,KeyError,ValueError,TypeError):pass
    transient=c['action']=='compare' and not reuse
    selected=sum(FORMATS[k] for k in files) if not reuse else 0
    keep=0 if transient else selected
    temporary=(selected if transient else 0)+(5.41 if compare and c['include_ctq'] and not control else 0)
    free=shutil.disk_usage(existing).free
    if check and free<1e9*(keep+temporary+0.01*(len(files)+1)):
        raise OSError('Insufficient disk space / 保存先の空き容量が不足しています')
    return dict(size=src.stat().st_size,stem=stem(src),free=free,keep=round(keep,2),temporary=round(temporary,2),
        files={k:dict(name=p.name,exists=os.path.lexists(p),size=FORMATS[k]) for k,p in files.items()},
        control=str(control) if control else '',unverified=unverified,transient=transient,reuse=reuse)

def identity(p):
    s=p.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1 or getattr(s,'st_file_attributes',0)&stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError('Not a private file / 専用ファイルではありません')
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns

class Scratch:
    """Only register a file immediately after our own successful no-clobber rename."""
    def __init__(self,dest):
        self.dest=dest.resolve(strict=True)
        self.folder=Path(tempfile.mkdtemp(dir=self.dest,prefix='.moss-test-'))
        self.key=self.folder.stat().st_ino
        self.owned={}
    def register(self,file):
        if file.parent==self.folder:
            self.owned[file]=identity(file)
    def cleanup(self):
        removed=[]
        errors=[]
        if self.folder.resolve()!=self.folder or self.folder.parent!=self.dest or self.folder.stat().st_ino!=self.key:
            raise RuntimeError(f'Workspace changed / 作業先が変わったため削除を中止しました {self.folder}')
        for p,key in self.owned.items():
            try:
                for n in range(6):
                    if identity(p)!=key:raise ValueError('File changed / ファイルが変更されています')
                    try:
                        p.unlink()
                        removed.append(dict(name=p.name,bytes=key[2]))
                        break
                    except PermissionError:
                        if n==5:raise
                        time.sleep(.3)
            except FileNotFoundError:pass
            except (OSError,ValueError) as e:errors.append(str(e))
        try:self.folder.rmdir()  # empty only, never traverse other files
        except OSError as e:errors.append(str(e))
        if errors:raise RuntimeError(f'Cleanup incomplete / 一時ファイルを確認してください {self.folder} {errors}')
        return removed

@contextmanager
def workspace(c,run,details,notify):
    dest=Path(c['dest'])
    dest.mkdir(parents=True,exist_ok=True)
    scratch=Scratch(dest) if details['temporary'] else None
    try:
        selected=paths(c)
        if details['transient']:
            selected={k:scratch.folder/p.name for k,p in selected.items()}
        control=Path(details['control']) if details['control'] else None
        if c['compare'] and c['include_ctq'] and not control:control=scratch.folder/'control-ctq-int8.safetensors'
        yield selected,control,scratch.register if scratch else lambda p:None
    finally:
        if scratch:
            notify('cleanup',0,1,'')
            removed=scratch.cleanup()
            write_json(run/'cleanup.json',removed)
            notify('cleanup',1,1,str(sum(v['bytes'] for v in removed)))
