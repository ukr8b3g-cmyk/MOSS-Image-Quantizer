"""Build the control with the locally installed ctq, never re-encode INT8."""
import json, os, subprocess, sys, re, uuid
from pathlib import Path

def read_header(f):
    size=int.from_bytes(f.read(8),'little')
    if size < 2 or size>100_000_000:
        raise ValueError('Invalid safetensors header')
    return json.loads(f.read(size))

def header(file):
    with open(file,'rb') as f:
        return read_header(f)

def inspect(file):
    h=header(file)
    prefix='model.diffusion_model.' if 'model.diffusion_model.layers.0.proj.o.weight' in h else ''
    for i in range(42):
        for kind,shape in dict(o=[3072,3072],qkv=[9216,3072],ffn_down=[3072,8192],ffn_up_gate=[16384,3072]).items():
            k=f'{prefix}layers.{i}.proj.{kind}.weight'
            if h.get(k,{}).get('shape')!=shape or h[k]['dtype']!='BF16':
                raise ValueError(f'Expected MOSS-Image BF16 / MOSS-Image の BF16 モデルを選んでください ({k})')
    return prefix


def provenance(candidate):
    meta=header(candidate).get('__metadata__',{})
    expected=meta.get('moss_source_sha256','')
    if expected and not re.fullmatch('[a-f0-9]{64}',expected):
        raise ValueError('Invalid source hash / 元モデルの照合情報が壊れています')
    return expected

def verify_source(src,candidate,*,source_hash=None,preview=False,allow_unverified=False,created=False):
    """Samples can disprove identity. Only a full-file digest or this job's own ctq establishes it."""
    from proof import sha256
    def slices(path):
        h=header(path)
        prefix='model.diffusion_model.' if 'model.diffusion_model.layers.0.proj.o.weight' in h else ''
        with open(path,'rb') as f:
            start=8+int.from_bytes(f.read(8),'little')
            for name in ('shared_block_modulation','video_embedder','final_linear_video','text_embedder.proj'):
                key=prefix+name+'.weight'
                item=h.get(key,{})
                if not item:raise ValueError('Missing MOSS tensor / 必須テンソルがありません '+key)
                a,b=item['data_offsets']
                if b<=a:raise ValueError(key)
                f.seek(start+a)
                payload=f.read(min(65536,b-a))
                if len(payload)!=min(65536,b-a):raise ValueError('Truncated '+key)
                yield item['dtype'],item['shape'],payload
    mismatch=f'Source mismatch / 元のモデルが異なります {candidate}'
    if list(slices(src))!=list(slices(candidate)):raise ValueError(mismatch)
    if created:return 'created'
    h=header(candidate)
    if any(h.get(p+'layers.0.proj.o.weight',{}).get('dtype')=='BF16' for p in ('','model.diffusion_model.')) and not h.get('__metadata__',{}).get('preset'):
        # A BF16 comparison used for audits must never accept similar merges by sample alone.
        if sha256(candidate)!=(source_hash or sha256(src)):raise ValueError(mismatch)
        return 'verified'
    expected=provenance(candidate)
    if expected:
        if preview:return 'pending'
        if expected!=(source_hash or sha256(src)):raise ValueError(mismatch)
        return 'verified'
    if not allow_unverified:
        raise ValueError('Source not verified. Recreate or explicitly allow unverified files / 元モデルを確認できません。再作成するか、照合できないファイルの使用を許可してください')
    return 'unverified'

def quant_layers(h):
    raw=h.get('__metadata__',{}).get('_quantization_metadata')
    if raw is None:return {}
    layers=json.loads(raw).get('layers')
    if not isinstance(layers,dict):raise ValueError('Invalid _quantization_metadata')
    return layers

def verify_control(file):
    h=header(file)
    info=h.get('__metadata__',{})
    if info.get('preset') or info.get('moss_role') not in (None,'ctq') or info.get('algorithm','').startswith('MOSS Quantizer'):
        raise ValueError('Wrong reference / この変換結果は ctq 比較用モデルとして使えません')
    overrides=quant_layers(h)
    prefix='model.diffusion_model.' if 'model.diffusion_model.layers.0.proj.o.weight' in h else ''
    with open(file,'rb') as f:
        start=8+int.from_bytes(f.read(8),'little')
        for i in range(42):
            for kind,n,k in [('o',3072,3072),('qkv',9216,3072),('ffn_up_gate',16384,3072),('ffn_down',3072,8192)]:
                key=f'{prefix}layers.{i}.proj.{kind}.'
                weight=h.get(key+'weight',{})
                scale=h.get(key+'weight_scale',{})
                if weight.get('dtype')!='I8' or weight.get('shape')!=[n,k] or scale.get('shape') not in ([n,1],[n]) or scale.get('dtype') not in ('F32','F16','BF16'):
                    raise ValueError(f'Expected ctq INT8 row scales / 行単位のINT8ではありません {key}')
                item=h.get(key+'comfy_quant',{})
                a,b=item.get('data_offsets',[0,0])
                if not 0<b-a<=4096 or item.get('dtype')!='U8':raise ValueError('Missing comfy_quant / 量子化設定がありません '+key)
                f.seek(start+a)
                meta=json.loads(f.read(b-a))
                for spec in (meta,overrides.get(key[:-1],meta)):
                    if spec.get('format')!='int8_tensorwise' or spec.get('convrot') is not True or spec.get('convrot_groupsize')!=256:
                        raise ValueError(f'Expected ConvRot-256 / 設定を確認してください {key}')
                # ctq 1.3.0 omits per_row in the header only. Both layouts must still have actual row scales.
                def normalized(spec):
                    return {'per_row':True,**spec}
                if meta.get('per_row',True) is not True or normalized(overrides.get(key[:-1],meta))!=normalized(meta):
                    raise ValueError('Conflicting quantization metadata / 量子化設定が一致しません '+key)
    if sum(v.get('dtype')=='I8' for k,v in h.items() if k.endswith('.weight'))!=168:
        raise ValueError('Expected 168 INT8 weights / INT8 の投影層の数が不正です')

def baseline(src,out,progress=None,created=None,device='cpu',seed=8531,runtime=None,monitor=None):
    src,out=Path(src).absolute(),Path(out).absolute()
    prefix=inspect(src)
    if os.path.lexists(out): raise FileExistsError(out)
    if runtime is None:
        from environment import find_ctq,package_for_ctq
        runtime=package_for_ctq(find_ctq(sys.executable),sys.executable)
    if not runtime.get('ctq_package'):raise ValueError('ctq unavailable / 環境設定で ctq を確認してください')
    package=Path(runtime['ctq_package'])
    exe=runtime.get('ctq','ctq')
    pattern='^(?!'+prefix.replace('.','[.]')+'layers[.][0-9]+[.]proj[.])'
    tmp=out.with_name('.ctq-'+uuid.uuid4().hex+'.safetensors')
    args=[str(exe),'-i',str(src),'-o',str(tmp),'--int8','--scaling-mode','row','--convrot','--convrot-group-size','256','--comfy_quant','--save-quant-metadata','--simple','--optimizer','original','--exclude-layers',pattern,'--device',device,'--manual-seed',str(seed)]
    # ctq still computes simulated outputs even under --simple. For bias-free
    # projections they feed neither learned rounding nor bias correction.
    if not any(not re.match(pattern,k) and k.endswith('.bias') for k in header(src)):
        args.extend(['--calib-samples','1'])
    print(subprocess.list2cmdline(args),flush=True)
    # Invoke the same entry point directly so cancellation also stops the Python process.
    python=Path(runtime['ctq_python'])
    threads=str(min(8,os.cpu_count() or 4))
    env={**os.environ,'OMP_NUM_THREADS':threads,'MKL_NUM_THREADS':threads,'PYTHONUTF8':'1','PYTHONUNBUFFERED':'1'}
    if device=='cuda':
        python=Path(sys.executable)
        base=getattr(sys,'_base_executable',sys.executable)
        env['NVIDIA_TF32_OVERRIDE']='0'
    else:
        env['CUDA_VISIBLE_DEVICES']=''
        base=runtime.get('ctq_base') or str(python)
    if Path(base)!=python:env['__PYVENV_LAUNCHER__']=str(python)
    args=[str(base),'-B','-s',str(Path(__file__).with_name('ctq_cuda.py')),str(package),device,*args[1:]]
    try:
        with subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace',
                              env=env,creationflags=0x08000000) as child:
            if monitor:monitor.excluded.add(child.pid)
            try:
                for line in child.stdout:
                    print(line,end='')
                    m=re.search(r'\((\d+)/(\d+)\) Processing',line)
                    if m and progress:progress('ctq',int(m[1]),int(m[2]),device.upper())
            except BaseException:
                if child.poll() is None:child.terminate()
                raise
            if child.wait():raise RuntimeError('ctq failed / 実行記録を確認してください')
        verify_control(tmp)
        h=header(tmp)
        for k,v in header(src).items():
            if k=='__metadata__': continue
            if re.match(pattern,k):
                if h.get(k,{}).get('dtype')!=v['dtype']: raise ValueError(k)
            elif k.endswith('.weight') and h[k]['dtype']!='I8': raise ValueError(k)
        tmp.rename(out)
        if created:created(out)
        print(out,out.stat().st_size,flush=True)
    finally:
        tmp.unlink(missing_ok=True)

if __name__=='__main__': baseline(*sys.argv[1:])
