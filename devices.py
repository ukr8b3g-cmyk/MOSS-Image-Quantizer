"""Device discovery without creating CUDA contexts in the browser server."""
import csv
import math
import os
import subprocess

MIN_ADVANCED_MIB=11500
MIN_SIMPLE_MIB=2200

def query(device=None):
    args=['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu,temperature.gpu,driver_version,compute_cap',
          '--format=csv,noheader,nounits']
    if device is not None:args+=['-i',str(device)]
    lines=subprocess.check_output(args,stderr=subprocess.DEVNULL,timeout=6,
                                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).decode('utf8','replace')
    result=[]
    for row in csv.reader(lines.splitlines(),skipinitialspace=True):
        if not row:continue
        index,uid,name,total,free,pct,temp,driver,capability=(x.strip() for x in row)
        if not (total.isdigit() and free.isdigit() and pct.isdigit()):continue
        result.append(dict(index=int(index),uuid=uid,name=name,total=int(total),free=int(free),
                           used=int(total)-int(free),percent=int(pct),temp=int(temp) if temp.isdigit() else None,driver=driver,
                           capability=float(capability) if capability.replace('.', '', 1).isdigit() else None))
    return result

def discover():
    if os.environ.get('CUDA_VISIBLE_DEVICES','all').strip() in ('','-1'):return []
    try:cards=query()
    except (OSError,subprocess.SubprocessError,ValueError):return []
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        mask=[x.strip() for x in os.environ['CUDA_VISIBLE_DEVICES'].split(',') if x.strip()]
        cards=[g for g in cards if any(v==str(g['index']) or
               (v.startswith('GPU-') and g['uuid'].startswith(v)) for v in mask)]
    return cards

def select(cards,choice):
    if choice=='cpu':return None
    if choice and choice!='auto':
        for g in cards:
            if choice in (str(g['index']),g['uuid']):return g
        raise ValueError('Selected GPU unavailable / 選択した GPU がありません。環境設定で選び直してください')
    return max(cards,key=lambda g:(g['total']>=MIN_ADVANCED_MIB and (g.get('capability') or 0)>=8,
                                  g['total'],g['free'],-g['index']),default=None)

def needs_cal(c):
    return not c['reuse'] and bool(set(c['modes'])-{'fp8','int8'})

def required(c):
    """MiB guard based on model residency, resolution and stored calibration rows."""
    if not (needs_cal(c) or c['compare']):return MIN_SIMPLE_MIB
    # The 16 GiB test system peaks at ~10 GiB of PyTorch allocations for BF16 at 1024.
    # Allow extra space for the CUDA context, large inputs and sampling hooks.
    size=max(c['size'] if c['compare'] else 0,c['calsize'] if needs_cal(c) else 0)
    extra=math.ceil(max(0,size*size-1024**2)*1024/(1024**2))
    if needs_cal(c):
        rows=min(c['rows'],(c['calsize']//16)**2+512)
        extra+=math.ceil(max(0,rows-64)*42*(3072*3+8192)*min(c['calsteps'],3)*2/2**20)
    return MIN_ADVANCED_MIB+extra

def execution(c,cards,choice):
    g=select(cards,choice)
    need=required(c)
    simple=not (needs_cal(c) or c['compare'])
    if not g or g['total']<need:
        if simple and (not g or choice in ('auto','cpu','')):
            return dict(device='cpu',gpu='',memory=0,card=None)
        if not g:raise ValueError('Select an NVIDIA GPU or save only FP8 or INT8 ConvRot / NVIDIA GPU を選ぶか、FP8・INT8 ConvRot の変換保存を選んでください')
        raise ValueError(f'GPU {g["index"]} · {g["total"]} MiB / {need} MiB required. Try FP8 or INT8 ConvRot export / 必要な空き VRAM は {need} MiB です。FP8・INT8 ConvRot の変換保存も利用できます')
    return dict(device='cuda',gpu=g['uuid'],memory=need,card=g)
