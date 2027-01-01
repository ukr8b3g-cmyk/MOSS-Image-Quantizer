"""Read only safetensors headers and tiny Comfy per-layer format records."""
import json,os
from collections import Counter
from pathlib import Path
from baseline import read_header

SHAPES={'qkv':(9216,3072),'o':(3072,3072),'ffn_up_gate':(16384,3072),'ffn_down':(3072,8192)}
QUANTS={'int8_tensorwise':'INT8','w6a8_int8':'W6A8','asym_w4a8_int8':'W4A8',
        'w5a8_int8':'W5A8','w3a8_int8':'W3A8','convrot_w4a4':'W4A4',
        'float8_e4m3fn':'FP8','float8_e5m2':'FP8'}
FLOATS={'BF16':'BF16','F16':'FP16','F32':'FP32','F8_E4M3':'FP8','F8_E5M2':'FP8'}

def analyze(path,scores=None):
    p=Path(path)
    if p.suffix.lower()!='.safetensors' or not p.is_file():raise ValueError('Choose a .safetensors file / モデルを選択してください')
    layers=[]
    counts=Counter()
    with open(p,'rb') as f:
        size=os.fstat(f.fileno()).st_size
        h=read_header(f)
        start=f.tell()
        prefix='model.diffusion_model.' if 'model.diffusion_model.layers.0.proj.o.weight' in h else ''
        meta=h.pop('__metadata__',{})
        # Count auxiliary tensors once per projection, including nested scale metadata.
        extras=Counter()
        for name,item in h.items():
            parent,marker,tail=name.partition('.proj.')
            if not marker:continue
            kind,sep,suffix=tail.partition('.')
            if sep and suffix!='weight':
                a,b=item['data_offsets']
                extras[parent+marker+kind+sep]+=b-a
        def offsets(v):
            a,b=v['data_offsets']
            if not 0<=a<=b<=size-start:raise ValueError('Invalid tensor offsets / ファイルが不完全です')
            return a,b
        def record(v):
            if not v:return {}
            a,b=offsets(v)
            if b-a>16384 or v['dtype']!='U8':return {}
            f.seek(start+a)
            obj=json.loads(f.read(b-a))
            return obj if isinstance(obj,dict) else {}
        for kind,(n,k) in SHAPES.items():
            for i in range(42):
                key=prefix+f'layers.{i}.proj.{kind}.'
                w=h.get(key+'weight')
                if not w or len(w['shape'])!=2 or w['shape'][0]!=n:
                    raise ValueError(f'Expected MOSS-Image / MOSS-Image の層が見つかりません ({key}weight)')
                spec=record(h.get(key+'comfy_quant'))
                dtype=w['dtype']
                fmt=QUANTS.get(spec.get('format'),FLOATS.get(dtype,'?'))
                if fmt in ('BF16','FP16','FP32','FP8','INT8') and w['shape'][1]!=k:
                    raise ValueError('Unexpected shape / 想定外の形状 '+key)
                a,b=offsets(w)
                params=spec.get('params',{})
                layers.append(dict(index=i,kind=kind,format=fmt,storage=dtype,bytes=b-a+extras[key],
                    convrot=spec.get('convrot'),per_row=spec.get('per_row',True),
                    rotation=spec.get('convrot_groupsize',params.get('convrot_groupsize')),
                    group=spec.get('group_size',params.get('group_size')),
                    score=scores[i] if kind=='o' and scores and len(scores)==42 else None))
                counts[fmt]+=1
    return dict(name=p.name,size=size,counts=dict(counts),layers=layers,
                source=meta.get('source',''),preset=meta.get('preset',''),source_sha256=meta.get('moss_source_sha256',''),
                role=meta.get('moss_role',''),
                other=size-sum(layer['bytes'] for layer in layers))
