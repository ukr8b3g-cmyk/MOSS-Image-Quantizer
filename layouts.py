"""Shared conversion and verification rules, usable without PyTorch."""
import json
from analysis import analyze,SHAPES
from baseline import header,quant_layers
from settings import SUFFIXES

# Only use the SFT preset for that exact reference. Renaming a merge must not affect the result.
SFT_SHA256='f96738d8116d78b7316b57c663d8c98591ddafab7488f48e3099b7655e34ab6f'
BASE_SHA256='cacd158728a1fb9e57c408a922b54752ec71fceb566b3821269927964e62b41f'

def reference_type(digest):
    return {SFT_SHA256:'sft',BASE_SHA256:'base'}.get(digest,'custom')

def balanced_strategy(profile,digest):
    if profile in ('base','sft'):return profile
    if profile!='auto':raise ValueError('Invalid Balanced profile')
    kind=reference_type(digest)
    return 'sensitivity' if kind=='custom' else kind

def protected_layers(strategy,scores):
    if strategy=='base':return [*range(11),12]
    if strategy=='sft':return [*range(10),11,12]
    if strategy!='sensitivity' or len(scores)!=42:
        raise ValueError('Missing sensitivity scores / 42層の感度を取得できませんでした')
    return sorted(range(42),key=scores.__getitem__,reverse=True)[:12]

def mode_for(mode,i,kind,protect):
    if mode not in SUFFIXES:raise ValueError('Unknown format / 不明な量子化形式です')
    if mode=='quality' and kind=='o':return 'bf16'
    if mode=='balanced' and kind=='o' and i in protect:return 'bf16'
    if mode=='balanced' and kind=='ffn_up_gate':return 'w6'
    if mode=='compact':
        if kind=='ffn_up_gate':return 'w4'
        if kind=='qkv':return 'w6'
    return mode if mode in ('int8','fp8') else 'hq'

PRECISIONS={'int8':'INT8','hq':'INT8','fp8':'FP8','w4':'W4A8','w6':'W6A8','bf16':'BF16'}

def format_metadata(mode,counts):
    """Keep the model preset separate from the numeric formats of its projections."""
    label=SUFFIXES[mode].replace('-',' ')
    return {'moss_format':label,'counts':json.dumps(dict(counts),sort_keys=True)}

def verify_candidate(path,mode):
    h=header(path)
    meta=h.get('__metadata__',{})
    if meta.get('preset')!=mode or meta.get('moss_role','candidate')!='candidate':
        raise ValueError(f'Preset mismatch / 形式が異なります {path}')
    # This exporter writes only local comfy_quant. An overriding table changes ComfyUI's behavior.
    if quant_layers(h):raise ValueError('Unexpected quantization overrides / 量子化設定が重複しています')
    data=analyze(path)
    if 'moss_format' in meta:
        expected=format_metadata(mode,data['counts'])
        recipe=json.loads(meta.get('moss_recipe','{}'))
        if (meta['moss_format']!=expected['moss_format'] or json.loads(meta.get('counts','{}'))!=data['counts']
                or not isinstance(recipe,dict) or recipe.get('mode')!=mode):
            raise ValueError('Inconsistent model metadata / モデルの形式と内訳が一致しません')
    protected={r['index'] for r in data['layers'] if r['kind']=='o' and r['format']=='BF16'}
    if mode=='balanced':
        recorded=json.loads(meta.get('moss_recipe','{}')).get('protected',list(protected))
        if len(protected)!=12 or set(recorded)!=protected:raise ValueError('Invalid protected layers / BF16 の保護層が一致しません')
    for layer in data['layers']:
        fmt=mode_for(mode,layer['index'],layer['kind'],protected)
        expected=(PRECISIONS[fmt],{'fp8':'F8_E4M3','bf16':'BF16'}.get(fmt,'I8'))
        key=f"layers.{layer['index']}.proj.{layer['kind']}."
        n,k=SHAPES[layer['kind']]
        valid=(layer['format'],layer['storage'])==expected
        if fmt in ('int8','hq'):
            scale=h.get(key+'weight_scale',{})
            valid&=(layer['convrot'] is True and layer['per_row'] is True and layer['rotation']==256
                    and scale.get('shape') in ([n,1],[n]) and scale.get('dtype') in ('F32','F16','BF16'))
        elif fmt in ('w4','w6'):
            bits,group=(4,32) if fmt=='w4' else (6,64)
            valid&=layer['rotation']==256 and layer['group']==group and h[key+'weight']['shape']==[n,k*bits//8]
            valid&=h.get(key+'weight_s_channel',{}).get('shape')==[n] and h.get(key+'weight_s_rel',{}).get('shape')==[n,k//group]
            if fmt=='w4':valid&=h.get(key+'weight_codebook',{}).get('shape')==[16]
        elif fmt=='fp8':
            scale=h.get(key+'weight_scale',{})
            valid&=scale.get('shape') in ([],[1]) and scale.get('dtype') in ('F32','F16','BF16')
        if not valid:
            raise ValueError(f'Layer format mismatch / 層の形式が異なります {layer["index"]} {layer["kind"]}')
    return data
