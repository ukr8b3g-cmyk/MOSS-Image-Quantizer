"""Tiny metadata fixtures for tests. Payloads are intentionally too small for inference."""
import json
from pathlib import Path
import sys
from settings import defaults,normalize,FORMATS
from analysis import SHAPES

def write_tensors(path,items,meta=None):
    header={}
    data=bytearray()
    for name,(dtype,shape,content) in items.items():
        header[name]=dict(dtype=dtype,shape=shape,data_offsets=[len(data),len(data)+len(content)])
        data.extend(content)
    if meta:header['__metadata__']=meta
    raw=json.dumps(header).encode()
    raw+=b' '*(-len(raw)%8)
    path.write_bytes(len(raw).to_bytes(8,'little')+raw+data)
    return path

def model(path,prefix='',variant=0,quant=False,meta=None,override=None):
    items={}
    for name in ('shared_block_modulation','video_embedder','final_linear_video','text_embedder.proj'):
        items[prefix+name+'.weight']=('BF16',[2],b'same')
    for i in range(42):
        for kind,(n,k) in SHAPES.items():
            key=f'{prefix}layers.{i}.proj.{kind}.'
            value=variant if (i,kind)==(41,'ffn_down') else 0
            items[key+'weight']=('I8' if quant else 'BF16',[n,k],bytes((i,value)))
            if quant:
                spec=dict(format='int8_tensorwise',convrot=True,convrot_groupsize=256,per_row=True)
                raw=json.dumps(spec).encode()
                items[key+'comfy_quant']=('U8',[len(raw)],raw)
                items[key+'weight_scale']=('F32',[n,1],b'abcd')
    if override is not None:meta={**(meta or {}),'_quantization_metadata':json.dumps({'layers':override})}
    return write_tensors(path,items,meta)

def config_at(root):
    root=Path(root)
    paths={k:root/Path(defaults()[k]).name for k in ('te','vae')}
    paths['source']=root/'moss_image_base_bf16.safetensors'
    model(paths['source'])
    model(root/'moss_image_sft_bf16.safetensors',variant=3)
    write_tensors(paths['te'],{'model.language_model.embed_tokens.weight':('BF16',[248320,4096],b'ab'),
                   'model.language_model.layers.0.input_layernorm.weight':('BF16',[4096],b'ab'),
                   'model.language_model.layers.0.linear_attn.A_log':('F32',[32],b'cd')})
    write_tensors(paths['vae'],{'decoder.conv_in.weight':('BF16',[512,32,3,3],b'ab')})
    return normalize(dict({k:str(p) for k,p in paths.items()},dest=str(root/'test 出力'),action='compare',images=False))

CARD=dict(name='Test GPU',uuid='GPU-test',index=1,free=13312,total=16384,percent=0,used=3072,temp=41,driver='fixture')

def diagnosis():
    return dict(config=dict(python=sys.executable,comfy=str(Path(sys.executable).parent),gpu='auto',ctq=''),
                features=dict(moss=True,int8=True,fp8=True,w4=True,w6=True),python=True,cuda=True,compare=True,
                formats=dict.fromkeys(FORMATS,True),ctq_cpu=True,ctq_cuda=True,ctq={},counters=True,
                versions=dict(python='3.12',torch='test',comfy='test'),devices=[dict(CARD)],errors=[])

def result():
    rows=[dict(mode=mode,scene=i,psnr=22.5 if mode!='bf16' else None,mae=3.2,seconds=1.2,gib=6.1,
               cos=0.989,formats={},file=None,noise='n',latent='l',conditioning='c',pixels='p')
          for mode in ('bf16','ctq','hq') for i in (1,2,3)]
    return dict(records=rows,gpu='Test GPU',torch='test',busy=[])
