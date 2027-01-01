"""Native Comfy layouts. GPTQ runs on rotated calibration inputs, in column tiles."""
import json, os, uuid, re
from pathlib import Path
from collections import Counter
import torch as t
from safetensors import safe_open
from safetensors.torch import save_file
from layouts import mode_for,PRECISIONS,format_metadata,verify_candidate
from proof import recipe,sha256
from tracking import write_count
from baseline import inspect

def open_weights(path):
    # On Windows the default torch-backed map can fault on the first storage
    # slice of a 10 GB model. Read just the requested tensor instead.
    if os.name == 'nt':
        try:
            return safe_open(str(path), framework='pt', device='cpu', backend='pread')
        except TypeError as exc:
            raise RuntimeError('Update safetensors for Windows / safetensors を更新してください (>=0.8.0)') from exc
    return safe_open(str(path), framework='pt', device='cpu')

def rotate(w):
    from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight
    return rotate_int8_convrot_weight(w.float(),256)

def _panel(w,h,e,out):
    # Transposed weights for contiguous per-column updates.
    for j in range(w.shape[0]):
        a=w[j]
        b=a.round().clamp_(-127,127)
        out[j].copy_(b)
        e[j].copy_((a-b)/h[j,j])
        w[j+1:].addr_(h[j,j+1:],e[j],alpha=-1)

class Panel:
    def __init__(self,n,device,tile):
        self.w=t.empty((tile,n),device=device)
        self.h=t.eye(tile,device=device)
        self.e=t.empty_like(self.w)
        self.out=t.empty_like(self.w,dtype=t.int8)
        self.graph=None
        if self.w.is_cuda:
            stream=t.cuda.Stream()
            stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(stream):
                self.w.zero_()
                _panel(self.w,self.h,self.e,self.out)
            t.cuda.current_stream().wait_stream(stream)
            self.graph=t.cuda.CUDAGraph()
            with t.cuda.graph(self.graph):
                _panel(self.w,self.h,self.e,self.out)
    def apply(self,w,h):
        self.w.copy_(w)
        self.h.copy_(h)
        if self.graph: self.graph.replay()
        else: _panel(self.w,self.h,self.e,self.out)
        return self.out,self.e

def gptq(rot,rows,panels,block=128):
    # Float32 Hessian with diagonal damping. No K x K matrix is retained across layers.
    if rows.ndim!=2 or not len(rows) or rows.shape[1]!=rot.shape[1] or not t.isfinite(rows.float().abs().amax()):
        raise ValueError('Invalid calibration inputs / キャリブレーションの入力が不正です')
    x=rotate(rows)
    h=x.T@x/len(x)
    h.diagonal().add_(h.diagonal().mean().clamp_min(1e-12)*0.01)
    u=t.linalg.cholesky(t.cholesky_inverse(t.linalg.cholesky(h)),upper=True)
    del h
    n,k=rot.shape
    scale=(rot.abs().amax(dim=1,keepdim=True)/127).clamp_min_(1e-30)
    w=(rot/scale).T.contiguous()
    quant=t.empty_like(w,dtype=t.int8)
    key=(n,block)
    if key not in panels: panels[key]=Panel(n,w.device,block)
    for i in range(0,k,block):
        end=i+block
        res,err=panels[key].apply(w[i:end],u[i:end,i:end])
        quant[i:end].copy_(res)
        if end<k: w[end:].addmm_(u[i:end,end:].T,err,alpha=-1)
    return quant.T.contiguous(),scale

def encode(w,fmt,rows,panels):
    if fmt=='bf16':return {'weight':w.cpu()}
    if fmt=='fp8':
        s=(w.float().abs().amax()/448).clamp_min_(1e-30)
        data=dict(weight=(w.float()/s).clamp_(-448,448).to(t.float8_e4m3fn),weight_scale=s.reshape(1))
        meta={'format':'float8_e4m3fn'}
    elif fmt in ('int8','hq'):
        from comfy_kitchen.backends.eager import quantization as q
        z=rotate(w)
        a,s=gptq(z,rows,panels) if fmt=='hq' else q.quantize_int8_rowwise(z)
        data=dict(weight=a,weight_scale=s)
        meta=dict(format='int8_tensorwise',convrot=True,convrot_groupsize=256)
    elif fmt in ('w4','w6'):
        from comfy_kitchen.backends.eager import w4a8_int8 as low
        bits,g=(6,64) if fmt=='w6' else (4,32)
        packed,rel,ch,corr,book=low.quantize_w4a8_int8_weight(w.float(),group_size=g,bits=bits,codebook=bits==4)
        data=dict(weight=packed,weight_s_rel=rel,weight_s_channel=ch)
        if book is not None:data['weight_codebook']=book
        if corr is not None:raise ValueError('unexpected asymmetric correction')
        meta=dict(format='w6a8_int8' if bits==6 else 'asym_w4a8_int8',group_size=g,
                  convrot_groupsize=256,symmetric=True,codebook=book is not None)
    else:raise ValueError('Unknown encoding / 不明な量子化方式です')
    data['comfy_quant']=t.tensor(list(json.dumps(meta).encode()),dtype=t.uint8)
    return {k:v.contiguous().cpu() for k,v in data.items()}

def export(c,outputs,calibration,protect,progress,device='cuda',created=None,source_hash=None,cancel=None):
    src=c['source']
    prefix=inspect(src)
    panels={}
    # Each output holds references to shared CPU tensors, including identical GPTQ layers.
    stores={m:{} for m in outputs}
    counts={m:Counter() for m in outputs}
    with open_weights(src) as f:
        j=0
        for key in f.keys():
            name=key.removeprefix(prefix)
            match=re.fullmatch(r'layers\.(\d+)\.proj\.(o|qkv|ffn_up_gate|ffn_down)\.weight',name)
            if not match:
                raw=f.get_tensor(key)
                for store in stores.values():store[name]=raw
                continue
            i,kind=int(match[1]),match[2]
            j+=1
            if j==1:progress('quant',0,168,name)
            w=f.get_tensor(key).to(device)
            if not t.isfinite(w.float().abs().amax()):raise ValueError(name)
            cache={}
            for mode,store in stores.items():
                fmt=mode_for(mode,i,kind,protect)
                counts[mode][PRECISIONS[fmt]]+=1
                if fmt not in cache:
                    rows=calibration[(i,kind)].to(device) if fmt=='hq' else None
                    cache[fmt]=encode(w,fmt,rows,panels)
                for suffix,v in cache[fmt].items():store[name[:-6]+suffix]=v
            del w
            progress('quant',j,168,name)
        source_id=source_hash() if callable(source_hash) else source_hash or sha256(src)
        for pos,(mode,path) in enumerate(outputs.items()):
            # Capture before notifying the parent, even if the worker holds the GIL during save_file.
            size=sum(v.numel()*v.element_size() for v in stores[mode].values())
            progress('save',pos,len(outputs),dict(name=path.name,size=size,start=write_count(os.getpid())))
            tmp=Path(os.environ.get('MOSS_SAVE_DIR',path.parent))/('.moss-'+uuid.uuid4().hex+'.safetensors')
            try:
                meta={'preset':mode,'source':Path(src).name,**format_metadata(mode,counts[mode]),'algorithm':'MOSS Quantizer 0.2',
                      'moss_role':'candidate','moss_source_sha256':source_id,
                      'moss_recipe':json.dumps(recipe(c,mode,protect),sort_keys=True)}
                save_file(stores[mode],str(tmp),metadata=meta)
                # On Windows even opening a file for validation may reserve
                # its size in commit. Release this output before reopening it.
                expected=set(stores[mode])
                stores.pop(mode).clear()
                with open_weights(tmp) as r:
                    if set(r.keys())!=expected:raise ValueError('Incomplete file')
                    if r.metadata()!=meta:raise ValueError('Model metadata mismatch / 保存したモデルのメタデータが一致しません')
                # Verify actual projection types and Comfy settings before publishing the file.
                verify_candidate(tmp,mode)
                if cancel:cancel()
                if os.path.lexists(path):raise FileExistsError(path)
                tmp.rename(path)
                if created:created(path)
            finally:tmp.unlink(missing_ok=True)
            progress('save',pos+1,len(outputs),path.name)
    return counts
