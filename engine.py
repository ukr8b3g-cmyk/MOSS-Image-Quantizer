"""Private Comfy inference process. No server, custom nodes or running UI touched."""
import os, sys, time, gc, statistics, math
if not os.environ.get('MOSS_COMFY'):
    raise RuntimeError('Select ComfyUI / 実行環境で ComfyUI を指定してください')
sys.path.insert(0,os.environ['MOSS_COMFY'])
import torch as t
import numpy as np
from PIL import Image
import comfy.model_management as mm
import comfy.sd as sd
import comfy.sample as sample
import comfy.utils
from codec import rotate
from comfy_kitchen.backends.eager import quantization as q

def execution_info():
    from comfy.ldm.modules.attention import optimized_attention
    return dict(attention=getattr(optimized_attention,'__name__',type(optimized_attention).__name__),
                deterministic=t.are_deterministic_algorithms_enabled(),
                cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG','default'),
                cudnn=t.backends.cudnn.version(),matmul=t.get_float32_matmul_precision())

def release():
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    t.cuda.empty_cache()

def encode_text(c,texts,progress):
    progress('text',0,len(texts),'Qwen3.5')
    te=sd.load_clip(ckpt_paths=[c['te']],clip_type=sd.CLIPType.MOSS_IMAGE,disable_dynamic=True)
    cond={}
    for i,text in enumerate(texts):
        cond[text]=te.encode_from_tokens_scheduled(te.tokenize(text))
        for pair in cond[text]:pair[0]=pair[0].cpu()
        progress('text',i+1,len(texts),'Qwen3.5')
    del te
    release()
    return cond

def generate(model,cond,prompt,c,size,steps,seed,callback,inputs=None):
    if inputs is None:
        latent=t.zeros(1,128,size//16,size//16)
        noise=sample.prepare_noise(latent,seed)
    else:latent,noise=inputs
    return sample.sample(model,noise,steps,c['cfg'],'euler','simple',cond[prompt],cond[''],latent,
                         disable_pbar=True,seed=seed,callback=callback).cpu()

def sensitivity(net,probes,cfg,progress):
    """Re-run each o projection and its downstream blocks. Inputs saved pre-mutation."""
    from comfy.ldm.moss_image.model import modulated_rms_norm,timestep_embedding
    scores=[]
    for idx,layer in enumerate(net.layers):
        if idx==0:progress('rank',0,42,'proj.o')
        linear=layer.proj['o']
        w,s=q.quantize_int8_rowwise(rotate(linear.weight.to('cuda')))
        def replace(module,args,result):
            x,a=q.quantize_int8_rowwise(rotate(args[0].flatten(0,-2)))
            return ((x.float()@w.float().T)*a*s.T).view_as(result).to(result.dtype)
        handle=linear.register_forward_hook(replace)
        observed={}
        try:
            for step,branch,states,mod,pe,opts,head,tokens,ref in probes:
                x=states[idx].to('cuda',copy=True)
                for j in range(idx,42):
                    opts['block_index']=j
                    x=net.layers[j](x,mod,pe,opts)
                pred=net.final_linear_video(modulated_rms_norm(x[:,:tokens],net.final_norm_video,*head))
                for n,b in enumerate(branch):
                    observed[step,b]=(pred[n].float(),ref[n].float())
        finally:handle.remove()
        errors=[]
        for step in sorted({k[0] for k in observed}):
            y,r=observed[step,0]
            if cfg!=1:
                yn,rn=observed[step,1]
                y=yn+cfg*(y-yn)
                r=rn+cfg*(r-rn)
            errors.append((y-r).square().sum()/r.square().sum().clamp_min(1e-12))
        scores.append(float(t.stack(errors).mean()))
        progress('rank',idx+1,42,'proj.o')
    return scores

def calibrate(c,cond,progress):
    progress('load',0,1,'BF16')
    model=sd.load_diffusion_model(c['source'],disable_dynamic=True)
    net=model.model.diffusion_model
    steps=c['calsteps']
    picks={0,steps//2,steps-1}
    rows={}
    probes=[]
    handles=[]
    rank=c['auto'] and 'balanced' in c['modes']
    def grab(key):
        def capture(module,args):
            if step not in picks:return
            x=args[0].flatten(0,-2)
            n=min(len(x),c['rows'])
            ix=(t.arange(n,device=x.device)*len(x)//n+(step+scene)%max(1,len(x)//n))
            rows.setdefault(key,[]).append(x.index_select(0,ix).detach())
        return capture
    def before(module,args):
        if measuring:states.append(args[0].cpu().clone())
    def start(module,args,kwargs):
        nonlocal states,measuring,branch,tokens
        measuring=rank and scene==0 and step in picks
        if measuring:
            states=[]
            tokens=args[0].shape[-1]*args[0].shape[-2]
            opts=kwargs.get('transformer_options',args[3] if len(args)>3 else {})
            branch=list(opts['cond_or_uncond'])
    def last(module,args,out):
        nonlocal tail
        if measuring:tail=(args[1],args[2],dict(args[3]))
    def head_hook(module,args,out):
        nonlocal head
        if measuring:
            shift,scale=out.unflatten(-1,(2,-1)).unsqueeze(2).unbind(1)
            head=(scale,shift)
    def end(module,args,out):
        if measuring:probes.append((step,branch,states,*tail,head,tokens,out.flatten(2).transpose(1,2).clone()))
    measuring=False
    states=branch=tokens=tail=head=None
    if rank:
        handles.extend([net.register_forward_pre_hook(start,with_kwargs=True),net.layers[-1].register_forward_hook(last),
            net.video_head_modulation.register_forward_hook(head_hook),net.register_forward_hook(end)])
    for i,layer in enumerate(net.layers):
        if rank:handles.append(layer.register_forward_pre_hook(before))
        for kind,linear in layer.proj.items():
            handles.append(linear.register_forward_pre_hook(grab((i,kind))))
    try:
        progress('cal',0,len(c['cal'])*steps,'BF16')
        for scene,prompt in enumerate(c['cal']):
            step=0
            def callback(i,*_):
                nonlocal step
                step=i+1
                progress('cal',scene*steps+step,len(c['cal'])*steps,'BF16')
            generate(model,cond,prompt,c,c['calsize'],steps,c['seed']+10000+scene,callback)
            for key,chunks in rows.items():
                rows[key]=[t.cat(chunks).cpu()] if all(x.device.type=='cuda' for x in chunks) else [t.cat([x.cpu() for x in chunks])]
    finally:
        for h in handles:h.remove()
    if len(rows)!=168:raise ValueError(f'Calibration hooks: {len(rows)}/168')
    scores=sensitivity(net,probes,c['cfg'],progress) if rank else []
    return {k:v[0] for k,v in rows.items()},scores


def benchmark(c,cond,models,run,progress,monitor,proof):
    from proof import tensor_digest,fingerprint,compare_stages
    send=progress
    def progress(*event):
        if monitor.busy:
            raise RuntimeError('GPU conflict, sampling stopped / 別の GPU 処理または監視エラーを検出し、計測を中止しました '+str(sorted(monitor.busy)))
        send(*event)
    measured={}
    def conditioning(text):
        pairs=[]
        for prompt in (text,''):
            for tensor,extra in cond[prompt]:
                pairs.append([tensor_digest(tensor),{k:tensor_digest(v) for k,v in extra.items() if t.is_tensor(v)}])
        return fingerprint(pairs)
    embeddings=[conditioning(text) for text in c['tests']]
    total=c['repeats']*len(models)*len(c['tests'])
    for trial in range(1,c['repeats']+1):
        for label,path in models.items():
            progress('load',0,1,label)
            model=sd.load_diffusion_model(str(path),disable_dynamic=True)
            net=model.model.diffusion_model
            fmts={}
            for block in net.layers:
                for proj in block.proj.values():
                    fmt=getattr(proj,'quant_format',None) or 'bf16'
                    fmts[fmt]=fmts.get(fmt,0)+1
            if label!='bf16' and fmts.get('bf16')==168:raise RuntimeError('Quantized layout not loaded')
            progress('warm',0,1,label)
            generate(model,cond,c['tests'][0],c,c['size'],2,c['seed'],lambda j,*_:progress('warm',j+1,2,label))
            t.cuda.synchronize()
            progress('sample',0,len(c['tests'])*c['steps'],label)
            for i,prompt in enumerate(c['tests']):
                def cb(j,*_):progress('sample',i*c['steps']+j+1,len(c['tests'])*c['steps'],label)
                seed=c['seed']+i
                initial=t.zeros(1,128,c['size']//16,c['size']//16)
                noise=sample.prepare_noise(initial,seed)
                digest=tensor_digest(noise)
                t.cuda.reset_peak_memory_stats()
                t.cuda.synchronize()
                start=time.perf_counter()
                latent=generate(model,cond,prompt,c,c['size'],c['steps'],seed,cb,inputs=(initial,noise))
                t.cuda.synchronize()
                duration=time.perf_counter()-start
                row=dict(mode=label,scene=i+1,repeat=trial,seconds=round(duration,4),
                         gib=round(t.cuda.max_memory_allocated()/2**30,3),formats=fmts,seed=seed,
                         noise=digest,conditioning=embeddings[i],latent=tensor_digest(latent))
                measured[trial,i,label]=(row,latent)
                print(label,trial,i,duration,fmts,flush=True)
            del model,net,block,proj
            release()
    progress('decode',0,total,'VAE')
    vae=sd.VAE(sd=comfy.utils.load_torch_file(c['vae'],safe_load=True))
    trials=[]
    # One reference per prompt and repetition. Only the first repetition produces PNGs.
    for trial in range(1,c['repeats']+1):
        for i in range(len(c['tests'])):
            ref_row,ref_latent=measured[trial,i,'bf16']
            for label in models:
                row,latent=measured[trial,i,label]
                if row['noise']!=ref_row['noise']:raise ValueError('Initial noise mismatch / 初期ノイズが一致しません')
                pixels=vae.decode(latent).float().cpu()[0].clamp(0,1)
                if not t.isfinite(pixels).all() or pixels.std()<1e-5:raise ValueError('Invalid image')
                file=None
                if trial==1 and c.get('images',True):
                    file=f'{label}-{i+1}.png'
                    Image.fromarray((pixels*255).round().byte().numpy()).save(run/file)
                if label=='bf16':ref=pixels
                diff=pixels-ref
                mse=float(diff.square().mean())
                cosine=float(t.nn.functional.cosine_similarity(latent.double().flatten(),ref_latent.double().flatten(),dim=0).clamp(-1,1))
                row.update(pixels=tensor_digest(pixels),psnr=round(-10*math.log10(mse),3) if mse else None,
                           mae=round(float(diff.abs().mean())*255,4),cos=round(cosine,6),file=file)
                trials.append(row)
                progress('decode',len(trials),total,label)
    records=[]
    for label in models:
        for i in range(len(c['tests'])):
            group=[measured[trial,i,label][0] for trial in range(1,c['repeats']+1)]
            # The preview and quality columns describe the first trial, never a composite image.
            records.append(dict(group[0],seconds=round(statistics.median(r['seconds'] for r in group),4),
                                gib=max(r['gib'] for r in group)))
    differences=compare_stages(records,trials)
    return dict(records=records,trials=trials,repeats=c['repeats'],differences=differences,verification=proof,
                gpu=t.cuda.get_device_name(),torch=str(t.__version__),busy=sorted(monitor.busy))
