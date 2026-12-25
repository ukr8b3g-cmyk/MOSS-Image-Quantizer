"""Collect the same GPTQ inputs and sensitivity probes on either backend."""
import torch as t
from comfy_kitchen.backends.eager import quantization as q
from codec import rotate

def sensitivity(net,probes,cfg,progress,modulated_rms_norm):
    """Re-run each o projection and its downstream blocks. Inputs saved pre-mutation."""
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

def collect(net,model,cond,c,progress,rank,collect_activations,modulated_rms_norm):
    steps=c['calsteps']
    picks={0,steps//2,steps-1}
    rows={}
    probes=[]
    handles=[]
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
            collect_activations(model,cond,prompt,c,c['calsize'],steps,c['seed']+10000+scene,callback)
            for key,chunks in rows.items():
                rows[key]=[t.cat(chunks).cpu()] if all(x.device.type=='cuda' for x in chunks) else [t.cat([x.cpu() for x in chunks])]
    finally:
        for h in handles:h.remove()
    if len(rows)!=168:raise ValueError(f'Calibration hooks: {len(rows)}/168')
    scores=sensitivity(net,probes,c['cfg'],progress,modulated_rms_norm) if rank else []
    return {k:v[0] for k,v in rows.items()},scores
