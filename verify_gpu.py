"""Developer check for native CUDA layouts and the optional sensitivity pass."""
import math,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guard import Monitor,selected_luid
from settings import normalize
from worker import wait_for_gpu
from environment import initial,diagnose,require,model_candidates

def main():
    # Run with the selected ComfyUI Python. No server or custom nodes are started.
    cfg,_=initial()
    cfg['python']=sys.executable
    data=model_candidates(cfg['comfy'],os.environ.get('MOSS_BENCH_MODELS',''))
    if not data['source'] or not data['te']:raise SystemExit('Select models with MOSS_BENCH_MODELS')
    c=normalize(dict(source=data['source'][0],te=data['te'][0],calsteps=2,calsize=256,rows=16,modes=['balanced']))
    c['cal']=c['cal'][:1]
    rt=require(c,{},diagnose(cfg))
    os.environ.update(CUDA_VISIBLE_DEVICES=rt['gpu'],MOSS_COMFY=rt['comfy'],MOSS_GPU_UUID=rt['gpu'])
    wait_for_gpu(rt,lambda *x:None)
    monitor=Monitor(selected_luid())
    monitor.start()
    try:verify(c)
    finally:monitor.close()
    if monitor.busy:raise RuntimeError('GPU busy, discard results')
    print('PASS CUDA layouts and sensitivity')

def verify(c):
    import torch as t
    import engine
    import comfy.ops
    from codec import encode
    from safetensors import safe_open
    t.set_num_threads(4)
    def status(stage,i,n,detail):
        if i%10==0 or i==n:print(stage,i,n,detail,flush=True)
    with t.inference_mode():
        # Feed a complete attention output matrix through Comfy's real loader and forward path.
        with safe_open(c['source'],framework='pt') as f:
            from baseline import inspect
            w=f.get_tensor(inspect(c['source'])+'layers.3.proj.o.weight').cuda()
        t.manual_seed(177)
        x=t.randn(1,256,3072,dtype=t.bfloat16,device='cuda')
        ref=t.nn.functional.linear(x,w).float()
        ops=comfy.ops.mixed_precision_ops()
        for fmt in ['fp8','int8','hq','w6','w4']:
            state=encode(w,fmt,x[0],{})
            layer=ops.Linear(3072,3072,bias=False,device='cuda')
            layer.load_state_dict(state,strict=True)
            y=layer(x)
            delta=float((y.float()-ref).norm()/ref.norm())
            print(fmt,layer.quant_format,y.dtype,delta,flush=True)
            assert y.shape==ref.shape and 0<delta<0.2
        del w,layer,x,ref,y,state
        engine.release()
        cond=engine.encode_text(c,['']+c['cal'],status)
        rows,scores=engine.calibrate(c,cond,status,rank=True)
        assert len(scores)==42 and all(math.isfinite(s) and s>0 for s in scores)
        print('scores',len(rows),len(scores),'top',sorted(range(42),key=scores.__getitem__,reverse=True)[:12])

if __name__=='__main__':main()
