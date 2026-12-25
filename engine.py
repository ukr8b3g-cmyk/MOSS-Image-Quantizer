"""Private Comfy inference process. No server, custom nodes or running UI touched."""
import os, sys, gc
if not os.environ.get('MOSS_COMFY'):
    raise RuntimeError('Select ComfyUI / 実行環境で ComfyUI を指定してください')
sys.path.insert(0,os.environ['MOSS_COMFY'])
import torch as t
import comfy.model_management as mm
import comfy.sd as sd
import comfy.sample as sample
from calibration import collect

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

def collect_activations(model,cond,prompt,c,size,steps,seed,callback):
    """Run the calibration trajectory only. Hooks consume inputs, no output latent is retained."""
    latent=t.zeros(1,128,size//16,size//16)
    noise=sample.prepare_noise(latent,seed)
    sample.sample(model,noise,steps,c['cfg'],'euler','simple',cond[prompt],cond[''],latent,
                  disable_pbar=True,seed=seed,callback=callback)

def calibrate(c,cond,progress,*,rank):
    progress('load',0,1,'BF16')
    model=sd.load_diffusion_model(c['source'],disable_dynamic=True)
    net=model.model.diffusion_model
    from comfy.ldm.moss_image.model import modulated_rms_norm
    return collect(net,model,cond,c,progress,rank,collect_activations,modulated_rms_norm)
