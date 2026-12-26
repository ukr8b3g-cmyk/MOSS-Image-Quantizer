"""Short-lived import check. No CUDA context, model loads or package installs."""
import json
import sys
import platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

def probe(mode,directory):
    r={'python':sys.version_info>=(3,10),'base':getattr(sys,'_base_executable',sys.executable),
       'versions':{'python':platform.python_version()}}
    if not r['python']:
        r['error']='Python 3.10+ required'
        return r
    from importlib import metadata
    try:
        import torch
        import safetensors.torch
        if sys.platform=='win32':
            import inspect
            if 'backend' not in inspect.signature(safetensors.safe_open).parameters:
                raise RuntimeError('Update safetensors / safetensors を更新してください (>=0.8.0)')
        r.update(torch=True,safetensors=True,cuda=bool(torch.version.cuda),fp8=hasattr(torch,'float8_e4m3fn'))
        r['versions'].update(torch=str(torch.__version__),cuda=torch.version.cuda,safetensors=metadata.version('safetensors'))
    except Exception as exc:
        r['error']=str(exc)
        return r
    if mode in ('worker','native'):
        errors=[]
        try:
            import numpy
            r['versions']['numpy']=numpy.__version__
            r['numpy']=True
            if mode=='worker':
                from PIL import Image
                r['images']=True
        except Exception as e:errors.append(str(e))
        try:
            import packaging
            r['versions']['packaging']=packaging.__version__
            from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight,quantize_int8_rowwise
            r['int8']=True
            import comfy_kitchen as ck
            r['native']=bool(r.get('numpy')) and all(hasattr(ck,k) for k in ('rms_adaln','rms_rope_split_half','registry')) and hasattr(torch.nn,'RMSNorm')
            r['versions']['comfy_kitchen']=metadata.version('comfy-kitchen')
            from comfy_kitchen.backends.eager.w4a8_int8 import quantize_w4a8_int8_weight
            import inspect
            r['low']={'bits','codebook','group_size'}<=inspect.signature(quantize_w4a8_int8_weight).parameters.keys()
        except Exception as e:errors.append(str(e))
        if errors:r['error']=' | '.join(errors)
    if directory:
        try:
            from ctq_cuda import load_package
            package=load_package(directory)
            dist=next(metadata.distributions(name='convert_to_quant',path=[str(Path(directory).parent)]),None)
            r['ctq_version']=dist.version if dist else package.__version__
            r['ctq']=callable(package.main)
        except Exception as e:r['ctq_error']=str(e)
    r['cuda_initialized']=torch.cuda.is_initialized()
    return r

if __name__=='__main__':
    mode,directory=sys.argv[1:3]
    sys.argv=sys.argv[:1]
    print('MOSS_PROBE='+json.dumps(probe(mode,directory),ensure_ascii=True),flush=True)
