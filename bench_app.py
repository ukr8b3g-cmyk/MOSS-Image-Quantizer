"""Repeat real inspect and analysis operations on linked Base and SFT models, without a GPU."""
import json
import os
from pathlib import Path
import statistics
import sys
import time

from jobs import plan as check
from analysis import analyze
from settings import defaults, MODELS, normalize

def run(rounds):
    files=Path(os.environ.get('MOSS_BENCH_MODELS',MODELS))
    paths={k:str(files/Path(defaults()[k]).name) for k in ('te','vae')}
    cases=[normalize({**defaults(), **paths, 'source':str(files/f'moss_image_{name}_bf16.safetensors'),
                      'action':'compare','images':False}) for name in ('base','sft')]
    samples={'inspect':[], 'analysis':[]}
    if not all(Path(c[k]).is_file() for c in cases for k in ('source','te','vae')):
        raise SystemExit('Set MOSS_BENCH_MODELS to a folder with the two reference BF16 models, Qwen3.5 and the VAE.')
    for i in range(rounds):
        c=cases[i%2]
        for name, operation, arg in (('inspect',check,c),('analysis',analyze,c['source'])):
            start=time.perf_counter()
            result=operation(arg)
            samples[name].append((time.perf_counter()-start)*1000)
            if 'problem' in result:raise ValueError(result['problem'])
            if name=='analysis' and result['counts']!={'BF16':168}:raise ValueError(result['counts'])
    return {name:dict(median_ms=round(statistics.median(values),4),
                      total_ms=round(sum(values),2)) for name,values in samples.items()}

if __name__=='__main__':
    results=run(int(sys.argv[1]) if len(sys.argv)>1 else 120)
    print('Base/SFT: BF16 168' if '--stable' in sys.argv else json.dumps(results))
