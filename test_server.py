"""Loopback fixture for ui_test.cjs. No real models, saved preferences, CUDA or workers."""
import sys
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_support import config_at,diagnosis,result,CARD
from jobs import write_json
from baseline import header
from analysis import analyze

def main(folder):
    sys.argv.append('--test')
    import environment,devices
    from test_support import model
    setup=diagnosis()
    cfg=setup['config']
    c=config_at(folder)
    Path(c['dest']).mkdir()
    model(folder/'external.safetensors',quant=True)
    c.update(action='save',compare=False,images=True,include_ctq=False)
    choices=[dict(comfy=cfg['comfy'],python=cfg['python'],moss=True,mixed=True)]
    environment.initial=lambda *a:(cfg.copy(),choices)
    environment.model_candidates=lambda *a:dict(source=[c['source'],str(folder/'moss_image_sft_bf16.safetensors')],te=[c['te']],vae=[c['vae']])
    devices.discover=lambda:[dict(CARD)]
    def diagnose(values):
        d=diagnosis()
        d['config']=values
        if not values['python']:
            d.update(python=False,errors=['Missing Python'])
        if not values['comfy']:
            d['features']['moss']=False
            d['native']=True
            d['compare']=False
        if values['gpu']=='cpu':
            d.update(cuda=False,compare=False,ctq_cuda=False)
            d['formats']={k:k in ('fp8','int8') for k in d['formats']}
        return d
    environment.diagnose=diagnose
    import app
    app.RUNS=folder/'runs'
    app.DATA=folder/'preferences.json'
    app.prefs['config']=c
    from proof import stamp
    source=folder/'moss_image_sft_bf16.safetensors'
    recent=Path(c['dest'])/'recent-output.safetensors'
    recent.write_bytes(b'saved')
    app.saved_outputs['hq',recent]=(source,stamp(source),stamp(recent))
    (recent.parent/'older-output.safetensors').write_bytes(b'older')
    app.gpu.get=lambda *a:dict(CARD)
    record=app.RUNS/'base'
    record.mkdir(parents=True)
    write_json(record/'config.json',dict(c,action='compare',images=False,compare=True))
    write_json(record/'results.json',result())
    write_json(record/'layers.json',dict(bf16=analyze(c['source'])))
    app.serve()

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as folder:main(Path(folder))
