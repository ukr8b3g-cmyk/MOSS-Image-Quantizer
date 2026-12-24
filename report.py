"""Portable result viewer. Keep report.html next to the original PNGs."""
from pathlib import Path
import json,re,sys

def document(run):
    run=Path(run)
    data=json.loads((run/'results.json').read_text(encoding='utf8'))
    if data.get('verification'):
        from proof import assessment
        data['assessment']=assessment(data)
        data['verification'].get('software',{}).pop('uuid',None)
    c=json.loads((run/'config.json').read_text(encoding='utf8'))
    if c.get('include_ctq',True) and (run/'plan.json').is_file():
        plan=json.loads((run/'plan.json').read_text(encoding='utf8'))
        data['ctq_device']='existing' if plan.get('control') else c.get('ctq_device','cpu')
    for r in data['records']:
        if r['file'] is not None and not re.fullmatch(r'[a-z0-9]+-\d+\.png',r['file']):raise ValueError(r['file'])
        if r['mode']=='bf16':r['cos']=1.0
    data.update(source=Path(c['source']).name,theme=c.get('theme','dark'),lang=c.get('lang','ja'),**{k:c[k] for k in ('steps','seed','size','cfg','tests')})
    template=Path(__file__).with_name('report.html').read_text(encoding='utf8')
    return template.replace('__DATA__',json.dumps(data).replace('<',r'\u003c'))

def render(run):
    (Path(run)/'report.html').write_text(document(run),encoding='utf8')

if __name__=='__main__':
    for path in sys.argv[1:]:render(path)
