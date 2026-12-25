"""File provenance and reproducibility evidence, independent of torch and CUDA."""
import hashlib
import json
import os
from pathlib import Path

BUFFER=4*1024**2

def stamp(path):
    s=Path(path).stat()
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns

def unchanged(path,before):
    if stamp(path)!=before:
        raise ValueError(f'File changed while in use / 処理中にファイルが変更されました {path}')

def _digest(f,remaining,buf,cancel):
    h=hashlib.sha256()
    while remaining:
        if cancel:cancel()
        n=f.readinto(buf[:min(len(buf),remaining)])
        if not n:raise ValueError('Incomplete model / ファイルが途中で切れています')
        remaining-=n
        h.update(buf[:n])
    return h.hexdigest()

def sha256(path,cancel=None):
    before=stamp(path)
    with open(path,'rb',buffering=0) as f:
        digest=_digest(f,before[2],memoryview(bytearray(BUFFER)),cancel)
    unchanged(path,before)
    return digest

def tensor_hashes(path,cancel=None):
    """Ignore randomized metadata order. Traverse tensor payloads in sequential disk order."""
    from baseline import read_header
    before=stamp(path)
    result={}
    buf=memoryview(bytearray(BUFFER))
    with open(path,'rb') as f:
        fields=read_header(f)
        fields.pop('__metadata__',None)
        base=f.tell()
        end=0
        for name,value in sorted(fields.items(),key=lambda x:x[1]['data_offsets']):
            a,b=value['data_offsets']
            if a!=end or a>b or b>before[2]-base:raise ValueError('Invalid tensor offsets '+name)
            result[name]=[value['dtype'],value['shape'],_digest(f,b-a,buf,cancel)]
            end=b
        if base+end!=before[2]:raise ValueError('Unexpected trailing data / 余分なデータがあります')
    unchanged(path,before)
    return result

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()

def changed(a,b):
    return sorted(k for k in a.keys()|b.keys() if a.get(k)!=b.get(k))

def tensor_digest(tensor):
    import torch
    raw=tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()

def recipe(c,mode,protect):
    fields={'mode':mode,'algorithm':2}
    if mode not in ('fp8','int8'):
        fields.update({k:c[k] for k in ('seed','calsize','calsteps','rows','cfg')})
        fields['cal_sha256']=fingerprint(c['cal'])
        if c.get('embeddings_hash'):
            fields.update(backend='native-v1',embeddings_sha256=c['embeddings_hash'])
        fields['deterministic']=c.get('deterministic',False)
        if mode=='balanced':fields['protected']=list(protect)
    return fields

def run_signature(c,source,inputs,external):
    options={k:c[k] for k in ('tests','seed','size','steps','cfg')}
    if not c.get('include_ctq',True):options['include_ctq']=False
    if c.get('deterministic'):options['deterministic']=True
    return fingerprint(dict(source=source,inputs=inputs,external=external,options=options,sampler='euler/simple'))

def compare_runs(run,proof,records):
    """Find the most recent completed run on identical inputs and generation settings."""
    def read(path):return json.loads(path.read_text(encoding='utf8'))
    files=sorted(run.parent.glob('*/verification.json'),key=lambda p:p.parent.name,reverse=True)
    for path in files:
        if path.parent==run or path.parent.name>=run.name:continue
        try:
            prev=read(path)
            if prev.get('signature')!=proof['signature']:continue
            previous=read(path.parent/'results.json')
            if previous.get('busy'):continue
            if (path.parent/'state.json').is_file() and read(path.parent/'state.json').get('state')!='done':continue
            earlier=read(path.parent/'hashes.json')
            current=read(run/'hashes.json')
            modes={}
            for mode in sorted(current.keys()&earlier.keys()):
                delta=changed(earlier[mode],current[mode])
                modes[mode]={'count':len(delta),'changed':delta}
            env=changed(prev['software'],proof['software'])
            same_ctq=prev['control']==proof['control']
            changes=compare_stages(previous['records'],records)
            return dict(id=path.parent.name,software=env,same_ctq=same_ctq,tensors=modes,stages=changes)
        except (OSError,KeyError,ValueError,TypeError,AttributeError):continue
    return None

def compare_stages(reference,rows):
    prev={(r['mode'],r['scene']):r for r in reference}
    changes=[]
    for r in rows:
        k=(r['mode'],r['scene'])
        if k not in prev:continue
        diff=[f for f in ('conditioning','noise','latent','pixels') if prev[k][f]!=r[f]]
        if diff:changes.append(dict(mode=k[0],scene=k[1],repeat=r.get('repeat',1),fields=diff))
    return changes

def assessment(report):
    """A shifted BF16 reference changes metrics even if every candidate image is unchanged."""
    previous=report.get('previous') or {}
    within=report.get('differences',[])
    between=previous.get('stages',[])
    changed_reference=[x for x in within+between if x['mode']=='bf16']
    unstable={x['mode'] for x in within}
    for row in between:
        delta=previous.get('tensors',{}).get(row['mode'])
        if delta and delta['count']==0:unstable.add(row['mode'])
    unverified=sorted(k for k,v in report.get('verification',{}).get('origins',{}).items() if v=='unverified')
    if changed_reference:status='reference_changed'
    elif unstable:status='output_changed'
    elif unverified:status='unverified'
    elif previous or report.get('repeats',1)>1:status='checked'
    else:status='single'
    return dict(status=status,reference_changed=bool(changed_reference),
                unstable=sorted(unstable),unverified=unverified,within_run=bool(within))
