"""Run one isolated conversion or comparison. Never load application preferences here."""
import sys,json,time,traceback,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from settings import normalize
from baseline import baseline,verify_control,verify_source
from guard import Monitor,idle,selected_luid
from devices import needs_cal,required,query
from jobs import plan,workspace,read_json,write_json
from analysis import analyze
from proof import stamp,unchanged,sha256,tensor_hashes,fingerprint,run_signature

def wait_for_gpu(runtime,progress,monitor_load=True):
    if runtime['device']=='cpu':return
    mem=runtime['memory']
    gpu=runtime['gpu']
    cards=query(gpu)
    if len(cards)!=1 or cards[0]['total']<mem:
        raise RuntimeError(f'Insufficient GPU memory / 必要な空き VRAM は {mem} MiB です')
    monitor=Monitor(selected_luid()) if monitor_load else None
    try:
        n=0
        while n<5:
            progress('wait',n,5,str(mem))
            ok=idle(mem,gpu)
            if monitor:
                monitor.collect()
                ok=ok and not monitor.busy
                monitor.busy.clear()
            n=n+1 if ok else 0
            time.sleep(1 if n else 3)
    finally:
        if monitor:monitor.close()

def run_job(config,run,existing=False):
    c=normalize(config)
    if existing:c.update(action='compare',compare=True,reuse=True)
    def notify(stage,i=0,total=1,detail=''):
        print('@'+json.dumps([stage,i,total,detail],ensure_ascii=True),flush=True)
    def cancelled():
        if (run/'cancel').exists():raise InterruptedError('Cancelled / 中止しました')
    def progress(stage,i=0,total=1,detail=''):
        cancelled()
        notify(stage,i,total,detail)
    progress('check')
    details=plan(c)
    rt=config.get('runtime')
    if not rt:
        from environment import initial,diagnose,require
        rt=require(c,details,diagnose(initial()[0]))
    if rt['device']=='cuda':
        rt['memory']=required(c)
        os.environ['MOSS_GPU_UUID']=rt['gpu']
    os.environ.update(MOSS_COMFY=rt['comfy'],MOSS_PYTHON=rt['python'],CUDA_VISIBLE_DEVICES=rt['gpu'])
    write_json(run/'plan.json',details)
    needs=needs_cal(c)
    inputs={'source':Path(c['source'])}
    if needs or c['compare']:inputs['te']=Path(c['te'])
    if c['compare']:inputs['vae']=Path(c['vae'])
    with workspace(c,run,details,notify) as (outputs,control,created), ThreadPoolExecutor(max_workers=1) as pool:
        external=bool(details['control'])
        existing_files={**(outputs if c['reuse'] else {}),**({'ctq':control} if external else {})}
        stamps={p:stamp(p) for p in (*inputs.values(),*existing_files.values())}
        # One sequential reader, overlapped with ctq or calibration. No file hashes in timed inference.
        source=pool.submit(sha256,inputs['source'],cancelled)
        def source_id():
            if not source.done():progress('identify',0,1,'BF16')
            value=source.result()
            unchanged(inputs['source'],stamps[inputs['source']])
            return value
        proof=dict(schema=1,software={**rt['versions'],'gpu':(rt['card'] or {}).get('name'),
                   'driver':(rt['card'] or {}).get('driver'),'uuid':rt['gpu']},origins={},control=None)
        checks={}
        for label,p in existing_files.items():
            status=verify_source(c['source'],p,source_hash=source_id(),allow_unverified=c['allow_unverified'])
            proof['origins'][label]=status
        if c['compare']:
            for label,path in list(inputs.items())[1:]:
                checks[label]=pool.submit(sha256,path,cancelled)
            if control and not external:
                device=c['ctq_device']
                if device=='cuda':wait_for_gpu(rt,progress)
                progress('ctq',0,1,device.upper())
                start=time.perf_counter()
                watch=Monitor(selected_luid()) if device=='cuda' else None
                if watch:watch.start()
                try:
                    baseline(c['source'],control,progress,created,device=device,seed=c['ctq_seed'],runtime=rt,monitor=watch)
                finally:
                    if watch:watch.close()
                proof['ctq_busy']=sorted(watch.busy) if watch else []
                proof['ctq_seconds']=None if proof['ctq_busy'] else round(time.perf_counter()-start,3)
                verify_source(c['source'],control,created=True)
                proof['origins']['ctq']='created'
                proof['control']=dict(device=device,seed=c['ctq_seed'],threads=min(8,os.cpu_count() or 4),
                                      format='int8-row-convrot256',simple=True,optimizer='original')
            elif external:proof['control']=dict(device='external',status=proof['origins']['ctq'])
        hashes={}
        def submit_hash(label,path):
            stamps.setdefault(path,stamp(path))
            hashes[label]=pool.submit(tensor_hashes,path,cancelled)
        if control:submit_hash('ctq',control)
        if c['reuse']:
            for key,path in outputs.items():submit_hash(key,path)
        wait_for_gpu(rt,progress,c['compare'] or rt.get('counters',False))
        progress('init')
        # Scope repeatable PyTorch algorithms to this process, after the separate ctq conversion.
        if c['deterministic']:os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        import torch as t
        t.set_num_threads(min(4,os.cpu_count() or 4))
        if rt['device']=='cuda' and not t.cuda.is_available():raise RuntimeError('CUDA unavailable / CUDA が利用できません')
        if needs or c['compare']:
            t.manual_seed(c['seed'])
            if c['deterministic']:
                t.use_deterministic_algorithms(True)
                t.backends.cudnn.benchmark=False
            import engine
            proof['deterministic']=c['deterministic']
            proof['software'].update(engine.execution_info())
        from codec import export
        with t.inference_mode():
            texts=['']+(c['cal'] if needs else [])+(c['tests'] if c['compare'] else [])
            cond=engine.encode_text(c,list(dict.fromkeys(texts)),progress) if len(texts)>1 else {}
            scores=[]
            if not c['reuse']:
                rows={}
                if needs:
                    rows,scores=engine.calibrate(c,cond,progress)
                    engine.release()
                    write_json(run/'sensitivity.json',scores)
                # Unknown merges use a neutral fixed selection unless the sensitivity scan is enabled.
                from layouts import protected_layers
                protect=protected_layers(scores,source_id() if 'balanced' in c['modes'] and not scores else '')
                def register(path):
                    created(path)
                    if c['compare']:submit_hash(next(k for k,p in outputs.items() if p==path),path)
                counts=export(c,outputs,rows,protect,progress,device=rt['device'],created=register,source_hash=source_id)
                write_json(run/'conversion.json',dict(counts=counts,protected=protect if 'balanced' in c['modes'] else []))
                proof['origins'].update({k:'created' for k in outputs})
                del rows
                if needs:engine.release()
                elif rt['device']=='cuda':t.cuda.empty_cache()
            targets={'bf16':inputs['source'],**({'ctq':control} if control else {}),**outputs}
            progress('analyze')
            write_json(run/'layers.json',{k:analyze(path,scores) for k,path in targets.items()})
            proof['source']=source_id()
            from layouts import reference_type
            proof['source_type']=reference_type(proof['source'])
            if c['compare']:
                wait_for_gpu(rt,progress)
                progress('hash',0,len(hashes)+len(checks),'')
                proof['inputs']={}
                saved={}
                for label,future in {**checks,**hashes}.items():
                    if label in checks:proof['inputs'][label]=future.result()
                    else:saved[label]=future.result()
                    progress('hash',len(saved)+len(proof['inputs']),len(hashes)+len(checks),label)
                write_json(run/'hashes.json',saved)
                proof['weights']={k:dict(count=len(v),digest=fingerprint(v)) for k,v in saved.items()}
                proof['signature']=run_signature(c,proof['source'],proof['inputs'],external)
            for p,before in stamps.items():unchanged(p,before)
            write_json(run/'verification.json',proof)
            if c['compare']:
                monitor=Monitor(selected_luid())
                monitor.start()
                try:
                    report=engine.benchmark(c,cond,targets,run,progress,monitor,proof)
                finally:monitor.close()
                for p,before in stamps.items():unchanged(p,before)
                from report import render
                from proof import compare_runs,assessment
                report['busy']=sorted(monitor.busy)
                report['previous']=compare_runs(run,proof,report['records'])
                report['assessment']=assessment(report)
                write_json(run/'results.json',report)
                render(run)
                if report['busy']:raise RuntimeError('GPU conflict / 他の GPU 負荷を検出。速度は無効です '+str(report['busy']))
    notify('done',1,1,str(run if c['action']=='compare' else c['dest']))

if __name__=='__main__':
    run=Path(sys.argv[1]).resolve()
    existing='--compare-only' in sys.argv
    sys.argv=sys.argv[:1]
    try:run_job(read_json(run/'config.json'),run,existing)
    except Exception as e:
        print('@'+json.dumps(['cancelled' if isinstance(e,InterruptedError) else 'error',0,1,str(e)]),flush=True)
        traceback.print_exc()
        sys.exit(1)
