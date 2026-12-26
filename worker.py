"""Convert one checkpoint in a private worker. No comparison or image decoding."""
import sys,json,time,traceback,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from settings import conversion,paths
from portable_paths import map_paths,unpack
from guard import Monitor,idle,selected_luid
from devices import needs_cal,required,query
from jobs import plan,read_json,write_json
from analysis import analyze
from proof import stamp,unchanged,sha256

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

def run_job(config,run):
    c=conversion(config)
    def notify(stage,i=0,total=1,detail=''):
        print('@'+json.dumps([stage,i,total,detail],ensure_ascii=True),flush=True)
    cancel_file=Path(os.environ.get('MOSS_CANCEL_FILE',run/'cancel'))
    def cancelled():
        if cancel_file.exists():raise InterruptedError('Cancelled / 中止しました')
    def progress(stage,i=0,total=1,detail=''):
        cancelled()
        notify(stage,i,total,detail)
    progress('check')
    rt=config.get('runtime')
    if rt:
        cfg=rt
    else:
        from environment import initial,diagnose,require
        cfg=initial()[0]
    native=not cfg['comfy']
    details=plan(c,native=native)
    if not rt:rt=require(c,details,diagnose(cfg))
    if rt['device']=='cuda':
        rt['memory']=required(c)
        os.environ['MOSS_GPU_UUID']=rt['gpu']
    os.environ.update(MOSS_COMFY=rt['comfy'],MOSS_PYTHON=rt['python'],CUDA_VISIBLE_DEVICES=rt['gpu'])
    write_json(run/'plan.json',details)
    needs=needs_cal(c)
    src=Path(c['source'])
    before=stamp(src)
    dest=Path(c['dest'])
    dest.mkdir(parents=True,exist_ok=True)
    outputs=paths(c)
    proof=dict(schema=1,software={**rt['versions'],'gpu':(rt['card'] or {}).get('name'),
               'driver':(rt['card'] or {}).get('driver'),'uuid':rt['gpu']},origins={})
    # Overlap the sequential source read with calibration and quantization.
    with ThreadPoolExecutor(max_workers=1) as pool:
        source=pool.submit(sha256,src,cancelled)
        def source_id():
            if not source.done():progress('identify',0,1,'BF16')
            value=source.result()
            unchanged(src,before)
            return value
        wait_for_gpu(rt,progress,rt.get('counters',False))
        progress('init')
        import torch as t
        t.set_num_threads(min(4,os.cpu_count() or 4))
        if rt['device']=='cuda' and not t.cuda.is_available():raise RuntimeError('CUDA unavailable / CUDA が利用できません')
        from codec import export
        from layouts import balanced_strategy,protected_layers,reference_type
        with t.inference_mode():
            rows,scores={},[]
            strategy=None
            if needs:
                t.manual_seed(c['seed'])
                if native:
                    import native_engine as engine
                    from settings import EMBEDDINGS_HASH
                    c['embeddings_hash']=EMBEDDINGS_HASH
                else:
                    encoder=stamp(c['te'])
                    import engine
                proof['software'].update(engine.execution_info())
                cond=engine.encode_text(c,list(dict.fromkeys(['']+c['cal'])),progress)
                if not native:unchanged(c['te'],encoder)
                if 'balanced' in c['modes']:
                    profile=c['balanced_profile']
                    strategy=balanced_strategy(profile,source_id() if profile=='auto' else '')
                    proof['balanced_profile']=profile
                    proof['balanced_strategy']=strategy
                    progress('profile',1,1,strategy)
                rows,scores=engine.calibrate(c,cond,progress,rank=strategy=='sensitivity')
                del cond
                engine.release()
                write_json(run/'sensitivity.json',scores)
            protect=protected_layers(strategy,scores) if strategy else []
            counts=export(c,outputs,rows,protect,progress,device=rt['device'],source_hash=source_id,cancel=cancelled)
            write_json(run/'conversion.json',dict(counts=counts,protected=protect))
            proof['origins']={k:'created' for k in outputs}
            del rows
            progress('analyze')
            write_json(run/'layers.json',{k:analyze(p,scores) for k,p in {'bf16':src,**outputs}.items()})
            proof['source']=source_id()
            proof['source_type']=reference_type(proof['source'])
            write_json(run/'verification.json',proof)
    notify('done',1,1,str(dest))

if __name__=='__main__':
    run=Path(sys.argv[1]).resolve()
    extra=sys.argv[2:]
    sys.argv=sys.argv[:1]
    try:
        if extra:raise ValueError('Expected only the conversion folder')
        run_job(map_paths(read_json(run/'config.json'),unpack),run)
    except Exception as e:
        print('@'+json.dumps(['cancelled' if isinstance(e,InterruptedError) else 'error',0,1,str(e)]),flush=True)
        traceback.print_exc()
        sys.exit(1)
