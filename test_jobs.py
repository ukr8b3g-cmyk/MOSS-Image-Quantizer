"""CPU tests. All scratch files live in private test directories."""
import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
from contextlib import ExitStack, nullcontext, redirect_stdout
from io import StringIO
import sys
import app,worker,baseline,environment
from test_support import config_at,diagnosis,model,result,CARD
from settings import defaults,normalize,paths,conversion,ROOT
from jobs import workspace,Scratch,plan,read_json,write_json
from analysis import analyze
from tracking import Progress

class Jobs(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.c=config_at(self.root)
        for context in [patch.object(app,'diagnosis',diagnosis()),patch.object(app,'RUNS',self.root/'runs'),
                        patch.object(app.devices,'discover',return_value=[CARD]),patch.dict(os.environ,{})]:
            context.start()
            self.addCleanup(context.stop)
        self.dest=Path(self.c['dest'])
        self.dest.mkdir()

    def test_saved_output_is_not_an_unrelated_collision(self):
        c=conversion(self.c,history=True)
        path=paths(c)['hq']
        script=self.root/'worker.py'
        script.write_text("""import json,sys
from pathlib import Path
folder=Path(sys.argv[1])
p=Path(json.loads((folder/'config.json').read_text(encoding='utf8'))['dest'])/'moss_image_base-INT8-HQ.safetensors'
p.write_bytes(b'saved')
print('@'+json.dumps(['save',1,1,p.name]))
print('@'+json.dumps([folder.name,1,1,str(p.parent)]))
""",encoding='utf8')
        with patch.multiple(app,ROOT=self.root,current=None,pending=[],saved_outputs={}):
            for stage in ('error','cancelled','done'):
                job=dict(folder=self.root/stage,active=True,c=c,runtime=dict(python=sys.executable,comfy='',gpu=''),
                         progress=Progress(c,plan(c)))
                app.execute(job)
                self.assertEqual(job['progress'].event[0],stage)
                info=app.check(c)
                if stage!='done':
                    self.assertIn('Already exists',info['problem'])
                    path.unlink()
            self.assertTrue(info['saved'] and info['files']['hq']['saved'])
            self.assertNotIn('problem',info)
            with self.assertRaises(FileExistsError):app.start(c)
            self.assertNotIn('problem',app.check(dict(c,output_names={'hq':'next'})))
            other=dict(c,source=str(self.root/'moss_image_sft_bf16.safetensors'),output_names={'hq':path.stem})
            self.assertIn('Already exists',app.check(other)['problem'])
            multi=dict(c,modes=['hq','quality'])
            second=paths(multi)['quality']
            second.write_bytes(b'other')
            self.assertIn(second.name,app.check(multi)['problem'])
            self.assertNotIn(path.name,app.check(multi)['problem'])
            path.write_bytes(b'replacement')
            self.assertIn('Already exists',app.check(c)['problem'])
            path.unlink()
            self.assertNotIn('problem',app.check(c))

    def test_history_isolates_invalid_records_and_presets(self):
        for name,state in [('bad',None),('ok',{'state':'done'}),('broken',{})]:
            folder=app.RUNS/name
            folder.mkdir(parents=True)
            write_json(folder/'config.json',self.c if name!='broken' else {'modes':'hq'})
            write_json(folder/'state.json',state)
        self.assertEqual([x['id'] for x in app.history()],['ok'])
        with patch.object(app,'TEST',True),patch.dict(app.prefs,presets={}):
            for bad in ({'rows':None},{'seed':-1},{'cfg':False},{'modes':[]},{'cal':['']}):
                with self.assertRaises(ValueError):app.preferences(dict(preset='invalid',config=bad))
            self.assertEqual(app.prefs['presets'],{})

    def test_output_names(self):
        suffixes=dict(hq='INT8-HQ',quality='INT8-Quality',int8='INT8-ConvRot',fp8='FP8',
                      balanced='W6A8-Balanced',compact='W4A8-Compact')
        for src,prefix in [('moss_image_sft_bf16','moss_image_sft'),('My-SFT-BF16_00001x_','My-SFT_00001x'),
                           ('日本語-BF16-v2','日本語-v2'),('moss_image_base_bf16','moss_image_base')]:
            c=conversion(dict(self.c,source=src+'.safetensors',action='save',compare=False,modes=list(suffixes)))
            self.assertEqual(paths(c),{k:self.dest/f'{prefix}-{s}.safetensors' for k,s in suffixes.items()})
        self.assertEqual(paths(dict(c,name='Legacy'))['hq'].name,'Legacy-INT8-HQ.safetensors')
        c.update(output_names={'hq':'手動-INT8-HQ-v2','fp8':'Copy.SAFETENSORS'})
        self.assertEqual(paths(c)['hq'].name,'手動-INT8-HQ-v2.safetensors')
        self.assertEqual(paths(c)['fp8'].name,'Copy.safetensors')
        self.assertEqual(paths(c)['quality'].name,'moss_image_base-INT8-Quality.safetensors')
        for name in ('../outside','C:\\outside','bad*','CON','.safetensors','bad.','COPY','長'*244,'🌱'*122):
            with self.subTest(name=name),self.assertRaises(ValueError):
                paths(dict(c,output_names={'hq':name,'fp8':'copy.safetensors'}))

    def test_conversion_excludes_all_writes(self):
        c=normalize(dict(self.c,action='save',modes=['fp8','int8']))
        with patch('tracking.time.monotonic',return_value=10) as clock:
            prog=Progress(c,plan(c))
            self.assertIsNone(prog.snapshot()['conversion_seconds'])
            clock.return_value=83.125
            prog.update(['save',0,2,dict(start=None,size=123,name='a')])
            clock.return_value=110
            prog.update(['save',1,2,dict(start=None,size=123,name='b')])
            clock.return_value=600
            prog.update(['done',1,1,''])
            self.assertEqual(prog.snapshot()['conversion_seconds'],73.125)
            self.assertEqual(prog.snapshot()['elapsed'],590)

    def test_drop_matching(self):
        import hashlib
        a=self.root/'モデル'/'custom.SAFETENSORS'
        a.parent.mkdir()
        a.write_bytes(b'header')
        info=dict(name=a.name,size=6,digest=hashlib.sha256(b'header').hexdigest(),
                  modified=a.stat().st_mtime_ns//1000000)
        with patch.dict(app.prefs,recent=[],destinations=[],model_root=''), \
             patch.dict(app.models,source=[]),patch.object(app,'explorer_selection',return_value=[]) as selected:
            self.assertEqual(app.locate(info),'')
            selected.return_value=[str(a)]
            self.assertEqual(app.locate(info),str(a))
            self.assertEqual(app.locate(dict(info,digest='bad')),'')
            self.assertEqual(app.locate(dict(info,modified=info['modified']-1000)),'')
            self.assertEqual(app.locate(dict(info,name='../custom.SAFETENSORS')),'')
            selected.reset_mock()
            app.prefs['model_root']=str(a.parent)
            self.assertEqual(app.locate(info),str(a))
            app.prefs['model_root']=''
            app.models['source']=[str(a.parent/'other.safetensors')]
            self.assertEqual(app.locate(info),str(a))
            selected.assert_not_called()
            b=self.dest/a.name
            b.write_bytes(a.read_bytes())
            selected.return_value=[]
            self.assertEqual(app.locate(dict(info,modified=None,dest=str(self.dest))),'')
            selected.return_value=[str(b)]
            self.assertEqual(app.locate(dict(info,modified=None,dest=str(self.dest))),str(b))

    def test_stop_private_worker_and_clean_only_its_files(self):
        import threading,time
        c=normalize(dict(self.c,action='save',modes=['fp8']))
        keep=self.dest/'.tmp-unrelated'
        keep.write_bytes(b'keep')
        script=self.root/'worker.py'
        script.write_text("""import os,sys,time
from pathlib import Path
stage=Path(os.environ['MOSS_SAVE_DIR'])
(stage/'.tmp-interrupted').write_bytes(b'partial')
scratch=Path(os.environ['TEMP'])
(scratch/'cache').write_bytes(b'test')
run=Path(sys.argv[1])
(run/'sensitivity.json').write_text('[]')
(run/'folders').write_text(str(stage)+'\\n'+str(scratch),encoding='utf8')
print('@["save",0,1,"file"]' if run.name=='save' else '@["quant",1,168,"layer"]',flush=True)
time.sleep(60)
""",encoding='utf8')
        rt=dict(python=sys.executable,comfy='',gpu='')
        for mode in ('save','force','timeout','quit'):
            folder=self.root/mode
            job=dict(id=mode,folder=folder,active=True,c=c,runtime=rt,finished=threading.Event(),
                     progress=Progress(c,plan(c)))
            with self.subTest(mode=mode),patch.multiple(app,ROOT=self.root,current=job,pending=[],shutting_down=False):
                thread=threading.Thread(target=app.execute,args=(job,))
                thread.start()
                try:
                    limit=time.monotonic()+8
                    while job['progress'].event[0]=='start' and time.monotonic()<limit:time.sleep(.02)
                    proc=job['proc']
                    app.control(dict(op='force',id='wrong'))
                    self.assertIsNone(proc.poll())
                    if mode=='quit':
                        app.pending.append(dict(id='waiting'))
                        with self.assertRaises(ValueError):app.prepare_shutdown({})
                        app.prepare_shutdown(dict(stop=True,id=mode,queue=['waiting']))
                        self.assertFalse(app.pending)
                    else:
                        app.control(dict(op='cancel',id=mode))
                        if mode=='force':app.control(dict(op='force',id=mode))
                    self.assertTrue(job['finished'].wait(6))
                    self.assertIsNotNone(proc.poll())
                    self.assertEqual(read_json(folder/'state.json')['state'],'cancelled')
                    for path in (folder/'folders').read_text(encoding='utf8').splitlines():
                        self.assertFalse(Path(path).exists())
                    self.assertFalse((folder/'sensitivity.json').exists())
                    self.assertEqual(keep.read_bytes(),b'keep')
                finally:
                    if job.get('proc'):job['proc'].kill()
                    thread.join(5)

    def test_isolated(self):
        existing=paths(self.c)['hq']
        existing.write_bytes(b'keep even on collision')
        info=plan(self.c)
        self.assertEqual(info['temporary'],10.82)
        with workspace(self.c,self.root,info,lambda *_:None) as (out,control,created):
            for file in [out['hq'],control]:
                file.write_bytes(b'mine')
                created(file)
        self.assertEqual(list(self.dest.iterdir()),[existing])
        self.assertEqual(existing.read_bytes(),b'keep even on collision')
        self.assertEqual(len(read_json(self.root/'cleanup.json')),2)

    def test_error_with_external_reference(self):
        ref=self.dest/'user.safetensors'
        ref.write_bytes(b'keep')
        c=dict(self.c,baseline=str(ref))
        with self.assertRaises(InterruptedError):
            with workspace(c,self.root,plan(c,False),lambda *_:None) as (out,control,created):
                self.assertEqual(ref,control)
                out['hq'].write_bytes(b'mine')
                created(out['hq'])
                raise InterruptedError()
        self.assertEqual(ref.read_bytes(),b'keep')
        self.assertEqual(list(self.dest.iterdir()),[ref])

    def test_do_not_remove_changed_or_unknown(self):
        space=Scratch(self.dest)
        changed=space.folder/'a.safetensors'
        changed.write_bytes(b'quantized')
        space.register(changed)
        changed.write_bytes(b'replaced')
        unknown=space.folder/'b.safetensors'
        unknown.write_bytes(b'not our output')
        with self.assertRaises(RuntimeError):space.cleanup()
        self.assertTrue(unknown.is_file() and changed.is_file())

    def test_no_cleanup_on_saved_outputs(self):
        c=normalize(dict(self.c,action='both'))
        with workspace(c,self.root,plan(c),lambda *_:None) as (out,control,created):
            for p in [control,out['hq']]:
                p.write_bytes(b'new')
                created(p)
        self.assertTrue(out['hq'].exists())
        self.assertFalse(control.exists())
        with self.assertRaises(FileExistsError):plan(c)
        self.assertFalse(any(p.name.startswith('.moss') for p in self.dest.iterdir()))

    def test_reuse_untouched(self):
        c=dict(self.c,reuse=True)
        existing=paths(c)['hq']
        existing.write_bytes(b'preserve')
        with workspace(c,self.root,plan(c,False),lambda *_:None) as (out,control,created):
            self.assertEqual(out['hq'],existing)
            control.write_bytes(b'control')
            created(control)
        self.assertEqual(existing.read_bytes(),b'preserve')

    def test_progress(self):
        t=Progress(self.c,plan(self.c))
        last=0
        for stage,mode,_ in t.tasks:
            for i in range(4):
                t.update([stage,i,3,mode])
                self.assertGreaterEqual(t.percent,last)
                last=t.percent
        t.update(['done',1,1,'ok'])
        self.assertEqual(t.percent,100)
        t=Progress(self.c,plan(self.c))
        t.update(['sample',53,96,'hq'])
        data=t.snapshot()
        self.assertEqual((data['model'],data['scene'],data['step']),(3,2,21))
        t.update(['wait',0,5,'11500'])
        self.assertIsNone(t.snapshot()['remaining'])

    def test_save_bytes_rate_stall_and_multiple_files(self):
        c=normalize(dict(self.c,action='save',modes=['hq','int8']))
        p=Progress(c,plan(c))
        p.writer_pid=123
        with patch('tracking.time.monotonic') as clock,patch('tracking.write_count') as count:
            clock.return_value=p.start
            p.update(['save',0,2,dict(name='a.safetensors',size=5_000_000_000,start=12_000_000_000)])
            count.return_value=12_000_000_000
            initial=p.snapshot()
            self.assertIsNone(initial['save']['eta'])
            clock.return_value+=5
            count.return_value+=2_500_000_000
            first=p.snapshot()
            self.assertEqual(first['event'],['save',0,2,'a.safetensors'])
            self.assertEqual(first['save'],dict(written=2_500_000_000,total=5_000_000_000,speed=500_000_000,eta=5))
            self.assertGreater(first['percent'],initial['percent'])
            clock.return_value+=10
            self.assertEqual(p.snapshot()['save']['speed'],0)
            self.assertIsNone(p.snapshot()['save']['eta'])
            count.return_value+=2_500_000_120
            self.assertEqual(p.snapshot()['save']['written'],5_000_000_000)
            p.update(['save',1,2,'a.safetensors'])
            p.update(['save',1,2,dict(name='b.safetensors',size=123,start=count.return_value)])
            second=p.snapshot()
            self.assertEqual(second['save'],dict(written=0,total=123,speed=None,eta=None))
            self.assertGreaterEqual(second['percent'],first['percent'])
            count.return_value=None
            self.assertNotIn('save',p.snapshot())
            p.update(['cancelled',0,1,'cancelled'])
            self.assertNotIn('save',p.snapshot())

    def test_live_tab_renews_idle_timeout_without_polling(self):
        handler=MagicMock()
        handler.wfile.write.side_effect=[None,None,BrokenPipeError()]
        with patch.object(app,'last',0),patch.object(app,'time') as clock:
            clock.monotonic.side_effect=[20,40]
            app.Handler.keep_open(handler)
            self.assertEqual(app.last,40)
            self.assertEqual(clock.sleep.call_count,2)

    def test_balanced_progress_omits_unneeded_scan(self):
        c=normalize(dict(self.c,action='save',modes=['balanced']))
        for strategy in ('base','sft','sensitivity'):
            progress=Progress(c,plan(c))
            progress.update(['profile',1,1,strategy])
            self.assertEqual(any(task[0]=='rank' for task in progress.tasks),strategy=='sensitivity')
            self.assertEqual(progress.total,sum(task[2] for task in progress.tasks))

    def test_header_layers(self):
        result=analyze(self.c['source'])
        self.assertEqual(result['counts'],{'BF16':168})
        self.assertEqual(len(result['layers']),168)
        self.assertRaises(ValueError,analyze,self.c['te'])

    def test_inspect_success_checks_header_once(self):
        with patch('jobs.inspect', wraps=baseline.inspect) as inspect:
            info=app.check(self.c)
            self.assertNotIn('problem',info)
            inspect.assert_called_once_with(Path(self.c['source']))
        saved=normalize(dict(self.c,action='save'))
        paths(saved)['hq'].write_bytes(b'keep')
        info=app.check(saved)
        self.assertIn('Already exists',info['problem'])
        self.assertTrue(info['files']['hq']['exists'])

    def test_device_defaults_and_validation(self):
        self.assertEqual(normalize({'compare':True})['ctq_device'],'cpu')
        self.assertRaises(ValueError,normalize,{'ctq_device':'other'})

    def test_ctq_preserves_bias_calibration(self):
        for prefix in ('','model.diffusion_model.'):
            for bias in (True,False):
                tensors={prefix+'text_embedder.proj.bias':{}}
                if bias:tensors[prefix+'layers.9.proj.o.bias']={}
                with patch.object(baseline,'inspect',return_value=prefix), \
                     patch.object(baseline,'header',return_value=tensors), \
                     patch.object(baseline.subprocess,'Popen',side_effect=InterruptedError()) as launch, \
                     redirect_stdout(StringIO()):
                    self.assertRaises(InterruptedError,baseline.baseline,self.c['source'],self.dest/'control.safetensors',seed=12345,runtime={'ctq_package':'test','ctq_python':sys.executable})
                args=launch.call_args.args[0]
                self.assertEqual('--calib-samples' in args,not bias)
                self.assertIn('--simple',args)
                self.assertEqual(args[args.index('--manual-seed')+1],'12345')
                self.assertEqual(launch.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'],'')

    def test_prefs_and_queue(self):
        with patch.object(app,'DATA',self.root/'prefs.json'),patch.object(app,'prefs',dict(config=defaults(),recent=[],destinations=[],presets={})),patch.object(app,'pending',[]),patch.object(app,'paused',True):
            app.preferences(dict(theme='light',lang='en'))
            self.assertEqual(read_json(app.DATA)['config']['theme'],'light')
            c=normalize(dict(self.c,action='save',lang='en',theme='light',output_names={'hq':'編集済み'}))
            self.assertFalse(app.RUNS.exists())
            key=app.start(c)
            self.assertTrue(app.check(c)['reserved'])
            expected=self.dest/'編集済み.safetensors'
            self.assertEqual(app.pending[0]['outputs'],{expected.resolve()})
            self.assertEqual(paths(read_json(app.DATA)['config'])['hq'],expected)
            self.assertEqual(app.pending[0]['details']['files']['hq']['name'],expected.name)
            self.assertTrue(app.RUNS.is_dir())
            self.assertEqual(app.prefs['destinations'][0],str(self.dest))
            with self.assertRaises(ValueError):app.start(c)
            app.control(dict(op='remove',id=key))
            self.assertNotIn('reserved',app.check(c))
            self.assertEqual(app.pending,[])

    def test_legacy_comparison_is_not_executed(self):
        for action in ('both','compare'):
            with self.assertRaisesRegex(ValueError,'Only conversion'):
                worker.run_job({'action':action},self.root)
        self.assertEqual(list(self.dest.iterdir()),[])

    def exercise_worker(self,mode='hq',failure=False,profile='auto',strategy=None):
        c=normalize(dict(self.c,action='save',modes=[mode],vae='',baseline='',balanced_profile=profile))
        c['runtime']=environment.require(c,plan(c),diagnosis())
        def export(c,out,rows,protect,progress,device,source_hash,cancel):
            self.assertEqual(len(source_hash()),64)
            self.assertEqual(c['source'],self.c['source'])
            if strategy:
                expected={'base':[*range(11),12],'sft':[*range(10),11,12],'sensitivity':list(range(41,29,-1))}
                self.assertEqual(protect,expected[strategy])
            else:self.assertEqual(protect,[])
            if failure:raise RuntimeError('simulated failure')
            model(out[mode],quant=True)
            return {mode:168}
        with ExitStack() as stack:
            t=MagicMock()
            t.inference_mode.return_value=nullcontext()
            e=MagicMock()
            e.execution_info.return_value={'attention':'mock'}
            e.calibrate.return_value=({},list(range(42)) if strategy=='sensitivity' else [])
            stack.enter_context(patch.dict('sys.modules',{'torch':t,'engine':e,'codec':MagicMock(export=export)}))
            stack.enter_context(patch.object(worker,'wait_for_gpu'))
            stack.enter_context(patch.dict(os.environ,{}))
            stack.enter_context(redirect_stdout(StringIO()))
            worker.run_job(c,self.root)
            self.assertEqual(e.calibrate.call_count,int(mode in ('hq','balanced')))
            self.assertEqual(e.encode_text.call_count,e.calibrate.call_count)
            if e.calibrate.called:self.assertIs(e.calibrate.call_args.kwargs['rank'],strategy=='sensitivity')
            if strategy:
                proof=read_json(self.root/'verification.json')
                self.assertEqual(proof['balanced_profile'],profile)
                self.assertEqual(proof['balanced_strategy'],strategy)
            e.benchmark.assert_not_called()
            self.assertTrue(paths(c)[mode].exists())
            self.assertTrue((self.root/'layers.json').is_file())
            self.assertEqual(read_json(self.root/'verification.json')['origins'],{mode:'created'})
            for f in ('report.html','results.json','cleanup.json'):
                self.assertFalse((self.root/f).exists())
            self.assertFalse(list(self.root.glob('*.png')))

    def test_balanced_auto_measures_custom(self):
        self.exercise_worker('balanced',strategy='sensitivity')

    def test_balanced_auto_renamed_official(self):
        import layouts
        for kind in ('sft','base'):
            with self.subTest(kind=kind),patch.object(worker,'sha256',return_value=getattr(layouts,kind.upper()+'_SHA256')):
                self.exercise_worker('balanced',strategy=kind)
                paths(dict(self.c,modes=['balanced']))['balanced'].unlink()

    def test_balanced_manual_preserves_custom_identity(self):
        for profile in ('base','sft'):
            with self.subTest(profile=profile):
                self.exercise_worker('balanced',profile=profile,strategy=profile)
                self.assertEqual(read_json(self.root/'verification.json')['source_type'],'custom')
                paths(dict(self.c,modes=['balanced']))['balanced'].unlink()

    def test_worker_hq_calibrates_only(self):
        self.c['output_names']={'hq':'My-INT8-HQ-v2'}
        self.exercise_worker()
        self.assertTrue((self.dest/'My-INT8-HQ-v2.safetensors').is_file())

    def test_worker_int8_skips_calibration(self):
        self.exercise_worker('int8')

    def test_worker_fp8_skips_calibration(self):
        self.exercise_worker('fp8')

    def test_worker_error(self):
        with self.assertRaisesRegex(RuntimeError,'simulated failure'):
            self.exercise_worker(failure=True)
        self.assertEqual(list(self.dest.iterdir()),[])

if __name__=='__main__':unittest.main(verbosity=2)
