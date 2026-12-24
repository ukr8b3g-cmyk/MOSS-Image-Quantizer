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
from settings import defaults,normalize,paths,ROOT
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
            c=dict(self.c,action='save',lang='en',theme='light')
            self.assertFalse(app.RUNS.exists())
            key=app.start(c)
            self.assertTrue(app.RUNS.is_dir())
            self.assertEqual(app.prefs['destinations'][0],str(self.dest))
            with self.assertRaises(ValueError):app.start(c)
            app.control(dict(op='remove',id=key))
            self.assertEqual(app.pending,[])

    def exercise_worker(self,failure=False):
        # Use the real file planner, tracker events, cancellation and cleanup, but replace CUDA work.
        c=dict(self.c,runtime=environment.require(self.c,plan(self.c),diagnosis()))
        write_json(self.root/'config.json',c)
        def fake_ctq(src,out,progress,created,device,seed,runtime,monitor):
            self.assertEqual(seed,8531)
            self.assertEqual(device,c['ctq_device'])
            model(out,quant=True)
            created(out)
        def fake_export(c,out,rows,protect,progress,created,device,source_hash):
            self.assertEqual(len(source_hash()),64)
            model(out['hq'],quant=True)
            created(out['hq'])
            return {'hq':168}
        def fake_benchmark(c,cond,models,run,progress,monitor,proof):
            self.assertTrue(all(Path(p).is_file() for p in models.values()))
            self.assertEqual('ctq' in models,c['include_ctq'])
            if failure:raise RuntimeError('simulated failure')
            r=result()
            r['records']=[v for v in r['records'] if v['mode'] in models]
            return r
        with ExitStack() as stack:
            t=MagicMock()
            t.inference_mode.return_value=nullcontext()
            e=MagicMock()
            e.execution_info.return_value={'attention':'mock'}
            e.calibrate.return_value=({},[])
            e.benchmark=fake_benchmark
            stack.enter_context(patch.dict('sys.modules',{'torch':t,'engine':e,'codec':MagicMock(export=fake_export)}))
            for name,val in [('baseline',fake_ctq),('idle',lambda *_:True),('Monitor',MagicMock()),
                             ('query',lambda *_:[CARD]),('selected_luid',lambda:None)]:
                stack.enter_context(patch.object(worker,name,val))
            worker.Monitor.return_value.busy=set()
            stack.enter_context(patch.object(worker.time,'sleep'))
            stack.enter_context(redirect_stdout(StringIO()))
            worker.run_job(c,self.root)

    def test_worker_metrics_only(self):
        self.exercise_worker()
        self.assertTrue((self.root/'report.html').exists())
        self.assertTrue((self.root/'layers.json').exists())
        self.assertEqual(len(read_json(self.root/'cleanup.json')),2)
        self.assertEqual(list(self.dest.iterdir()),[])
        self.assertFalse(list(self.root.glob('*.png')))

    def test_bf16_comparison_without_ctq(self):
        self.assertFalse(defaults()['include_ctq'])
        self.assertTrue(normalize({'action':'compare'})['include_ctq'])
        self.c=normalize(dict(self.c,include_ctq=False,baseline='missing.safetensors'))
        self.assertFalse(self.c['baseline'])
        p=plan(self.c)
        self.assertEqual(p['temporary'],5.41)
        self.assertEqual(Progress(self.c,p).models,['bf16','hq'])
        d=dict(diagnosis(),ctq_cpu=False,ctq_cuda=False)
        self.assertEqual(environment.require(self.c,p,d)['device'],'cuda')
        self.exercise_worker()
        self.assertIsNone(read_json(self.root/'verification.json')['control'])
        self.assertEqual(list(read_json(self.root/'hashes.json')),['hq'])
        self.assertEqual(len(read_json(self.root/'cleanup.json')),1)
        self.assertNotIn('"ctq_device":',(self.root/'report.html').read_text(encoding='utf8'))
        self.assertFalse(list(self.dest.iterdir()))

    def test_cuda_worker_waits_before_ctq(self):
        self.c['ctq_device']='cuda'
        with patch.object(worker,'print',create=True) as output:
            self.exercise_worker()
        events=[json.loads(call.args[0][1:])[0] for call in output.call_args_list]
        self.assertLess(events.index('wait'),events.index('ctq'))
        self.assertIn('"ctq_device": "cuda"',(self.root/'report.html').read_text(encoding='utf8'))
        self.assertEqual(list(self.dest.iterdir()),[])

    def test_worker_error(self):
        with self.assertRaisesRegex(RuntimeError,'simulated failure'):
            self.exercise_worker(True)
        self.assertEqual(list(self.dest.iterdir()),[])

if __name__=='__main__':unittest.main(verbosity=2)
