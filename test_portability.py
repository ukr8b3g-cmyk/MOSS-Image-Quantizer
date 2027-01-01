"""No model downloads or GPU required. Synthetic headers exercise validation only."""
from pathlib import Path
import errno
import os
import tempfile
import unittest
from unittest.mock import patch
import json
import sys

import app,baseline,devices,environment,guard,layouts,proof
from settings import normalize,paths,validate
from jobs import plan,read_json,write_json
from test_support import model,config_at,diagnosis,CARD,result
from tracking import Progress

class Cases(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.c=config_at(self.root)
        self.src=Path(self.c['source'])
        self.dest=Path(self.c['dest'])
        self.dest.mkdir()
        self.ref=self.root/'reference.safetensors'
        self.hq=paths(self.c)['hq']

    def test_merge_differs_only_in_last_layer_and_can_be_renamed(self):
        variant=model(self.root/'renamed_sft.safetensors',variant=1)
        self.assertRaisesRegex(ValueError,'Source mismatch',baseline.verify_source,self.src,variant)
        diff=proof.changed(proof.tensor_hashes(self.src),proof.tensor_hashes(variant))
        self.assertEqual(diff,['layers.41.proj.ffn_down.weight'])
        digest=proof.sha256(variant)
        alias=variant.rename(self.root/'other.safetensors')
        self.assertEqual(proof.sha256(alias),digest)
        self.assertEqual(layouts.reference_type(digest),'custom')
        self.assertEqual(layouts.balanced_strategy('auto',digest),'sensitivity')

    def test_balanced_profile_is_independent_of_filename_and_source_identity(self):
        for digest,expected in [(layouts.BASE_SHA256,'base'),(layouts.SFT_SHA256,'sft'),('0'*64,'sensitivity')]:
            self.assertEqual(layouts.balanced_strategy('auto',digest),expected)
            for manual in ('base','sft'):
                self.assertEqual(layouts.balanced_strategy(manual,digest),manual)
        self.assertEqual(layouts.protected_layers('base',[]),[*range(11),12])
        self.assertEqual(layouts.protected_layers('sft',[]),[*range(10),11,12])
        self.assertEqual(layouts.protected_layers('sensitivity',list(range(42))),list(range(41,29,-1)))
        self.assertRaises(ValueError,layouts.protected_layers,'sensitivity',[])
        self.assertRaises(ValueError,normalize,dict(balanced_profile='other'))
        self.assertEqual(normalize({'auto':False})['balanced_profile'],'auto')
        self.assertEqual(normalize({})['source'],'')

    def test_candidate_origin_is_mandatory_despite_override(self):
        meta=dict(moss_role='candidate',moss_source_sha256=proof.sha256(self.src),preset='hq')
        model(self.hq,quant=True,meta=meta)
        self.assertEqual(baseline.verify_source(self.src,self.hq),'verified')
        self.assertEqual(plan(dict(self.c,reuse=True))['unverified'],[])
        other=model(self.root/'another.safetensors',variant=9)
        self.assertRaisesRegex(ValueError,'Source mismatch',baseline.verify_source,other,self.hq,allow_unverified=True)
        self.assertRaisesRegex(ValueError,'Wrong reference',baseline.verify_control,self.hq)
        self.assertRaisesRegex(ValueError,'Preset mismatch',layouts.verify_candidate,self.hq,'int8')

    def test_saved_int8_requires_rotation_and_float_row_scales(self):
        model(self.hq,quant=True,meta={'preset':'hq'})
        raw=self.hq.read_bytes()
        for before,after in [(b'"convrot": true',b'"convrot":false'),(b'"per_row": true',b'"per_row":false'),
                             (b'"dtype": "F32"',b'"dtype": "I32"')]:
            self.assertIn(before,raw)
            self.hq.write_bytes(raw.replace(before,after,1))
            self.assertRaisesRegex(ValueError,'Layer format mismatch',layouts.verify_candidate,self.hq,'hq')

    def test_legacy_candidate_and_external_must_be_explicit(self):
        model(self.ref,quant=True)
        model(self.hq,quant=True,meta={'preset':'hq'})
        for c in (dict(self.c,reuse=True),dict(self.c,baseline=str(self.ref))):
            self.assertRaisesRegex(ValueError,'not verified',plan,c)
            self.assertTrue(plan(c,False)['unverified'])
            self.assertTrue(plan(dict(c,allow_unverified=True))['unverified'])
        named=self.dest/'moss_image_base-ctq-int8.safetensors'
        self.ref.rename(named)
        self.assertFalse(plan(self.c)['control'])
        self.assertEqual(plan(self.c)['temporary'],10.82)

    def test_reference_cannot_alias_an_input(self):
        self.assertRaisesRegex(ValueError,'equals source',plan,dict(self.c,baseline=str(self.src)))
        model(self.hq,quant=True)
        self.assertRaisesRegex(ValueError,'Duplicate model',plan,dict(self.c,baseline=str(self.hq),reuse=True,allow_unverified=True))

    def test_reference_cannot_alias_a_hardlinked_candidate(self):
        model(self.hq,quant=True)
        try:
            os.link(self.hq,self.ref)
        except OSError as exc:
            if exc.errno not in (errno.EPERM,errno.EACCES,errno.ENOTSUP,errno.ENOSYS) and getattr(exc,'winerror',0) not in (1,50):
                raise
            self.skipTest('Hard links unavailable in the temporary directory')
        self.assertRaisesRegex(ValueError,'Duplicate model',plan,dict(self.c,baseline=str(self.ref),reuse=True,allow_unverified=True))

    def test_header_override_must_agree_with_layer(self):
        spec=dict(format='int8_tensorwise',convrot=True,convrot_groupsize=256)
        key='layers.0.proj.o'
        model(self.ref,quant=True,override={key:spec})
        baseline.verify_control(self.ref)
        for wrong in (dict(convrot_groupsize=64),dict(format='float8_e4m3fn'),dict(per_row=False),dict(convrot=False)):
            model(self.ref,quant=True,override={key:{**spec,**wrong}})
            self.assertRaises(ValueError,baseline.verify_control,self.ref)

    def test_bad_te_or_vae_stops_before_conversion(self):
        self.assertRaisesRegex(ValueError,'Qwen',plan,dict(self.c,te=str(self.src)))
        self.assertRaisesRegex(ValueError,'VAE',plan,dict(self.c,vae=str(self.src)))
        cfg=normalize(dict(self.c,action='save',modes=['int8','fp8'],te='',vae=''))
        self.assertEqual(plan(cfg)['temporary'],0)

    def test_seed_validation_and_repeats(self):
        for bad in (-1,True,2**32,4.5):
            self.assertRaises(ValueError,validate,dict(self.c,ctq_seed=bad))
        for bad in (False,4,0,2.0):
            self.assertRaises(ValueError,validate,dict(self.c,repeats=bad))
        for good in [0,2**32-1]:validate(dict(self.c,ctq_seed=good))
        self.assertRaises(ValueError,validate,dict(self.c,seed=2**53))
        c=dict(self.c,repeats=3)
        t=Progress(c,plan(c))
        rounds=[]
        for stage,mode,_ in t.tasks:
            t.update([stage,1,1,mode])
            if stage=='sample' and mode=='ctq':rounds.append(t.snapshot()['repeat'])
        self.assertEqual(rounds,[1,2,3])
        self.assertEqual(t.percent,99)

    def test_foreign_model_never_inherits_approval(self):
        model(self.ref,quant=True)
        c=dict(self.c,allow_unverified=True,baseline=str(self.ref))
        prefs=dict(config=self.c,recent=[],destinations=[],presets={})
        with patch.object(app,'prefs',prefs),patch.object(app,'pending',[]),patch.object(app,'paused',True),\
             patch.object(app,'DATA',self.root/'prefs.json'),patch.object(app,'RUNS',self.root/'new'/'runs'),\
             patch.object(app,'diagnosis',diagnosis()),patch.object(app.devices,'discover',return_value=[CARD]):
            with self.assertRaisesRegex(ValueError,'Only conversion'):app.start(c)
            self.assertFalse(app.pending)
            self.assertFalse(app.RUNS.exists())
            from settings import conversion
            reuse=conversion(c,history=True)
            self.assertEqual(reuse['action'],'save')
            self.assertFalse(reuse['allow_unverified'] or reuse['baseline'])

    def test_invalid_digest_or_torn_file(self):
        model(self.ref,quant=True,meta={'moss_source_sha256':'0'})
        self.assertRaises(ValueError,baseline.provenance,self.ref)
        before=proof.stamp(self.ref)
        with self.ref.open('ab') as f:f.write(b'trailing')
        self.assertRaises(ValueError,proof.unchanged,self.ref,before)
        self.assertRaises(ValueError,proof.tensor_hashes,self.ref)

    def test_previous_run_diff_reports_tensors_and_stages(self):
        directories=[self.root/name for name in ['001','002']]
        for i,p in enumerate(directories):
            p.mkdir()
            data=result()
            if i:data['records'][3]['latent']='changed'
            details={'signature':'same','software':{'torch':str(i)},'control':{'device':'cuda' if i else 'cpu'}}
            write_json(p/'verification.json',details)
            write_json(p/'hashes.json',{'ctq':{'layers.15.proj.ffn_up_gate.weight':i}})
            write_json(p/'results.json',data)
        delta=proof.compare_runs(p,details,data['records'])
        self.assertEqual(delta['software'],['torch'])
        self.assertFalse(delta['same_ctq'])
        self.assertEqual(delta['tensors']['ctq']['changed'],['layers.15.proj.ffn_up_gate.weight'])
        self.assertEqual(delta['stages'][0]['fields'],['latent'])
        self.assertIsNone(proof.compare_runs(p,dict(details,signature='other'),data['records']))
        write_json(directories[0]/'state.json',{'state':'error'})
        self.assertIsNone(proof.compare_runs(p,details,data['records']))

    def test_device_selection_and_memory(self):
        small=dict(CARD,uuid='GPU-other',total=8192,index=0)
        cards=[small,CARD]
        self.assertEqual(devices.execution(self.c,cards,'auto')['gpu'],CARD['uuid'])
        self.assertRaisesRegex(ValueError,'11500',devices.execution,self.c,cards,'GPU-other')
        self.assertRaisesRegex(ValueError,'unavailable',devices.execution,self.c,cards,'GPU-missing')
        self.assertRaises(ValueError,devices.execution,self.c,[],'auto')
        light=normalize(dict(self.c,action='save',modes=['fp8']))
        self.assertEqual(devices.execution(light,[],'auto')['device'],'cpu')
        self.assertEqual(devices.execution(light,cards,'cpu')['device'],'cpu')
        self.assertGreater(devices.required(dict(self.c,size=2048)),devices.required(self.c))
        self.assertGreater(devices.required(dict(self.c,rows=256)),devices.required(self.c))
        with patch.object(devices,'query',return_value=cards),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'GPU-test'}):
            self.assertEqual(devices.discover(),[CARD])
        with patch.object(guard,'query',return_value=[CARD]) as q:
            self.assertTrue(guard.idle(11000,'GPU-test'))
            self.assertFalse(guard.idle(14000,'GPU-test'))
            q.assert_called_with('GPU-test')

    def test_reference_drift_and_candidate_changes_are_distinct(self):
        change=dict(mode='bf16',scene=1,repeat=1,fields=['latent','pixels'])
        report=dict(repeats=1,previous=dict(stages=[change],tensors={}))
        self.assertEqual(proof.assessment(report)['status'],'reference_changed')
        change['mode']='ctq'
        report['previous']['tensors']['ctq']={'count':0}
        self.assertEqual(proof.assessment(report)['status'],'output_changed')
        report['previous']['tensors']['ctq']['count']=251
        self.assertEqual(proof.assessment(report)['status'],'checked')
        self.assertEqual(proof.assessment({'repeats':1})['status'],'single')
        self.assertEqual(proof.assessment({'verification':{'origins':{'ctq':'unverified'}}})['status'],'unverified')
        repeated=proof.assessment(dict(differences=[dict(change,mode='bf16',repeat=2)],repeats=2))
        self.assertTrue(repeated['within_run'] and repeated['reference_changed'])

    def test_deterministic_and_fast_histories_are_separate(self):
        args=('source',{'te':'clip','vae':'vae'},False)
        standard=proof.run_signature(self.c,*args)
        self.assertNotEqual(standard,proof.run_signature(dict(self.c,deterministic=True),*args))
        self.assertNotEqual(standard,proof.run_signature(dict(self.c,include_ctq=False),*args))
        self.assertEqual(standard,proof.run_signature(dict(self.c,ctq_seed=1234,repeats=3),*args))
        self.assertNotEqual(standard,proof.run_signature(dict(self.c,seed=1234),*args))
        self.assertFalse(normalize(dict(self.c,action='save',deterministic=True))['deterministic'])

    def test_input_type_cache_invalidated_on_replace(self):
        plan(self.c)
        model(Path(self.c['te']),variant=5)
        self.assertRaisesRegex(ValueError,'Qwen',plan,self.c)

    def test_counter_failure_and_ctq_optional(self):
        d=diagnosis()
        d.update(ctq_cpu=False,ctq_cuda=False)
        self.assertRaisesRegex(ValueError,'ctq',environment.require,self.c,{'control':''},d)
        self.assertEqual(environment.require(self.c,{'control':'external'},d)['device'],'cuda')
        d['counters']=False
        self.assertRaisesRegex(ValueError,'counters',environment.require,self.c,{'control':'external'},d)
        c=normalize(dict(self.c,action='save',modes=['hq']))
        self.assertEqual(environment.require(c,{'control':''},d)['device'],'cuda')
        d['features']['moss']=False
        self.assertRaisesRegex(ValueError,'MOSS',environment.require,c,{'control':''},d)

    def test_only_usable_features_enabled(self):
        py=self.root/'python.exe'
        py.touch()
        fake=dict(python=True,torch=True,safetensors=True,fp8=True,int8=False,cuda=False,versions={})
        with patch.object(environment,'probe',return_value=fake),patch.object(environment,'gpu_list',return_value=[]):
            d=environment.diagnose(dict(python=str(py),comfy='',ctq='',gpu='cpu'))
        self.assertFalse(d['compare'])
        self.assertEqual([k for k,v in d['formats'].items() if v],['fp8'])
        light=normalize(dict(self.c,action='save',modes=['fp8']))
        self.assertEqual(environment.require(light,{'control':''},d)['device'],'cpu')
        self.assertRaises(ValueError,environment.validated,dict(python='python.exe'))

    def test_saved_empty_paths_and_portable_venv_discovery(self):
        portable=self.root/'portable'
        root=portable/'ComfyUI'
        (root/'comfy').mkdir(parents=True)
        (root/'comfy/sd.py').touch()
        python=portable/'python_embeded/python.exe'
        python.parent.mkdir()
        python.touch()
        self.assertEqual(environment.normalize_comfy(portable),root)
        self.assertEqual(environment.validated(dict(comfy=str(portable)))['python'],str(python))
        venv=root/'.venv/Scripts/python.exe'
        venv.parent.mkdir(parents=True)
        venv.touch()
        self.assertEqual(environment.validated(dict(comfy=str(root)))['python'],str(venv))
        saved=dict(python=str(venv),comfy='',ctq='',gpu='cpu')
        with patch.dict(os.environ,{},clear=True),patch.object(environment,'candidates',return_value=[dict(comfy=str(root))]):
            self.assertEqual(environment.initial(saved)[0],saved)

    def test_another_drive_portable_and_matrix(self):
        drive=self.root/'other volume'
        portable=drive/'AI/ComfyUI_windows_portable_nvidia/ComfyUI'
        matrix=drive/'StabilityMatrix/Data/Packages/Custom name'
        for p in (portable,matrix):
            (p/'comfy').mkdir(parents=True)
            for f in ['comfy/sd.py','folder_paths.py','execution.py']:(p/f).touch()
        partial=matrix.parent/'Embedded library'
        (partial/'comfy').mkdir(parents=True)
        (partial/'comfy/sd.py').touch()
        exe=portable.parent/'python_embeded/python.exe'
        exe.parent.mkdir()
        exe.touch()
        with patch.object(environment,'fixed_roots',return_value=[drive]):
            found={x['comfy']:x['python'] for x in environment.candidates()}
        self.assertEqual(found[str(portable)],str(exe))
        self.assertIn(str(matrix),found)
        self.assertNotIn(str(partial),found)

    def test_below_minimum_vram_points_to_simple_export(self):
        py=self.root/'python.exe'
        py.touch()
        fake=dict(python=True,torch=True,safetensors=True,fp8=True,int8=True,cuda=True,low=True,images=True,versions={})
        with patch.object(environment,'probe',return_value=fake),patch.object(environment,'comfy_features',return_value=diagnosis()['features']),\
             patch.object(environment,'gpu_list',return_value=[dict(CARD,total=8192,free=7000)]),patch.object(guard,'Monitor'):
            d=environment.diagnose(dict(python=str(py),comfy=str(self.root),gpu='auto'))
        self.assertTrue(d['low_memory'])
        self.assertFalse(d['compare'])
        self.assertEqual({k for k,v in d['formats'].items() if v},{'fp8','int8'})
        self.assertRaisesRegex(ValueError,'11500',environment.require,self.c,{'control':'external'},d)

    def test_saved_layers_keep_source_identity_without_models(self):
        folder=self.root/'history'/'run01'
        folder.mkdir(parents=True)
        write_json(folder/'config.json',self.c)
        write_json(folder/'layers.json',{'bf16':{},'ctq':{},'hq':{}})
        write_json(folder/'verification.json',{'source':layouts.BASE_SHA256,'origins':{'ctq':'unverified','hq':'created'}})
        with patch.object(app,'RUNS',folder.parent):
            self.assertEqual(app.saved_layers('run01','bf16')['identity']['kind'],'base')
            self.assertEqual(app.saved_layers('run01','hq')['source_sha256'],layouts.BASE_SHA256)
            self.assertNotIn('source_sha256',app.saved_layers('run01','ctq'))
            self.assertRaises(ValueError,app.saved_layers,'../','ctq')

    def test_custom_model_path_and_venv_ctq(self):
        with patch.object(environment,'MODELS',self.root/'absent'),patch.object(environment,'libraries',return_value=[]):
            found=environment.model_candidates('',str(self.root))
        self.assertEqual(found['source'][0],str(self.src))
        self.assertEqual(found['vae'],[self.c['vae']])
        self.assertEqual(found['te'],[self.c['te']])
        py=self.root/'env/Scripts/python.exe'
        py.parent.mkdir(parents=True)
        py.touch()
        exe=py.with_name('ctq.exe')
        exe.touch()
        package=self.root/'env/Lib/site-packages/convert_to_quant'
        (package/'cli').mkdir(parents=True)
        (package/'__init__.py').touch()
        self.assertFalse(environment.package_for_ctq(str(exe),sys.executable))
        (package/'cli/main.py').write_text('--device --manual-seed --convrot --calib-samples',encoding='utf8')
        self.assertEqual(environment.package_for_ctq(str(exe),sys.executable),
                         {'ctq_python':str(py),'ctq_package':str(package)})

    def test_empty_first_launch_and_explicit_cancel(self):
        config=normalize(dict(self.c,action='save',modes=['fp8']))
        run=self.root/'fresh'/'runs'/'new'
        state=dict(active=True,id='new',folder=run,progress=Progress(config,plan(config)),c=config,
                   runtime=environment.require(config,plan(config),diagnosis()))
        with patch.object(app,'current',state),patch.object(app,'pending',[]):
            app.control({'op':'cancel','id':'new'})
            self.assertTrue(state['cancelling'])
            with patch.object(app.subprocess,'Popen') as start:
                app.execute(state)
                start.assert_not_called()
        self.assertEqual(state['progress'].event[0],'cancelled')
        self.assertTrue((run/'config.json').is_file())
        self.assertEqual(read_json(run/'state.json')['state'],'cancelled')

if __name__=='__main__':unittest.main(verbosity=2)
