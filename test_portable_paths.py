"""Portable settings, worker paths and fallback behavior. No CUDA or real model required."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
import devices
import environment
import portable_paths as pp
from jobs import read_json


class PortableTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.home = self.base / 'USB 量子化'
        self.dest = self.home / '保存先'
        self.dest.mkdir(parents=True)
        for key, value in dict(EDITION='CPU', HOME=self.home, OUTPUT=self.home/'output').items():
            ctx = patch.object(pp, key, value)
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_picker_reentry_and_cleanup(self):
        def cancel(*args):
            self.assertEqual(app.choose('dest',self.dest),'')
            return ''
        with patch.object(app,'show_picker',side_effect=cancel) as dialog:
            self.assertEqual(app.choose('dest',self.dest),'')
            dialog.assert_called_once()
        with patch.object(app,'show_picker',side_effect=OSError):
            with self.assertRaises(OSError):app.choose('dest',self.dest)
        with patch.object(app,'show_picker',return_value=str(self.dest)):
            self.assertEqual(app.choose('dest',self.dest),str(self.dest))

    def test_moving_tree_keeps_presets_and_nested_paths(self):
        prefs = dict(environment=dict(python=str(self.home/'runtime/python.exe'), comfy=''),
                     config=dict(source=str(self.home/'models/test.safetensors'), dest=str(self.dest),
                                 cal=['portable://untouched']), destinations=[str(self.dest)],
                     presets={'source': {'dest': 'not a path'}}, runtime=dict(python=str(self.home/'runtime/python.exe')))
        saved = pp.map_paths(prefs, pp.pack)
        self.assertEqual(saved['config']['dest'], 'portable://保存先')
        self.assertEqual(prefs['config']['dest'], str(self.dest))
        moved = self.home.rename(self.base/'moved')
        with patch.object(pp, 'HOME', moved):
            actual = pp.map_paths(saved, pp.unpack)
            self.assertEqual(actual['config']['dest'], str(moved/'保存先'))
            self.assertEqual(actual['runtime']['python'], str(moved/'runtime/python.exe'))
            self.assertEqual(actual['config']['cal'], prefs['config']['cal'])
            self.assertEqual(actual['presets'], prefs['presets'])
            self.assertEqual(actual['destinations'], [str(moved/'保存先')])

    def test_unrelated_volume_and_traversal_are_not_restored(self):
        with patch.object(pp, 'volume_id', return_value='abcd'):
            folder = str(self.base / 'elsewhere')
            ref = pp.pack(folder)
            self.assertTrue(ref.startswith('volume://abcd/'))
            self.assertEqual(pp.unpack(ref), folder)
            self.assertFalse(pp.unpack('portable://../file'))
            self.assertFalse(pp.unpack('portable://'+self.home.as_posix()))
        with patch.object(pp, 'volume_id', return_value='1234'):
            self.assertFalse(pp.unpack(ref))
            restored=pp.restore(dict(source=pp.unpack(ref),name='old',output_names={'hq':'old-hq'}))
            self.assertEqual((restored['name'],restored['output_names']),('',{}))

    def test_destination_saved_without_conversion_and_falls_back(self):
        settings = self.home/'settings.json'
        prefs = dict(config={}, destinations=[])
        with patch.multiple(app, DATA=settings, prefs=prefs, TEST=False):
            app.save_destination(str(self.dest))
            self.assertEqual(read_json(settings)['config']['dest'], 'portable://保存先')
            self.assertIsNone(app.save_destination(''))
            self.assertIsNone(app.save_destination(str(self.home/'missing')))
            self.assertEqual(prefs['config']['dest'], str(self.dest))
            self.dest.rmdir()
            c = pp.map_paths(read_json(settings), pp.unpack)['config']
            self.assertEqual(c['dest'], str(self.dest))
            self.assertEqual(pp.restore(c)['dest'], str(pp.OUTPUT))
            self.assertEqual(pp.restore(dict(source=str(self.home/'missing')))['source'], '')

    def test_package_cache_is_local_and_invalidates(self):
        files=['runtime/python.exe','probe_runtime.py','runtime/python313._pth']
        for name in ('torch/version.py','torch/lib/torch_cpu.dll','numpy/__init__.py',
                     'packaging/__init__.py','comfy_kitchen/__init__.py','safetensors/_safetensors_rust.pyd'):
            files.append('runtime/Lib/site-packages/'+name)
        for name in files:
            file=self.home/name
            file.parent.mkdir(parents=True,exist_ok=True)
            file.touch()
        with patch.multiple(environment, DATA=self.home, ROOT=self.home, EDITION='CPU',
                            PYTHON=self.home/files[0]), patch.object(environment,'probe',
                            return_value=dict(native=True,base='build path')) as check:
            self.assertTrue(environment.bundled_probe(True)['native'])
            self.assertTrue(environment.bundled_probe(True)['cached'])
            self.assertNotIn('base',environment.bundled_probe(True))
            self.assertEqual(check.call_count,1)
            (self.home/files[-1]).write_bytes(b'new')
            environment.bundled_probe(True)
            self.assertEqual(check.call_count,2)
            check.return_value={'error':'failed'}
            environment.bundled_probe(False)
            self.assertIn('error',environment.bundled_probe(True))
            self.assertEqual(check.call_count,4)

    def test_package_fails_before_probe_if_threads_dll_missing(self):
        from portable import package
        runtime=self.home/'runtime'
        runtime.mkdir()
        for name in ('vcruntime140.dll','vcruntime140_1.dll','msvcp140.dll',
                     'msvcp140_atomic_wait.dll','concrt140.dll'):
            (runtime/name).touch()
        with patch.object(package.subprocess,'check_output',side_effect=AssertionError):
            self.assertRaisesRegex(FileNotFoundError,'vcruntime140_threads',package.check,self.home)

    def test_auto_prefers_supported_calibration_card(self):
        response=(b'0,GPU-old,Old,24576,22000,0,43,590.1,7.5\n'
                  b'1,GPU-new,New,16384,12123,0,44,590.1,8.9\n')
        with patch('devices.subprocess.check_output',return_value=response):
            cards=devices.query()
        self.assertEqual(devices.select(cards,'auto')['uuid'],'GPU-new')
        self.assertEqual(devices.select(cards,'GPU-old')['capability'],7.5)

    def test_unified_startup(self):
        import sys
        from settings import conversion
        from test_support import CARD
        runtime=dict(native=True,torch=True,python=True,safetensors=True,low=True,
                     cuda=True,fp8=True,int8=True,versions={'cuda':'13.0'})
        with patch.multiple(environment,EDITION='Portable',PYTHON=Path(sys.executable)), \
             patch.object(environment,'bundled_probe',side_effect=lambda *_:runtime.copy()), \
             patch.object(environment,'gpu_list') as cards,patch('guard.Monitor'):
            cfg,_=environment.initial()
            self.assertEqual(cfg['gpu'],'auto')
            for card,device,hq in [(None,'cpu',False),(dict(CARD,driver='577.1'),'cpu',False),
                                   (dict(CARD,total=2048),'cpu',False),(dict(CARD,total=8192),'cuda',False),
                                   (dict(CARD,capability=7.5),'cuda',False),(dict(CARD,capability=8.9),'cuda',True)]:
                with self.subTest(card=card):
                    cards.return_value=[card] if card else []
                    d=environment.diagnose(cfg,reuse=True)
                    self.assertEqual(sum(d['formats'].values()),6 if hq else 2)
                    for mode in ('int8','fp8'):
                        self.assertEqual(environment.require(conversion({'modes':[mode]}),{},d)['device'],device)
                    if not hq:
                        self.assertRaises(ValueError,environment.require,conversion({'modes':['hq']}),{},d)
            cards.return_value=[]
            saved=dict(cfg,gpu='GPU-old')
            self.assertEqual(environment.diagnose(saved,reuse=True)['config']['gpu'],'auto')
            self.assertEqual(saved['gpu'],'GPU-old')
            cards.return_value=[CARD]
            self.assertFalse(environment.diagnose(dict(cfg,gpu='cpu'),reuse=True)['cuda'])

    def test_portable_defaults_ignore_other_installations(self):
        with patch.object(environment, 'EDITION', 'CPU'), \
             patch.object(environment, 'candidates', side_effect=AssertionError), \
             patch.object(environment, 'libraries', side_effect=AssertionError), \
             patch.object(environment, 'MODELS', self.home), \
             patch.dict(os.environ, MOSS_COMFY='other', MOSS_PYTHON='other', CUDA_VISIBLE_DEVICES='-1'):
            cfg, candidates = environment.initial(dict(python='old', gpu='auto'))
            self.assertFalse(candidates)
            self.assertEqual(cfg, dict(comfy='', python=str(pp.PYTHON), ctq='', gpu='cpu'))
            self.assertFalse(environment.model_candidates()['source'])
            with patch.object(devices, 'query', side_effect=AssertionError):
                self.assertEqual(devices.discover(), [])
