"""Offline regression tests for built-in conditioning and runtime selection."""
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import environment
from baseline import header
from jobs import plan
from settings import CAL, EMBEDDINGS, check_embeddings, conversion
from test_support import CARD, config_at


class StandaloneTests(unittest.TestCase):
    def test_bundle(self):
        check_embeddings(CAL)
        info = header(EMBEDDINGS)
        self.assertEqual(json.loads(info.pop('__metadata__')['prompts']), ['', *CAL])
        self.assertEqual(set(info), set(map(str, range(5))))
        for field in info.values():
            self.assertEqual(field['shape'][::2], [1, 4096])
            self.assertEqual(field['dtype'], 'F32')
        with patch('settings.EMBEDDINGS_HASH', 'bad'):
            self.assertRaises(ValueError, check_embeddings, CAL)

    def test_native_plan_does_not_need_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = conversion(dict(source=config_at(tmp)['source'], te='', dest=tmp,
                                modes=['hq','quality','balanced','compact']))
            self.assertEqual(len(plan(c, native=True)['files']), 4)
            self.assertRaisesRegex(ValueError, 'Qwen', plan, c)
            c['cal'] = ['a custom prompt']
            self.assertRaisesRegex(ValueError, 'built-in', plan, c, native=True)
            c['modes'] = ['int8']
            self.assertEqual(len(plan(c, native=True)['files']), 1)

    def test_standalone_diagnosis(self):
        runtime = dict(native=True, torch=True, python=True, cuda=True, low=True,
                       safetensors=True, fp8=True, int8=True, versions={})
        with patch.object(environment,'probe',return_value=runtime), \
             patch.object(environment,'gpu_list',return_value=[CARD]), \
             patch.object(environment,'comfy_features',side_effect=AssertionError):
            cfg = dict(comfy='', python=sys.executable, gpu='auto')
            d = environment.diagnose(cfg)
            self.assertTrue(all(d['formats'].values()))
            self.assertFalse(d['compare'])
            self.assertFalse(d['features']['moss'])
            self.assertEqual(environment.require(conversion({}),{},d)['device'], 'cuda')
            for missing in ('low','native','cuda'):
                with patch.dict(runtime,{missing:False}):
                    result = environment.diagnose(cfg)
                    self.assertFalse(result['formats']['compact'])
                    self.assertEqual(result['formats']['hq'],missing=='low')
                    self.assertTrue(result['formats']['int8'])
            cfg['gpu']='cpu'
            self.assertFalse(environment.diagnose(cfg)['formats']['hq'])

    def test_network_shapes_and_schedule(self):
        try:
            import native_engine as backend
        except ImportError as e:
            self.skipTest(str(e))
        t = backend.t
        with t.device('meta'):
            net = backend.Network()
        self.assertEqual(sum(len(b.proj) for b in net.layers), 168)
        self.assertEqual(backend.positions(16,10,'cpu').shape, (1,266,1,64,2,2))
        self.assertEqual(backend.schedule(12).numel(), 13)
        self.assertEqual(backend.schedule(1).tolist(), [1,0])
        self.assertAlmostEqual(backend.schedule(2)[1].item(), 5/6)
        self.assertTrue(t.isfinite(backend.situ(t.ones(4), t.zeros(4))).all())
