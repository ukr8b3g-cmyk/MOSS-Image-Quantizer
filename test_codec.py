import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import unittest
import json
from collections import Counter
from settings import defaults,paths,validate,MODELS
from baseline import inspect,header,verify_control,verify_source
from layouts import mode_for
try:
    from codec import encode,rotate,gptq,t
    from comfy_kitchen.backends.eager import w4a8_int8 as low
    from safetensors import safe_open
except ImportError:
    t=None

class Test(unittest.TestCase):
    def test_settings(self):
        c=defaults()
        c['name']='../test'
        self.assertRaises(ValueError,paths,c)
        c['name']='a'
        c['modes']=[]
        self.assertRaises(ValueError,validate,c)

    def test_presets(self):
        for mode,expected in dict(fp8={'fp8':168},int8={'int8':168},hq={'hq':168},quality={'hq':126,'bf16':42},
                balanced={'hq':114,'bf16':12,'w6':42},compact={'hq':84,'w4':42,'w6':42}).items():
            got=Counter(mode_for(mode,i,k,range(12)) for i in range(42) for k in ('o','ffn_up_gate','qkv','ffn_down'))
            self.assertEqual(got,expected)

    @unittest.skipUnless(t,'Needs PyTorch, safetensors and comfy-kitchen')
    def test_gptq(self):
        t.manual_seed(33)
        x=t.randn(300,512)
        w=t.randn(24,512)
        q1,s1=gptq(w,x,{},128)
        q2,s2=gptq(w,x,{},512)
        # A batched update and successive rank-one updates can straddle a half
        # integer in float32. One changed rounding decision feeds later columns.
        self.assertTrue(t.equal(s1,s2))
        self.assertTrue(t.equal(q1[:,:128],q2[:,:128]))
        inputs=rotate(x).T
        naive=((w.div(s1).round()*s1-w)@inputs).norm()
        for q,scale in ((q1,s1),(q2,s2)):
            self.assertLess(float(((q*scale-w)@inputs).norm()),float(naive))

    @unittest.skipUnless(t,'Needs PyTorch, safetensors and comfy-kitchen')
    def test_gptq_tile_boundaries(self):
        # Independent correlated pairs, both within a tile and across every
        # 128-column boundary. The first 0.4 rounds to 0 and shifts its partner
        # to about 0.59, safely above 0.5. Without feedback both round to 0.
        x=t.eye(512)
        w=t.zeros(2,512)
        w[:,0]=t.tensor([127.,-254.])
        expected=w.sign().to(t.int8)*127
        for j in (63,127,255,383):
            x[:,j+1].add_(x[:,j],alpha=0.75)
            w[:,j:j+2]=t.tensor([[0.4],[-0.8]])
            expected[:,j+1]=t.tensor([1,-1])
        rows=rotate(x)  # ConvRot is its own inverse.
        for block in (128,512):
            with self.subTest(block=block):
                q,scale=gptq(w,rows,{},block)
                self.assertTrue(t.equal(scale,t.tensor([[1.],[2.]])))
                self.assertTrue(t.equal(q,expected))

    @unittest.skipUnless(t,'Needs PyTorch, safetensors and comfy-kitchen')
    def test_formats(self):
        t.manual_seed(173)
        w=t.randn(32,512,dtype=t.bfloat16)
        for fmt in ('bf16','int8','fp8','hq','w6','w4'):
            data=encode(w,fmt,t.randn(768,512),{})
            if fmt=='bf16':
                self.assertTrue(t.equal(data['weight'],w))
                continue
            meta=json.loads(bytes(data['comfy_quant'].tolist()))
            if fmt in ('w4','w6'):
                z=low.dequantize_w4a8_int8_weight(data['weight'],data['weight_s_rel'],data['weight_s_channel'],codebook=data.get('weight_codebook'),group_size=meta['group_size'],output_dtype=t.float32)
            else:
                z=data['weight'].float()*data['weight_scale']
                if fmt!='fp8':z=rotate(z)
            self.assertLess(float((z-w).norm()/w.float().norm()),0.12)

if __name__=='__main__':
    if t:t.set_num_threads(3)
    unittest.main(verbosity=2)
