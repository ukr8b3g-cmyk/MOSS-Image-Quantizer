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
        self.assertLess(float((q1!=q2).float().mean()),0.001)
        self.assertLess(float(((q1*s1-w)@rotate(x).T).norm()),float(((w.div(s1).round()*s1-w)@rotate(x).T).norm()))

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
