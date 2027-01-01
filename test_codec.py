import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import unittest
import json
from collections import Counter
from settings import defaults,paths,validate,MODELS
from baseline import inspect,header,verify_control,verify_source
from layouts import mode_for,PRECISIONS,format_metadata
try:
    from codec import encode,rotate,gptq,t,open_weights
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

    def test_preset_metadata_separates_precision_from_method(self):
        for mode,label,expected in [
            ('quality','INT8 Quality',{'INT8':126,'BF16':42}),('hq','INT8 HQ',{'INT8':168}),
            ('int8','INT8 ConvRot',{'INT8':168}),('fp8','FP8',{'FP8':168}),
            ('balanced','W6A8 Balanced',{'W6A8':42,'INT8':114,'BF16':12}),
            ('compact','W4A8 Compact',{'W4A8':42,'W6A8':42,'INT8':84})]:
            counts=Counter(PRECISIONS[mode_for(mode,i,k,range(12))] for i in range(42)
                           for k in ('o','ffn_up_gate','qkv','ffn_down'))
            meta=format_metadata(mode,counts)
            self.assertEqual(meta['moss_format'],label)
            self.assertEqual(json.loads(meta['counts']),expected)

    @unittest.skipUnless(t,'Needs PyTorch, safetensors and comfy-kitchen')
    def test_windows_tensor_reader(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sample.safetensors'
            src=t.arange(512,dtype=t.bfloat16).view(2,256)
            save_file({'weight':src},str(path))
            with patch('codec.safe_open',wraps=safe_open) as reader:
                with open_weights(path) as f:
                    restored=f.get_tensor('weight')
                if os.name=='nt':
                    self.assertEqual(reader.call_args.kwargs['backend'],'pread')
            self.assertTrue(t.equal(restored,src))

    @unittest.skipUnless(t,'Needs PyTorch, safetensors and comfy-kitchen')
    def test_multi_export_releases_each_output_before_reopen(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import codec
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            src=folder/'model.safetensors'
            w=t.arange(256,dtype=t.bfloat16).view(1,256)
            save_file({'layers.0.proj.o.weight':w,'other':t.ones(2)},str(src))
            outputs={mode:folder/(mode+'.safetensors') for mode in ('int8','fp8')}
            stage=folder/'stage'
            stage.mkdir()
            stores=[]
            def write(data,path,metadata):
                self.assertEqual(Path(path).parent,stage)
                save_file(data,path,metadata=metadata)
                stores.append(data)
            def reopen(path):
                if Path(path)!=src:
                    self.assertFalse(stores[-1], 'Output still resident at verification')
                return open_weights(path)
            with patch.dict(os.environ,MOSS_SAVE_DIR=str(stage)),patch.object(codec,'inspect',return_value=''), \
                 patch.object(codec,'save_file',side_effect=write), \
                 patch.object(codec,'open_weights',side_effect=reopen), \
                 patch.object(codec,'verify_candidate') as verify:
                codec.export({'source':str(src)},outputs,{},[],lambda *args:None,device='cpu')
            self.assertEqual([call.args[1] for call in verify.call_args_list],list(outputs))
            self.assertEqual(len(stores),2)
            for mode,file in outputs.items():
                with open_weights(file) as f:
                    self.assertEqual(f.metadata()['preset'],mode)
                    self.assertEqual(f.metadata()['moss_format'],{'fp8':'FP8','int8':'INT8 ConvRot'}[mode])
                    self.assertEqual(json.loads(f.metadata()['counts']),{mode.upper():1})
                    self.assertTrue(t.equal(f.get_tensor('other'),t.ones(2)))
                    expected=encode(w,mode,None,{})['weight']
                    self.assertTrue(t.equal(f.get_tensor('layers.0.proj.o.weight').float(),expected.float()))

    @unittest.skipUnless(t,'Needs PyTorch, safetensors and comfy-kitchen')
    def test_export_verifies_every_projection_before_rename(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from safetensors.torch import save_file
        import analysis,codec
        from settings import FORMATS
        t.manual_seed(71)
        with TemporaryDirectory() as tmp:
            src=Path(tmp)/'Test-bf16.safetensors'
            shapes={key:(16,256) for key in analysis.SHAPES}
            cal={(i,k):t.randn(64,256) for i in range(42) for k in shapes}
            original={f'layers.{i}.proj.{k}.weight':t.randn(*shapes[k],dtype=t.bfloat16) for i,k in cal}
            save_file(original,str(src))
            c=dict(defaults(),source=str(src),dest=tmp,modes=list(FORMATS))
            files=paths(c)
            with patch.dict(analysis.SHAPES,shapes),patch.object(codec,'inspect',return_value=''):
                counts=codec.export(c,files,cal,list(range(12)),lambda *event:None,device='cpu')
                for m,p in files.items():
                    data=codec.verify_candidate(p,m)
                    self.assertEqual(data['counts'],counts[m])
                    self.assertEqual(len(data['layers']),168)
                with open_weights(files['hq']) as h,open_weights(files['quality']) as q,open_weights(files['int8']) as normal:
                    for k,v in original.items():
                        self.assertTrue(t.equal(q.get_tensor(k),v if '.proj.o.' in k else h.get_tensor(k)))
                        self.assertFalse(t.equal(h.get_tensor(k),normal.get_tensor(k)))
                bad=Path(tmp)/'invalid.safetensors'
                def corrupt(data,path,metadata):
                    del data['layers.41.proj.o.weight_scale']
                    save_file(data,path,metadata=metadata)
                with patch.object(codec,'save_file',side_effect=corrupt),self.assertRaises(ValueError):
                    codec.export(c,{'int8':bad},{},[],lambda *event:None,device='cpu')
                self.assertFalse(bad.exists())
                self.assertFalse(list(Path(tmp).glob('.moss-*')))

    @unittest.skipUnless(t,'Needs PyTorch, safetensors and comfy-kitchen')
    def test_invalid_calibration(self):
        w=t.ones(2,256)
        for rows in (t.empty(0,256),t.ones(1,128),t.full((1,256),float('nan'))):
            self.assertRaisesRegex(ValueError,'Invalid calibration',gptq,w,rows,{})
        self.assertRaises(ValueError,mode_for,'unknown',0,'o',[])
        self.assertRaises(ValueError,encode,w,'unknown',None,{})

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
