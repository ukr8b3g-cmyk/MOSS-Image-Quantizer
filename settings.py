import os, re
from pathlib import Path
from portable_paths import ROOT, HOME, OUTPUT, EDITION
MODELS=HOME/'models'
FORMATS={'fp8':5.41,'int8':5.41,'hq':5.41,'quality':5.81,'balanced':5.03,'compact':4.14}
SUFFIXES=dict(fp8='FP8',int8='INT8-ConvRot',hq='INT8-HQ',quality='INT8-Quality',
              balanced='W6A8-Balanced',compact='W4A8-Compact')
CAL=[
 'A bright anime illustration of an adult cyclist in a yellow jacket, blue sky, cherry blossoms, wide angle.',
 'Photograph of an elderly potter shaping a blue vase in a sunlit workshop, subtle details, natural skin.',
 'A red train passes a lakeside village at dusk, poster with the words "NIGHT TRAIN" in cream letters.',
 'An elegant book cover with large Japanese title "青い海", a white sailboat, indigo screen print.',
]
EMBEDDINGS=ROOT/'assets'/'calibration.safetensors'
EMBEDDINGS_HASH='c1a91485b660a0777e891f825b10d1fe0cadf420083f491c70729bdf2c49d52e'

def check_embeddings(texts):
    from proof import sha256
    if any(p and p not in CAL for p in texts):
        raise ValueError('Choose built-in prompts or use ComfyUI / 標準プロンプトに戻すか ComfyUI を選択してください')
    if not EMBEDDINGS.is_file() or sha256(EMBEDDINGS)!=EMBEDDINGS_HASH:
        raise ValueError('Restore assets/calibration.safetensors / 同梱のキャリブレーションデータを復元してください')

TEST=[
 'A detailed anime illustration of a young adult violinist in a navy coat playing under orange maple trees, expressive face, afternoon light.',
 'Editorial photograph of a ceramic teapot beside a glass of water and three ripe pears, side light on a wooden table, shallow depth of field.',
 'Graphic poster for a city cafe, large text "BLUE MOON", a blue porcelain coffee cup, yellow background, elegant lettering.',
]
def defaults():
    return dict(source='',dest=str(OUTPUT),
        modes=['int8' if EDITION=='CPU' else 'hq'],action='save',compare=False,images=True,reuse=False,theme='dark',
        balanced_profile='auto',seed=8531,cfg=4.0,steps=32,size=1024,
        calsteps=12,calsize=512,rows=64,cal=CAL,tests=TEST,te=str(MODELS/'qwen3.5_9b_int8_convrot.safetensors'),
        vae=str(MODELS/'flux2-vae.safetensors'),lang='ja',name='',output_names={},baseline='',ctq_device='cpu',
        include_ctq=False,ctq_seed=8531,repeats=1,deterministic=False,allow_unverified=False)
def stem(src):
    return re.sub('[-_]bf16(?=[_-]|$)','',Path(src).stem,flags=re.I).rstrip('-_') or Path(src).stem
def paths(c):
    root=Path(c['dest'])
    prefix=c['name'].strip() or stem(c['source'])  # Legacy settings store a shared prefix.
    overrides=c.get('output_names',{})
    files={}
    for k in c['modes']:
        if k not in SUFFIXES:raise ValueError('Select output / 形式を選択してください')
        name=overrides.get(k,'').strip()
        if name:
            name=re.sub(r'\.safetensors$','',name,flags=re.I)
        else:
            name=prefix+'-'+SUFFIXES[k]
        if (not re.fullmatch(r'[^<>:"/\\|?*\x00-\x1f]+',name) or name.endswith((' ','.')) or
                len((name+'.safetensors').encode('utf-16-le'))>510 or
                (os.path.isreserved(name) if hasattr(os.path,'isreserved') else Path(name).is_reserved())):
            raise ValueError('Invalid output name / 保存名が無効です')
        files[k]=root/(name+'.safetensors')
    if len({p.name.casefold() for p in files.values()})!=len(files):
        raise ValueError('Use distinct file names / 形式ごとに異なる保存名を指定してください')
    return files
def normalize(values):
    if not isinstance(values,dict):raise ValueError('Invalid settings / 設定を確認してください')
    c=defaults()
    c.update({k:v for k,v in values.items() if k in c})
    if not isinstance(c['modes'],list) or not all(isinstance(k,str) and k in FORMATS for k in c['modes']):
        raise ValueError('Invalid formats / 形式を確認してください')
    if not all(isinstance(c[key],str) for key in ('name','source','dest','te','vae','baseline')):
        raise ValueError('Invalid path / ファイルの場所を確認してください')
    if not isinstance(c['cal'],list) or not all(isinstance(s,str) for s in c['cal']):
        raise ValueError('Invalid prompts / キャリブレーション用のプロンプトを確認してください')
    if not isinstance(c['output_names'],dict) or not all(k in SUFFIXES and isinstance(v,str) for k,v in c['output_names'].items()):
        raise ValueError('Invalid output names / 保存名が無効です')
    if c['balanced_profile'] not in ('auto','base','sft'):
        raise ValueError('Invalid Balanced profile / Balanced の保護層設定を確認してください')
    if 'action' not in values and values.get('compare'):
        c['action']='both'
    if c['action'] not in ('save','both','compare'):raise ValueError('Invalid operation / 実行方法を選択してください')
    c['compare']=c['action']!='save'
    if c['ctq_device'] not in ('cpu','cuda'):raise ValueError('Invalid ctq device / ctq の変換デバイスを確認してください')
    # Existing comparison records predate the optional ctq control.
    if 'include_ctq' not in values and (c['compare'] or c['baseline']):c['include_ctq']=True
    if type(c['include_ctq']) is not bool:raise ValueError('Invalid reference selection')
    if not c['include_ctq']:c['baseline']=''
    c['reuse']=bool(c['reuse'] and c['action']=='compare')
    c['allow_unverified']=c['compare'] and c['allow_unverified'] is True
    c['deterministic']=c['compare'] and c['deterministic'] is True
    for k in ('source','dest','te','vae','baseline'):
        c[k]=c[k].strip().strip('"')
        if c[k]: c[k]=str(Path(c[k]))
    return c

# Legacy comparison records can still be viewed. Never reinterpret a pending
# comparison as permission to save large checkpoints.
def export_options(values):
    return {k:v for k,v in values.items() if k in
        ('source','dest','name','output_names','modes','balanced_profile','cal','calsteps','calsize','rows','cfg','seed','te','theme','lang')}

def conversion(values,*,history=False):
    if not history and (values.get('action','save')!='save' or values.get('compare') or values.get('reuse')):
        raise ValueError('Only conversion is supported. Reload the page / 変換専用です。画面を再読み込みしてください')
    return normalize(export_options(values))

def validate(c,existing=False,*,native=False):
    validate_options(c,existing)
    if not Path(c['dest']).is_absolute(): raise ValueError('Absolute path required / 保存先は絶対パスで指定してください')
    for field in ('source', 'te','vae','baseline'):
        if field=='baseline' and (not c['compare'] or not c[field]):continue
        if field=='vae' and not c['compare']:continue
        if field=='te' and not c['compare'] and (native or not set(c['modes'])-{'fp8','int8'}):continue
        p=Path(c[field])
        if not p.is_absolute() or not p.is_file() or p.suffix.lower()!='.safetensors':
            name,ja={'te':('Qwen3.5-9B text encoder','Qwen3.5-9B テキストエンコーダー'),
                     'vae':('FLUX.2 VAE','FLUX.2 VAE'),'baseline':('INT8 reference','比較用 INT8'),
                     'source':('BF16 source','BF16 入力モデル')}[field]
            raise ValueError(f'Select the {name} / {ja}を選択してください')
    for p in paths(c).values():
        if existing and not p.is_file():raise FileNotFoundError(f'Existing file required / 既存のモデルが見つかりません {p}')
        if not existing and c['action']!='compare' and os.path.lexists(p):raise FileExistsError(f'Already exists / 同名ファイルがあります {p}')

def validate_options(c,existing=False):
    if not c['modes'] or len(set(c['modes']))!=len(c['modes']) or not set(c['modes'])<=FORMATS.keys(): raise ValueError('Select output / 形式を選択してください')
    needs_cal=not existing and bool(set(c['modes'])-{'int8','fp8'})
    if c['compare']:
        if c['include_ctq'] and not c['baseline'] and (type(c['ctq_seed']) is not int or not 0<=c['ctq_seed']<=4294967295):
            raise ValueError('ctq seed must be 0–4294967295 / ctq シードは 0～4294967295 の整数で指定してください')
        if type(c['repeats']) is not int or c['repeats'] not in (1,2,3,5):
            raise ValueError('Select repetitions / 繰り返し回数を選択してください')
    keys=(['steps','size'] if c['compare'] else [])+(['calsteps','rows','calsize'] if needs_cal else [])
    if c['compare'] or needs_cal:
        keys.append('seed')
        if type(c['cfg']) not in (int,float) or not 0<c['cfg']<float('inf'):raise ValueError('CFG must be positive / CFG は 0 より大きい値にしてください')
    labels={'calsteps':'キャリブレーションのステップ','rows':'抽出行数','calsize':'キャリブレーションの解像度','size':'比較の解像度','steps':'比較のステップ','seed':'シード'}
    for k in keys:
        minimum=0 if k=='seed' else 1
        if type(c[k])!=int or c[k]<minimum:
            raise ValueError(f'{k} requires an integer ≥ {minimum} / {labels[k]}は {minimum} 以上の整数で指定してください')
        if k=='seed' and c[k]>9007199254740991:
            raise ValueError('Seed must be ≤ 9007199254740991 / シードは 9007199254740991 以下で指定してください')
        if k.endswith('size') and c[k]%16:raise ValueError(f'{k} must be a multiple of 16 / {labels[k]}は16の倍数で指定してください')
    for field in ['cal','tests']:
        if field=='cal' and not needs_cal or field=='tests' and not c['compare']:continue
        if not isinstance(c[field],list) or not c[field] or not all(isinstance(x,str) and x.strip() for x in c[field]):
            if field=='tests':raise ValueError('Enter a comparison prompt / 比較用のプロンプトを入力してください')
            raise ValueError('Enter a calibration prompt / キャリブレーション用のプロンプトを入力してください')
