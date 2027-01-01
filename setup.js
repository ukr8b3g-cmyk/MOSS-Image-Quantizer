'use strict'
let probing=false, envCards=[],envChoices=[],envReport=null
function msg(error){
 const s=error.message||String(error)
 const parts=s.split(' / ')
 return parts.length===2&&/[ぁ-ヿ一-龠]/.test(parts[1])?parts[$('lang').value==='ja'?1:0]:s
}
function configurePaths(){
 for(const [key,holder,name] of [
  ['comfy','envComfy','ComfyUI フォルダー|ComfyUI folder'],
  ['python','envPython','処理用 Python|Worker Python'],
  ['model_root','envModels','モデルフォルダー|Models folder']]){
  const label=el('label'),input=el('input'),row=el('div','','path')
  input.id=key;label.htmlFor=key;label.dataset.t=name
  input.autocomplete='off';input.spellcheck=false
  const pick=btn('',async()=>{
   try{
    const path=await api('pick',{key,path:input.value||$('comfy').value||state.root})
    if(!path)return
    input.value=path.replaceAll('/','\\')
    if(key==='comfy')syncPython()
    dirtyEnvironment()
   }catch(e){put('envStatus',msg(e))}
  })
  pick.dataset.t='参照…|Browse…'
  input.oninput=()=>{if(key==='comfy')syncPython();dirtyEnvironment()}
  row.append(input,pick);$(holder).append(label,row)
 }
 $('gpuChoice').onchange=dirtyEnvironment
 $('installations').onchange=()=>{
  if($('installations').value==='none'){
   $('comfy').value=''
   if(state.portable||!$('python').value)$('python').value=state.launchPython||''
   envOptions($('gpuChoice').value)
   dirtyEnvironment()
   $('installations').focus()
   return
  }
  const item=envChoices.find(x=>x.comfy===$('installations').value)
  $('comfy').value=item?.comfy||'';$('python').value=item?.python||''
  setPythonAccess()
  if(!item)$('comfy').focus()
  dirtyEnvironment()
 }
 $('envLang').onchange=()=>{$('lang').value=$('envLang').value;$('lang').dispatchEvent(new Event('change'))}
 $('settings').onclick=$('setupNotice').onclick=guard(openEnvironment)
 $('closeEnv').onclick=$('envLater').onclick=()=>$('environment').close()
 $('checkEnv').onclick=()=>checkEnvironment(false)
 $('findEnv').onclick=async()=>{
  try{
   const data=await api('detect',{model_root:$('model_root').value})
   envChoices=data.choices;envCards=data.devices
   fillEnvironment(data.environment,$('model_root').value)
   dirtyEnvironment()
   put('envStatus',tr('候補を更新しました。|Installation list updated.'))
  }catch(e){put('envStatus',msg(e))}
 }
 $('copyDiag').onclick=async()=>{
  if(!envReport)return
  const info={versions:envReport.versions,features:envReport.features,formats:envReport.formats,
   devices:envReport.devices.map(({name,total,driver})=>({name,total,driver}))}
  try{await navigator.clipboard.writeText(JSON.stringify(info,null,2));put('envStatus',tr('パスを除いてコピーしました。|Copied without file paths.'))}
  catch{put('envStatus',tr('コピーできません。詳細を選択してください。|Select the details to copy them manually.'))}
 }
 $('identify').onclick=guard(identifyModel)
}
function setPythonAccess(){
 $('envPython').hidden=!!state.portable&&$('installations').value==='none'
}
function syncPython(){
 const path=$('comfy').value.replace(/[\\\/]+$/,'').toLowerCase()
 const cfg=envChoices.find(x=>x.comfy.toLowerCase()===path)
 $('installations').value=cfg?.comfy||'';$('python').value=cfg?.python||''
 setPythonAccess()
}
function dirtyEnvironment(){
 $('diag').hidden=true;envReport=null
 $('envLater').classList.remove('mainButton');$('checkEnv').classList.add('mainButton')
 put('envLater',tr('あとで設定|Set up later'))
 put('envStatus','')
 put('checkEnv',tr('診断して保存|Check and save'))
}
function envOptions(gpu){
 const sel=$('installations')
 const selected=envChoices.find(x=>x.comfy.toLowerCase()===$('comfy').value.toLowerCase())
 sel.replaceChildren(...envChoices.map(x=>new Option(base(x.comfy)+'  ·  '+(x.moss?x.mixed?'MOSS / W6 / W4':'MOSS':tr('MOSS 非対応|No MOSS support'))+'  ·  '+x.comfy,x.comfy)),new Option(tr('ComfyUI なし（標準プロンプト）|No ComfyUI (built-in prompts)'),'none'),new Option(tr('手動で指定|Choose manually'),''))
 sel.value=selected?.comfy||($('comfy').value?'':'none')
 $('python').placeholder=tr('空欄なら ComfyUI から検出|Leave blank to detect from ComfyUI')
 setPythonAccess()
 const list=$('gpuChoice')
 list.replaceChildren(new Option(tr('自動（VRAM 容量を優先）|Auto (prefer more VRAM)'),'auto'),
  ...envCards.map(g=>new Option('GPU '+g.index+'  ·  '+g.name+'  ·  '+(g.total/1024).toFixed(1)+' GiB',g.uuid)),
  new Option(tr('CPU（FP8・INT8 ConvRot の変換保存）|CPU (save FP8 or INT8 ConvRot)'),'cpu'))
 if(state.portable==='CPU')list.options[0].remove()
 const match=envCards.find(x=>String(x.index)===gpu)
 if(match)gpu=match.uuid
 const chosen=gpu||'auto'
 if(![...list.options].some(o=>o.value===chosen))list.append(new Option(tr('前回の GPU は利用できません|Previously selected GPU unavailable'),chosen))
 list.value=chosen
}
function fillEnvironment(cfg,root){
 for(const k of ['python','comfy'])$(k).value=cfg[k]||''
 $('model_root').value=root||''
 $('envLang').value=$('lang').value
 envOptions(cfg.gpu)
}
async function openEnvironment(){
 envCards=state.diagnosis?.devices||[]
 envChoices=state.choices
 fillEnvironment(state.environment,state.model_root)
 envReport=state.diagnosis
 showDiagnosis()
 $('environment').showModal()
 $('environment').scrollTop=0
 const cards=await api('devices')
 if($('environment').open&&!probing){envCards=cards;envOptions($('gpuChoice').value)}
}
function showDiagnosis(){
 const d=envReport
 $('diag').hidden=!d
 $('intro').hidden=!!d
 $('envLater').classList.toggle('mainButton',!!d?.python);$('checkEnv').classList.toggle('mainButton',!d?.python)
 put('envLater',tr(!d?.python?'あとで設定|Set up later':'完了|Done'))
 put('checkEnv',tr(d?'再診断して保存|Check and save again':'診断して保存|Check and save'))
 put('envStatus','')
 if(!d)return
 const rows=$('diagRows')
 rows.replaceChildren()
 const item=(key,ok,info)=>{
  const row=metric(key,info||(ok?tr('利用可能|Available'):tr('利用不可|Unavailable')))
  row.classList.add(ok?'ok':'missing');rows.append(row)
 }
 if(d.cached)item(tr('ライブラリ|Libraries'),true,tr('前回の診断結果|Last successful check'))
 item('Python / PyTorch',d.python,d.python?d.versions.python+' / '+d.versions.torch:null)
 if(!d.config.comfy)item(tr('内蔵エンジン|Built-in engine'),d.native,d.native?tr('ComfyUI 未使用|No ComfyUI'):null)
 else item('ComfyUI · MOSS-Image',d.features.moss,d.versions.comfy)
 item(tr('変換形式|Formats'),Object.values(d.formats).some(Boolean),Object.keys(d.formats).filter(k=>d.formats[k]).map(names).join(' · '))
 put('diagLog',[...Object.entries(d.versions).map(([k,v])=>k+'   '+(v||'—')),...d.errors].join('\n'))
 if(!d.python)put('envStatus',tr('Python 3.10 以上、PyTorch、safetensors が必要です。|Select Python 3.10+ with PyTorch and safetensors.'))
 else if(d.low_memory)put('envStatus',tr('校正に必要な空き VRAM は最低 '+d.minimum+' MiB です。FP8・INT8 ConvRot の変換保存を選んでください。|Calibration needs at least '+d.minimum+' MiB free VRAM. Choose FP8 or INT8 ConvRot export.'))
 else if(!d.config.comfy)put('envStatus',tr(d.formats.hq?'内蔵エンジンで標準プロンプトを使えます。Qwen の指定は不要です。|Built-in prompts are ready. No Qwen file required.':'利用可能な形式を表示しています。HQ 系には CUDA、対応 GPU と comfy-kitchen が必要です。|Available formats shown. HQ modes need CUDA, a compatible GPU and comfy-kitchen.'))
 else if(!d.features.moss)put('envStatus',tr('設定を保存しました。校正には MOSS 対応の ComfyUI が必要です。|Saved. Calibration needs ComfyUI with MOSS support.'))
 else if(!d.cuda)put('envStatus',tr('設定を保存しました。校正には CUDA と NVIDIA GPU が必要です。|Saved. Calibration requires CUDA and an NVIDIA GPU.'))
 else put('envStatus',tr('診断が完了し、設定を保存しました。|Settings checked and saved.'))
}

function updateSources(){
 for(const k of ['te']){
  const id=k+'Catalog'
  if(!$(id)){
   const select=el('select','', 'mini')
   select.id=id;$(k+'Row').append(select)
  }
  const label=tr('検出したファイルから選択|Choose a detected file')
  selectList(id,state.suggestions[k],label,p=>usePath(k,p))
  title($(id),label)
 }
 recent()
}
function availability(){
 const d=state.diagnosis
 $('setupNotice').hidden=!!d?.python&&!probing
 put('setupNotice',tr(probing?'実行環境を確認中…|Checking environment…':'実行環境を設定する|Set up environment'))
 for(const k in kinds){
  const input=$(k)
  const limited=!!d?.python&&!d.formats[k]
  input.disabled=limited&&!input.checked
  const label=input.closest('label')
  label.classList.toggle('unavailable',limited)
  const desc=label.querySelector('small')
  const reason=k==='fp8'?'PyTorch を確認してください|Check PyTorch':
   k==='int8'?'comfy-kitchen を確認してください|Check comfy-kitchen':
   !d?.config.comfy&&!d?.native?'同梱データと comfy-kitchen を確認|Check bundled data and comfy-kitchen':
   d?.config.comfy&&!d.features.moss?'MOSS 対応の ComfyUI が必要です|Requires MOSS support':
   !d?.cuda?'CUDA が必要です|Requires CUDA':
   d?.low_memory?'VRAM 容量が不足しています|Insufficient VRAM':
   d?.native&&!d.formats.hq?'BF16 対応の NVIDIA GPU が必要です|Requires a BF16-capable NVIDIA GPU':
   d?.native?'comfy-kitchen を確認|Check comfy-kitchen':'ComfyUI と comfy-kitchen を確認|Check ComfyUI and comfy-kitchen'
  desc.textContent=tr(limited?reason:kinds[k][1])
 }
}
// A portable folder may contain selections from a different computer.
function restoreFormats(formats){
 const modes=selected()
 if(!modes.some(k=>!formats[k]))return
 const keep=modes.filter(k=>formats[k])
 const fallback=['int8','fp8'].find(k=>formats[k])
 if(!keep.length&&!fallback)return
 for(const k of modes)$(k).checked=!!formats[k]
 if(!keep.length)$(fallback).checked=true
}
async function checkEnvironment(saved){
 if(probing)return
 probing=true
 const before=state.suggestions,first=state.firstSetup
 const args={saved,gpu:$('gpuChoice').value}
 for(const k of ['comfy','python','model_root'])args[k]=$(k).value
 const disabled=all('#environment input,#environment select,#environment button').filter(x=>!['closeEnv','envLater','envLang'].includes(x.id))
 disabled.forEach(x=>x.disabled=true)
 $('environment').setAttribute('aria-busy','true')
 put('envStatus',tr('Python とパッケージを確認しています…|Checking Python and packages…'))
 $('diag').hidden=true
 availability()
 try{
  const result=await api('environment',args)
  for(const k of ['environment','model_root','firstSetup','choices','models','suggestions','diagnosis','available'])state[k]=result[k]
  envReport=result.diagnosis;envCards=envReport.devices
  if(envReport.python){
   const current=$('te').value,encoders=result.suggestions.te
   if(encoders.length&&(!current||(!saved&&current===before.te[0]&&!encoders.includes(current))))$('te').value=encoders[0]
   if(first||!saved||state.portable)restoreFormats(envReport.formats)
  }
  fillEnvironment(result.environment,args.model_root||result.model_root)
  updateSources();showDiagnosis();drawGpu(last.gpu)
  if($('environment').open)requestAnimationFrame(()=>{$('environment').scrollTop=$('environment').scrollHeight})
 }catch(e){
  put('envStatus',msg(e))
  if(!$('environment').open)alertUser(e)
 }finally{
  probing=false;disabled.forEach(x=>x.disabled=false)
  $('environment').removeAttribute('aria-busy')
  refresh()
 }
}
async function identifyModel(){
 if(!inspector?.request?.path)return
 const cur=inspector
 cur.loading=true
 drawIdentity()
 try{cur.proof=await api('identify',cur.request)}
 finally{cur.loading=false;if(cur===inspector)drawIdentity()}
}
function drawIdentity(){
 const {request,data,proof,loading}=inspector
 $('identify').hidden=!request.path||!!proof
 $('identify').disabled=!!loading
 $('proofBar').hidden=!request.path&&!data.source_sha256&&!proof&&!data.origin
 put('identify',tr(loading?'ファイル全体を照合中…|Checking the full file…':'モデルを識別|Identify model'))
 const src=data.source_sha256
 const label=data.origin==='unverified'?tr('元モデル未照合|Unverified origin'):
  data.preset?names(data.preset):proof?({base:'MOSS-Image Base',sft:'MOSS-Image SFT',custom:tr('カスタム版・別バージョン|Custom or other version')})[proof.kind]:''
 put('modelClass',label)
 put('modelHash',[proof?'SHA-256   '+proof.sha256:'',src?tr('元モデルの SHA-256   |Source SHA-256   ')+src:''].filter(Boolean).join('\n'))
 $('modelHash').hidden=!$('modelHash').textContent
}
