'use strict'
const $=id=>document.getElementById(id), all=s=>Array.from(document.querySelectorAll(s))
const el=(tag,text='',cls='')=>Object.assign(document.createElement(tag),{textContent:text,className:cls})
const put=(id,text)=>$(id).textContent=text
const tr=s=>s.split('|')[$('lang').value==='ja'?0:1]??s
const fmt=n=>n.toLocaleString($('lang').value==='ja'?'ja-JP':'en-US',{maximumFractionDigits:2})
const byteText=b=>b>=1e9?(b/1e9).toFixed(2)+' GB':b>=1e6?fmt(b/1e6)+' MB':b>=1e3?fmt(b/1e3)+' kB':Math.floor(b)+' B'
const timeText=s=>s==null?'—':(s>=3600?Math.floor(s/3600)+':':'')+[Math.floor(s/60)%60,Math.floor(s)%60].map(x=>String(x).padStart(2,'0')).join(':')
const conversionTime=s=>s.conversion_seconds==null?'':tr('変換時間 |Conversion time ')+timeText(Math.round(s.conversion_seconds))
const base=p=>p.replaceAll('/','\\').split('\\').pop()
let disconnected=false,closing=false
function connectionLost(){
 if(!closing){
  disconnected=true
  $('connection').hidden=false
  $('go').disabled=true
 }
}
function request(path,data){
 return fetch('/'+path,{method:'POST',headers:{'X-Moss':document.querySelector('meta[name=session]').content,'Content-Type':'application/json'},body:JSON.stringify(data)})
}
// The desktop host accepts requests only from its own loopback page.
const desktop=document.documentElement.hasAttribute('data-desktop')?window.chrome?.webview:null
const dialogs=new Map()
let nextDialog=0
function nativePath(action,data={},file){
 const id=String(++nextDialog)
 const parts=[id,action,data.key||'',data.path||'',data.name||'']
 if(parts.some(v=>/[\r\n\0]/.test(v)))return Promise.reject(Error(tr('パスを確認してください。|Check the path.')))
 return new Promise((resolve,reject)=>{
  dialogs.set(id,{resolve,reject})
  try{
   const message=parts.join('\n')
   if(file)desktop.postMessageWithAdditionalObjects(message,[file])
   else desktop.postMessage(message)
  }catch(e){dialogs.delete(id);reject(e)}
 })
}
desktop?.addEventListener('message',e=>{
 if(e.data==='close'){
  if(!closing&&!$('quit')?.disabled)$('quit')?.click()
  return
 }
 const [id,status,path]=e.data.split('\n'),entry=dialogs.get(id)
 if(!entry)return
 dialogs.delete(id)
 if(status==='ok')entry.resolve(path)
 else entry.reject(Error(tr('開けませんでした。パスとアクセス権を確認してください。|Could not open. Check the path and permissions.')))
})
const api=async(path,data={})=>{
 if(desktop&&(path==='pick'||path==='open'))return nativePath(path,data)
 let r
 try{r=await request(path,data)}catch{
  connectionLost()
  throw Error(tr('アプリに接続できません。|Cannot connect to the app.'))
 }
 if(r.status===403)connectionLost()
 if(!r.headers.get('content-type')?.includes('application/json'))throw Error(tr('接続を確認してください。|Check the connection.'))
 const obj=await r.json();if(!r.ok)throw Error(obj.error)
 return obj
}
async function keepOpen(){
 while(!closing){
  try{
   const r=await request('presence',{})
   if(!r.ok||!r.body)return
   const reader=r.body.getReader()
   while(!(await reader.read()).done){}
  }catch{}
  if(!closing)await new Promise(resolve=>setTimeout(resolve,10000))
 }
}
const guard=fn=>(...args)=>Promise.resolve().then(()=>fn(...args)).catch(alertUser)
const btn=(text,fn,cls='')=>Object.assign(el('button',text,cls),{onclick:guard(fn)})
const metric=(name,val)=>{const r=el('div','','metric');r.append(el('span',name),el('b',val));return r}
const icon=id=>'<svg aria-hidden="true"><use href="#'+id+'"/></svg>'
const title=(node,str)=>{node.title=str;node.setAttribute('aria-label',str)}
const alertUser=e=>{put('notice',e.message||String(e));$('notice').hidden=false;$('notice').scrollIntoView({block:'nearest'})}
const phases={
 profile:'Balanced の保護層|Balanced layer protection',identify:'元モデルを照合中|Identifying source',start:'準備中|Starting',check:'入力を確認中|Checking input',wait:'GPU の空き待ち|Waiting for GPU',init:'環境を準備中|Initializing',text:'プロンプトを処理中|Encoding prompts',load:'モデルを読み込み中|Loading model',analyze:'層の構成を記録中|Recording layers',cal:'キャリブレーション中|Calibrating',rank:'感度を測定中|Measuring sensitivity',quant:'量子化中|Quantizing',save:'保存中|Saving',cleanup:'一時モデルを削除中|Removing temporary models',error:'失敗|Failed',cancelled:'中止しました|Cancelled',done:'完了|Complete',running:'実行中|Running',unknown:'未完了|Incomplete'}
const kinds={
 hq:['INT8 HQ','全168投影を INT8・GPTQ 補正|168 INT8 projections · GPTQ'],
 quality:['INT8 Quality','出力投影42層を BF16 で保持|Keep 42 attention outputs in BF16'],
 int8:['INT8 ConvRot','行単位スケール・最近傍丸め|Per-row scaling · nearest rounding'],
 fp8:['FP8','E4M3・テンソル単位スケール|E4M3 · per-tensor scaling'],
 balanced:['W6A8 Balanced','6bit と INT8 を併用、12層を保護|6-bit and INT8, protect 12 layers'],
 compact:['W4A8 Compact','4bit・6bit・INT8 で軽量化|4, 6 and 8 bits for smaller files']
}
const profileLabel=p=>({base:'Base',sft:'SFT',auto:tr('自動|Auto'),sensitivity:tr('感度測定|Sensitivity')})[p]
const names=k=>kinds[k]?.[0]||({bf16:'BF16',ctq:'ctq INT8'})[k]||k
const fields={source:'入力モデル|Input model',dest:'保存先|Destination',te:'テキストエンコーダー|Text encoder',analysisPath:'分析するモデルのパス|Model path'}
const nums={calsize:'解像度|Resolution',calsteps:'ステップ|Steps',rows:'抽出行数|Rows',cfg:'CFG',seed:'シード|Seed'}
const reportURL=id=>'/runs/'+id+'/report.html?lang='+$('lang').value+'&theme='+theme
let state,theme,view='convert',sequence=0,pending=false,last={},plans,progressTimer,inspector,chosen=0,hiddenJob='',historyItems=[],alertVersion=0
const selected=()=>Object.keys(kinds).filter(k=>$(k).checked)
const savePrefs=data=>api('prefs',data)
let editedNames={}
function nameFields(c){
 const box=$('prefix'),key=JSON.stringify([c.source,c.modes,c.lang])
 if(box.dataset.key===key)return
 box.dataset.key=key
 box.replaceChildren()
 const source=base(c.source).replace(/\.safetensors$/i,'')
 const stem=source.replace(/[-_]bf16(?=[_-]|$)/gi,'').replace(/[-_]+$/,'')||source
 c.modes.forEach((k,i)=>{
  const label=el('label',tr('保存名|File name')+(c.modes.length>1?' · '+names(k):''))
  const row=el('div','','path'),input=el('input')
  input.id=i?'name-'+k:'name';label.htmlFor=input.id
  input.autocomplete='off';input.dataset.mode=k
  input.spellcheck=false
  const suggested=stem?stem+'-'+state.suffixes[k]:''
  input.value=editedNames[k]??suggested
  input.oninput=()=>{editedNames[k]=input.value}
  input.onblur=()=>{
   if(!input.value.trim()){delete editedNames[k];input.value=suggested}
  }
  const auto=btn(tr('自動命名|Auto name'),()=>{
   delete editedNames[k];input.value=suggested
   refresh();input.focus();input.setSelectionRange(input.value.length,input.value.length)
  })
  auto.id=i?'autoName-'+k:'autoName';auto.disabled=!suggested
  title(auto,auto.textContent+' · '+names(k))
  row.append(input,auto);box.append(label,row)
 })
}
function read(){
 const c={lang:$('lang').value,theme,modes:selected(),balanced_profile:document.querySelector('input[name=balanced_profile]:checked').value}
 c.output_names=Object.fromEntries(c.modes.filter(k=>editedNames[k]?.trim()).map(k=>[k,editedNames[k].trim()]))
 for(const k in fields)if(k!=='analysisPath')c[k]=$(k).value.trim().replace(/^"|"$/g,'').replaceAll('/','\\')
 for(const k in nums)c[k]=$(k).valueAsNumber
 c.cal=$('cal').value.split(/\r?\n/).map(s=>s.trim()).filter(Boolean)
 return c
}
function apply(c){
 for(const k of Object.keys(fields).concat(Object.keys(nums)))if(k in c)$(k).value=c[k]??''
 if(c.cal)$('cal').value=c.cal.join('\n')
 if(c.modes)for(const k in kinds)$(k).checked=c.modes.includes(k)
 const options=all('input[name=balanced_profile]')
 const choice=options.find(x=>x.value===c.balanced_profile)||options[0]
 choice.checked=true
 refresh()
}
function chooseSource(path){
 $('source').value=path;editedNames={};$('prefix').removeAttribute('data-key');$('sourceField').hidden=true
 refresh()
}
function selectList(id,items,def,fn){
 const sel=$(id);sel.replaceChildren(new Option(tr(def),''))
 for(const path of items){const opt=new Option(base(path)||path,path);opt.title=path;sel.append(opt)}
 sel.hidden=!items.length
 sel.onchange=()=>{if(sel.value)fn(sel.value);sel.value=''}
}
let destinationSave=Promise.resolve()
function rememberDestination(){
 const dest=read().dest
 if(!dest)return
 destinationSave=destinationSave.then(async()=>{
  const folders=await api('destination',{dest})
  if(folders){state.destinations=folders;recent()}
 }).catch(alertUser)
}
function setDestination(path){
 $('dest').value=path
 rememberDestination()
 refresh()
}
function recent(){
 selectList('recent',[...new Set([...state.recent,...state.models])],'履歴と検出モデル|Recent and detected',chooseSource)
 selectList('recentDests',state.destinations,'最近の保存先|Recent folders',setDestination)
}
async function pick(key,name=''){
 const v=await api('pick',{key,path:$(key).value||$('source').value,name})
 if(v)await usePath(key,v.replaceAll('/','\\'))
}
async function usePath(k,path){
 if(k==='source')chooseSource(path)
 else if(k==='dest')setDestination(path)
 else if(k==='analysisPath')await analyzeFile(path)
 else{$(k).value=path;refresh()}
}
function drops(id,key){
 const node=$(id)
 node.ondragover=e=>{e.preventDefault();node.classList.add('drag')}
 node.ondragleave=()=>node.classList.remove('drag')
 node.ondrop=e=>{
  e.preventDefault();node.classList.remove('drag')
  const f=e.dataTransfer.files[0],text=e.dataTransfer.getData('text/plain').trim().replace(/^"|"$/g,'')
  guard(async()=>{
   if(!f&&text)return usePath(key,text)
   if(!f||!f.name.toLowerCase().endsWith('.safetensors'))throw Error(tr('safetensors ファイルを選択してください。|Choose a safetensors file.'))
   if(desktop?.postMessageWithAdditionalObjects){
    // A virtual file dragged from an archive may have no filesystem path.
    const full=await nativePath('drop',{key},f).catch(()=>'')
    if(full)return usePath(key,full)
    return pick(key,f.name)
   }
   const buf=await crypto.subtle.digest('SHA-256',await f.slice(0,65536).arrayBuffer())
   const digest=Array.from(new Uint8Array(buf),x=>x.toString(16).padStart(2,'0')).join('')
   const path=await api('locate',{source:$('source').value,analysisPath:$('analysisPath').value,dest:$('dest').value,name:f.name,size:f.size,modified:f.lastModified,digest})
   if(path)return usePath(key,path)
   const chosen=await api('pick',{key,path:$(key).value||state.model_root||$('source').value,name:f.name})
   if(chosen)return usePath(key,chosen.replaceAll('/','\\'))
   alertUser(tr('場所を特定できませんでした。「参照」で選ぶか、歯車の「モデルフォルダー」に保存場所を指定してください。|Use Browse to select the file or set its folder under Environment → Models folder.'))
  })()
 }
}
function setupFields(){
 for(const [k,s] of Object.entries(fields)){
  if(k==='source')continue
  if(!['dest','analysisPath'].includes(k)){const l=el('label');l.htmlFor=k;l.dataset.t=s;$(k+'Row').append(l)}
  const wrap=el('div','','path'),inp=el('input');inp.id=k;inp.autocomplete='off';wrap.append(inp)
  const b=btn('',()=>k==='analysisPath'?analyzeFile(inp.value):pick(k));b.dataset.t=k==='analysisPath'?'分析|Analyze':'参照…|Browse…';wrap.append(b)
  $(k+'Row').append(wrap)
 }
 for(const [k,[name,desc]] of Object.entries(kinds)){
  const l=el('label','','option'),box=el('input'),div=el('div'),row=el('div','','row'),sub=el('small')
  box.type='checkbox';box.id=k;sub.dataset.t=desc
  row.append(el('b',name),el('span',state.sizes[k].toFixed(2)+' GB','size'));div.append(row,sub);l.append(box,div);$('formats').append(l)
 }
 for(const [k,s] of Object.entries(nums)){
  const l=el('label'),a=el('span'),inp=el('input');a.dataset.t=s;inp.id=k;inp.type='number';inp.step=k.includes('size')?16:k==='cfg'?'any':1;inp.min=k==='seed'||k==='cfg'?0:inp.step;l.append(a,inp);$('calGrid').append(l)
 }
 for(const k of ['cal']){
  const l=el('label'),ta=el('textarea');l.htmlFor=k;l.dataset.t='プロンプト（1行に1件）|Prompts (one per line)';ta.id=k;ta.rows=5;$(k+'Text').append(l,ta)
 }
 $('resetCal').onclick=()=>{$('cal').value=state.standardPrompts.join('\n');refresh()}
 $('dest').onchange=rememberDestination
 const home=btn('',()=>setDestination(state.defaultDest),'plain')
 home.dataset.t='既定の保存先|Default folder'
 const same=btn('',()=>{
  const source=read().source
  if(source.includes('\\'))setDestination(source.slice(0,source.lastIndexOf('\\')+1))
 },'plain')
 same.dataset.t='入力と同じ場所|Source folder'
 const sel=el('select','','mini');sel.id='recentDests';sel.dataset.label='保存先の履歴|Recent folders'
 $('destHints').append(home,same,sel)
 updateSources()
 drops('sourceDrop','source');drops('analysisDrop','analysisPath')
}
function colors(){
 document.documentElement.dataset.theme=theme
 $('theme').innerHTML=icon(theme==='dark'?'sun':'moon')
 title($('theme'),theme==='dark'?tr('ライトに変更|Switch to light mode'):tr('ダークに変更|Switch to dark mode'))
}
function localize(){
 document.documentElement.lang=$('lang').value
 for(const x of all('[data-t]'))x.textContent=tr(x.dataset.t)
 for(const x of all('[data-label]'))title(x,tr(x.dataset.label))
 for(const k in fields)$(k).setAttribute('aria-label',tr(fields[k]))
 $('presetName').placeholder=tr('設定名|Preset name')
 title($('presetName'),$('presetName').placeholder)
 $('envLang').value=$('lang').value
 if($('environment').open){envOptions($('gpuChoice').value);if(!probing)showDiagnosis()}
 colors();updateSources();refresh();drawProgress(last);presetList()
 if(view==='history')drawHistory()
 if(inspector)drawMap()
}
function goPage(page,loadSelected=true){
 view=page;$('notice').hidden=true
 for(const x of all('.page'))x.hidden=x.id!==view
 for(const x of all('nav button'))x.setAttribute('aria-pressed',String(x.dataset.page===view))
 if(view==='history')loadHistory()
 if(view==='analysis'&&loadSelected&&!inspector&&read().source)guard(()=>analyzeFile(read().source))()
 drawProgress(last);window.scrollTo(0,0)
}
function refresh(){
 const c=read(),ticket=++sequence
 nameFields(c)
 availability()
 plans=null;$('go').disabled=true;$('notice').hidden=true;$('warning').hidden=true
 $('outputStatus').hidden=$('recheck').hidden=true
 for(const k in fields)$(k).title=$(k).value
 put('sourceName',base(c.source)||tr('モデルをドロップ|Drop a model here'))
 if(!c.source)put('facts',tr('BF16 の safetensors をドロップできます|Drop a BF16 safetensors file'))
 put('toggleSource',$('sourceField').hidden?tr('ファイルの場所を表示|Show file path'):tr('場所を隠す|Hide file path'))
 put('destLabel',tr('保存先|Destination'))
 const needsCal=c.modes.some(k=>!['fp8','int8'].includes(k))
 $('calOptions').hidden=!needsCal
 $('calHint').hidden=!c.modes.length
 const native=state.environment.comfy==='' && !!state.standardPrompts
 $('teRow').hidden=native
 $('cal').readOnly=native
 $('resetCal').hidden=!native||JSON.stringify(c.cal)===JSON.stringify(state.standardPrompts)
 put('calHint',tr(needsCal&&native?'キャリブレーションあり · 内蔵プロンプトを使用|Calibration uses built-in prompts':needsCal?'キャリブレーションあり · ComfyUI と Qwen3.5-9B|Calibration uses ComfyUI and Qwen3.5-9B':'キャリブレーションなし|No calibration required'))
 put('calInfo',tr(needsCal&&native?'キャリブレーションあり · 内蔵の標準プロンプトを使用します。独自の文章を使う場合は実行環境で ComfyUI を選択してください。|Calibration uses built-in prompts. Select ComfyUI in Environment to use custom prompts.':needsCal?'キャリブレーションあり · ComfyUI と Qwen3.5-9B を使用します。画像や VAE は不要です。|Calibration uses ComfyUI and Qwen3.5-9B. No images or VAE needed.':'キャリブレーションなし · ComfyUI やテキストエンコーダーは不要です。|No calibration, ComfyUI or text encoder needed.'))
 $('balancedProfile').hidden=!c.modes.includes('balanced')
 const profile=c.balanced_profile
 put('profileHint',profile==='auto'
  ?tr('公式 Base・SFT はファイルの内容で判別します。マージ版などは感度を測り、影響の大きい12層を BF16 に残します。|Official Base and SFT files are identified by content. For other models, sensitivity determines which 12 layers stay in BF16.')
  :tr('入力モデルはそのまま、'+profileLabel(profile)+' と同じ12層を BF16 に残します。感度測定は省略します。|Keep the same 12 layers as '+profileLabel(profile)+' in BF16. The input file stays selected and sensitivity testing is skipped.'))
 $('estimate').classList.add('checking')
 goLabel()
 clearTimeout(progressTimer)
 progressTimer=setTimeout(async()=>{
  try{
   if(!c.source){
    $('estimate').hidden=true
    put('warning',tr('入力モデルを選択してください。|Select an input model.'));$('warning').hidden=false
    return
   }
   const d=await api('inspect',c)
   if(ticket!==sequence)return
   put('facts','MOSS-Image · BF16 · 42 '+tr('ブロック|blocks')+' · '+fmt(d.size/1e9)+' GB · '+tr('ドロップで変更|Drop to replace'))
   summary(c,d)
   $('recheck').hidden=!Object.values(d.files).some(f=>f.exists)
   if(d.problem){
    throw Error(d.problem)
   }
   if(d.saved||d.reserved){
    const message=d.reserved?'実行中または待機中の保存先です。別の保存名か保存先を指定してください。|This output is already running or queued. Choose a different name or destination.'
     :Object.values(d.files).every(f=>f.saved)?'正常に保存しました。再変換するには保存名か保存先を変更してください。|Saved successfully. Change the file name or destination to convert again.'
     :'今回保存した形式の選択を外すか、保存名を変更してください。|Deselect the saved formats or change their file names.'
    put('outputStatus',tr(message))
    $('outputStatus').hidden=false
    return
   }
   plans=d;$('go').disabled=pending||disconnected
  }catch(e){if(ticket===sequence){
   if($('estimate').classList.contains('checking')){$('estimate').hidden=true;put('facts','')}
   put('warning',msg(e));$('warning').hidden=false
  }}
 },100)
}
function summary(c,d){
 $('estimate').classList.remove('checking')
 $('estimate').hidden=!c.modes.length
 const size=d.size/1e9
 const complete=d.saved&&Object.values(d.files).every(f=>f.saved)
 put('estimateLabel',tr(complete?'保存したモデルの容量（目安）|Saved models (estimate)':'保存するモデルの容量|Models to save'))
 put('amount',d.keep.toFixed(2)+' GB')
 const reduction=100*(1-d.keep/size)
 put('saving',reduction>0?reduction.toFixed(1)+tr('% 削減|% smaller'):'')
 const cap=document.querySelector('.capacity')
 cap.hidden=reduction<=0;cap.firstElementChild.style.width=Math.min(100,100*d.keep/size)+'%'
 $('files').replaceChildren()
 for(const [k,f] of Object.entries(d.files)){
  const item=el('div','','file'),r=el('div','','row')
  r.append(el('b',names(k)+(k==='balanced'?' · '+profileLabel(c.balanced_profile):'')),el('span',f.size.toFixed(2)+' GB'))
  item.append(r,el('small',f.name+(f.saved?tr('（今回保存）| (saved)'):f.exists?tr('（既存）| (existing)'):'')))
  $('files').append(item)
 }
 $('disk').replaceChildren(metric(tr('ドライブの空き|Available'),fmt(d.free/1e9)+' GB'))
 if(!complete)$('disk').prepend(metric(tr('必要な空き容量|Space required'),fmt(d.keep)+' GB'))
 if(d.memory)$('disk').append(metric(tr('必要な空き VRAM（目安）|Est. free VRAM needed'),fmt(d.memory/1024)+' GiB'))
 if(d.device==='cpu')$('disk').append(metric(tr('処理デバイス|Device'),'CPU'))
}
function goLabel(){
 const label=last.active||last.paused?'キューに追加|Add to queue':'変換開始|Convert'
 document.querySelector('#go span').textContent=tr(label)
}

function drawGpu(g){
 const cpu=state.environment.gpu==='cpu'
 const automatic=state.environment.gpu==='auto'&&state.diagnosis?.python&&!state.diagnosis.cuda
 if(cpu||automatic){
  put('gpuName','CPU')
  put('gpuStats',tr(cpu?'FP8・INT8 ConvRot の変換保存|FP8 and INT8 ConvRot export':'CUDA を利用できないため、FP8・INT8 ConvRot は CPU で保存できます。|CUDA unavailable. CPU export supports FP8 and INT8 ConvRot.'))
  return
 }
 if(!g){put('gpuName','GPU');put('gpuStats',tr('情報を取得中、または利用不可|Waiting for GPU information'));return}
 put('gpuName',g.name)
 const bar=p=>{const track=el('div','','track'),fill=el('div');fill.style.width=Math.min(100,p)+'%';track.append(fill);return track}
 $('gpuStats').replaceChildren(metric(tr('GPU 使用率|GPU usage'),g.percent+'%'+(g.temp==null?'':'  ·  '+g.temp+' °C')),bar(g.percent),
 metric('VRAM',(g.used/1024).toFixed(1)+' / '+(g.total/1024).toFixed(1)+' GiB'),bar(100*g.used/g.total))
}
function qualityNote(status){
 const text={reference_changed:'BF16 の基準が変わりました。結果を確認してください。|BF16 reference changed. Check the report.',
  output_changed:'同じ重みで生成結果に差があります。|Output changed with identical weights.',
  unverified:'元モデルを照合できないファイルを含みます。|Includes files of unverified origin.'}[status]
 if(text)return el('p',tr(text),'qualityNote')
}
function drawProgress(s){
 drawGpu(s.gpu)
 const device=$('device'),output=$('summary')
 if(s.active&&device.previousElementSibling===output)output.before(device)
 else if(!s.active&&device.nextElementSibling===output)output.after(device)
 const waiting=s.queue||[]
 $('queuePanel').hidden=!(waiting.length||s.paused)
 put('hold',s.paused?tr('再開|Resume'):tr('次から保留|Hold next'))
 $('queue').replaceChildren()
 for(const j of waiting){
  const r=el('div','','row'),name=el('div',j.name,'qName');name.append(el('p',j.modes.map(names).join(' · ')))
  r.append(name,btn(tr('外す|Remove'),()=>control({op:'remove',id:j.id})));$('queue').append(r)
 }
 if(s.paused)$('queue').prepend(el('p',tr('次の処理を保留しています。|Queue is on hold.')))
 $('ongoing').hidden=!s.active||view==='convert'
 $('progressPanel').hidden=!s.event||s.id===hiddenJob
 $('forceStop').hidden=!s.active||!s.cancelling
 goLabel()
 if(!s.event)return
 const [stage,i,n,detail]=s.event,caption=tr(phases[stage]||stage)
 put('ongoing',s.name+'  ·  '+caption+'   '+s.percent+'%')
 put('progressTitle',s.active?tr('進行状況|Progress'):caption)
 put('jobName',s.name)
 $('bars').hidden=!s.active;$('cancel').hidden=!s.active;$('cancel').disabled=!!s.cancelling||stage==='cleanup'
 put('cancel',s.cancelling?tr('中止処理中|Cancelling'):tr('中止|Cancel'))
 $('hideJob').hidden=s.active
 $('openSaved').hidden=s.active||stage!=='done'||detail===s.folder
 $('outcome').hidden=s.active
 if(!s.active){
  $('outcome').classList.toggle('error',stage==='error')
  put('outcome',stage==='done'?[conversionTime(s),detail].filter(Boolean).join(' · '):msg(detail))
  return
 }
 put('pct',s.percent+'%');$('overall').value=s.percent
 const calibrating=stage==='cal',save=stage==='save'&&s.save,unknown=!save&&(!i||stage==='wait')
 const current=save?save.written:calibrating?s.step:i,limit=save?save.total:calibrating?s.steps:n
 $('step').max=limit
 if(unknown)$('step').removeAttribute('value')
 else $('step').value=current
 put('phase',caption);put('units',unknown?'':current+' / '+limit+(calibrating?tr(' ステップ| steps'):stage==='quant'?tr(' 層| layers'):''))
 if(save){
  const finalizing=current>=limit
  put('phase',(finalizing?tr('保存の最終処理中|Finalizing'):caption)+(n>1?' · '+(i+1)+' / '+n:''))
  put('units',finalizing?'':Math.floor(current/limit*100)+'%')
 }
 const captionFor=names
 let sub=detail
 if(calibrating){
  sub=tr('プロンプト |Prompt ')+s.scene+' / '+s.scenes
 }else if(stage==='wait')sub=tr('空き VRAM |Waiting for ')+fmt(detail/1024)+tr(' GiB 以上を確認中| GiB of free VRAM')
 else if(stage==='profile')sub=profileLabel(detail)
 else if(stage==='cleanup'||stage==='done')sub=''
 else sub=captionFor(detail)
 put('detail',sub)
 const stats=$('liveStats')
 stats.replaceChildren()
 if(save){
  stats.append(metric(tr('書き込み済み|Written'),byteText(current)+' / '+byteText(limit)),
   metric(tr('転送速度|Write speed'),save.speed==null?tr('計測中|Measuring'):byteText(save.speed)+'/s'),
   metric(tr('このファイルの残り時間（目安）|File ETA'),timeText(save.eta)))
 }
 if(s.conversion_seconds!=null)stats.append(metric(tr('変換時間|Conversion time'),timeText(Math.round(s.conversion_seconds))))
 else stats.append(metric(tr('経過時間|Elapsed'),timeText(s.elapsed)))
 if(!save)stats.append(metric(tr('全体の残り時間（目安）|Est. time left'),timeText(s.remaining)))
 if(s.rate&&calibrating)stats.append(metric(tr('校正速度|Calibration speed'),s.rate>=1?s.rate.toFixed(2)+' it/s':(1/s.rate).toFixed(2)+' s/it'),metric(tr('このプロンプトの残り時間|Current prompt ETA'),timeText(Math.round((s.steps-s.step)/s.rate))))
 $('log').replaceChildren(...s.log.map(([t,k,m])=>el('div',timeText(t)+'   '+tr(phases[k]||k)+' '+captionFor(m))))
 if(s.cancelling)put('detail',tr('停止して一時ファイルを削除します。応答がない場合は自動で強制停止します。|Stopping and removing temporary files. An unresponsive worker will be stopped automatically.'))
}
let timer=0,statusVersion=0
async function poll(){
 clearTimeout(timer)
 const version=++statusVersion
 try{
  const s=await api('status')
  if(version!==statusVersion||closing)return
  if(disconnected){disconnected=false;$('connection').hidden=true;refresh()}
  const ended=last.active&&(!s.active||last.id!==s.id)
  const changed=last.id!==s.id
  const queueChanged=(last.queue||[]).map(j=>j.id).join()!==(s.queue||[]).map(j=>j.id).join()
  if(ended&&$('notify').checked&&window.Notification?.permission==='granted'){
   try{new Notification('MOSS Image Quantizer',{body:last.name+' · '+(changed?tr('処理終了|Job finished'):tr(phases[s.event[0]]||s.event[0]))})}catch{}
  }
  last=s;drawProgress(s)
  document.title=(s.active?s.percent+'% · ':'')+'MOSS Image Quantizer'
  if(ended||changed||queueChanged){if(view==='history')loadHistory();refresh()}
 }catch(e){if(!disconnected&&!closing)alertUser(e)}
 finally{if(!closing&&version===statusVersion)timer=setTimeout(poll,disconnected?4000:last.active?750:!last.gpu?650:4000)}
}
async function start(){
 await destinationSave
 if(!plans||pending||disconnected)return
 const c=read()
 pending=true;$('go').disabled=true
 try{
  const id=await api('start',c)

 hiddenJob=''
  const current=await api('init')
  state.recent=current.recent;state.destinations=current.destinations;recent()
  await poll()
  const panel=id===last.id?$('progressPanel'):$('queuePanel')
  if(innerWidth<=870)panel.scrollIntoView({block:'start'})
  else $('progressPanel').parentElement.scrollTop=0
 }finally{pending=false;refresh()}
}
async function control(params){await api('control',params);await poll()}
function presetList(){
 const list=$('presetList')
 list.replaceChildren()
 for(const [name,c] of Object.entries(state.presets)){
  const r=el('div','','row')
  r.append(el('span',name),btn(tr('適用|Apply'),()=>{apply(c);$('presets').close()}),btn(tr('削除|Delete'),async()=>{
   if(!confirm(tr('設定を削除しますか？ |Delete preset? ')+name))return
   state.presets=await savePrefs({preset:name,remove:true});presetList()
  },'plain'))
  list.append(r)
 }
}
async function savePreset(){
 const name=$('presetName').value.trim()
 if(!name||!selected().length){put('presetError',tr('形式と設定名を確認してください。|Choose a format and enter a name.'));return}
 if(state.presets[name]&&!confirm(tr('保存済みの設定を更新しますか？|Replace the saved preset?')))return
 try{
  state.presets=await savePrefs({preset:name,config:read()})
  $('presetName').value='';put('presetError','');presetList()
 }catch(e){put('presetError',e.message)}
}
async function loadHistory(){
 try{historyItems=await api('history');drawHistory()}catch(e){alertUser(e)}
}
function drawHistory(){
 const target=$('historyList');target.replaceChildren()
 if(!historyItems.length)target.append(el('p',tr('まだ実行履歴はありません。|No runs yet.')))
 for(const item of historyItems){
  const box=el('section'),d=el('div','','historyName'),buttons=el('div','','flow')
  const stat=tr(phases[item.state]||item.state)
  const mode=tr({save:'変換して保存|Convert & save',both:'変換＋比較|Save & compare',compare:'比較のみ|Compare only'}[item.action])
  d.append(el('small',item.time+' · '+stat+' · '+mode),el('h3',item.source),el('small',item.modes.map(names).join(', ')+(item.cleanup?tr(' · 一時モデル削除済み| · Temporary models removed'):'')+(item.report&&!item.images?tr(' · 数値のみ| · Metrics only'):'')))
  if(item.state==='done'&&conversionTime(item))d.append(el('small',conversionTime(item)))
  const note=qualityNote(item.quality);if(note)d.append(note)
  if(item.report){
   const a=el('a',tr('レポート ↗|Report ↗'),'button')
   a.href=reportURL(item.id);a.target='_blank';a.rel='noopener';buttons.append(a)
  }
  if(item.layers.length)buttons.append(btn(tr('層を表示|Show layers'),()=>savedAnalysis(item,item.layers.at(-1))))
  buttons.append(btn(tr('設定を再利用|Reuse settings'),async()=>{const c=await api('config',{id:item.id});apply({...c,source:$('source').value});goPage('convert')}),btn(tr('記録を開く|Open folder'),()=>api('open',{path:item.folder}),'plain'))
  box.append(d,buttons);target.append(box)
 }
}
const colorsByFormat={BF16:'#9fb9f4',FP16:'#dbb4ed',FP32:'#bbc8d7',INT8:'#69d5b5',FP8:'#c9a2ff',W6A8:'#f6c06f',W4A8:'#fa9894',W5A8:'#e69bd1',W3A8:'#eea76a',W4A4:'#ff8888'}
const symbols={BF16:'B',FP16:'H',FP32:'F',INT8:'8',FP8:'F8',W6A8:'6',W4A8:'4',W5A8:'5',W3A8:'3',W4A4:'A'}
async function inspectModel(request,item){
 const id=++alertVersion
 $('mapPanel').hidden=true;$('notice').hidden=true;$('analysisOptions').replaceChildren()
 inspector=null
 try{
  const data=await api('analyze',request)
  if(id!==alertVersion)return
  inspector={data,request,item,proof:data.identity};chosen=0;drawMap()
 }catch(e){if(id===alertVersion)alertUser(e)}
}
async function savedAnalysis(item,mode){
 if(view!=='analysis')goPage('analysis',false)
 $('analysisPath').value=$('analysisPath').title=''
 await inspectModel({id:item.id,mode},item)
}
async function analyzeFile(path){
 $('analysisPath').value=path.trim().replace(/^"|"$/g,'')
 $('analysisPath').title=$('analysisPath').value
 await inspectModel({path:$('analysisPath').value})
}
function layerCaption(l){return 'layers.'+l.index+'.proj.'+l.kind+' · '+l.format+' · '+fmt(l.bytes/1e6)+' MB'}
function showCell(j){
 const l=inspector.data.layers[j],data=$('inspector'),list=el('div','','flow')
 const fields=[
  [tr('精度|Precision'),l.format],[tr('使用容量|Size'),fmt(l.bytes/1e6)+' MB'],['ConvRot',l.rotation??'—'],[tr('グループ|Group size'),l.group??'—'],
  [tr('感度|Sensitivity'),l.score==null?tr('未測定|Not measured'):l.score.toExponential(4)]
 ]
 for(const [k,v] of fields){const entry=el('small',k);entry.append(el('b',v));list.append(entry)}
 data.replaceChildren(el('strong','layers.'+l.index+'.proj.'+l.kind+'.weight'),list)
}
function selectCell(j,focus){
 const cells=all('#matrix .cell')
 cells[chosen]?.classList.remove('chosen')
 if(cells[chosen])cells[chosen].tabIndex=-1
 chosen=j;cells[j].classList.add('chosen');cells[j].tabIndex=0
 if(focus)cells[j].focus()
 showCell(j)
}
function drawMap(){
 const {data:d,request,item}=inspector
 drawIdentity()
 $('mapPanel').hidden=false;put('mapTitle',d.name);put('mapSize',fmt(d.size/1e9)+' GB')
 put('mapSub',(item?item.time+tr(' の記録 · | · Saved record · '):'')+tr('42ブロック × 4種類 · 168層|42 blocks × 4 projections · 168 layers'))
 const options=$('analysisOptions');options.replaceChildren()
 if(item)for(const m of item.layers){
  const a=btn(item.external&&m==='ctq'?tr('外部 INT8|External INT8'):names(m),()=>savedAnalysis(item,m));a.disabled=m===request.mode;options.append(a)
 }
 const legend=$('legend');legend.replaceChildren()
 for(const [k,v] of Object.entries(d.counts)){
  const tag=el('span','','legend'),color=el('i')
  color.style.background=colorsByFormat[k]||'#9b9b9b'
  tag.append(color,el('span',k+'  '+v+tr('層| layers')));legend.append(tag)
 }
 const grid=$('matrix');grid.replaceChildren(el('small',tr('ブロック|Block')))
 for(let i=0;i<42;i++)grid.append(el('small',i))
 d.layers.forEach((l,j)=>{
  if(l.index===0)grid.append(el('b',l.kind))
  const a=btn(symbols[l.format]||'?',()=>selectCell(j,false),'cell')
  a.tabIndex=-1;title(a,layerCaption(l));a.style.setProperty('--block',colorsByFormat[l.format]||'#99a6b6')
  a.onmouseenter=()=>showCell(j);a.onmouseleave=()=>showCell(chosen)
  a.onkeydown=e=>{
   const delta={ArrowUp:-42,ArrowDown:42,ArrowLeft:-1,ArrowRight:1}[e.key]
   if(!delta)return
   e.preventDefault()
   if(j+delta>=0&&j+delta<168)selectCell(j+delta,true)
  }
  grid.append(a)
 })
 selectCell(chosen,false)
 put('mapNote',tr('セルを選択して詳細を確認できます。感度は自動選択を実行したときの記録にだけ表示します。|Select a cell for details. Sensitivity is available only for runs with automatic selection.'))
}

async function setup(){
 $('retry').onclick=()=>state?poll():location.reload()
 for(const x of all('#connection [data-t]'))x.textContent=tr(x.dataset.t)
 state=await api('init')
 if(state.portable){
  document.title+=' Portable'
  document.querySelector('.brand h1').append(el('small','Portable'))
 }
 keepOpen()
 theme=state.config.theme==='light'?'light':'dark'
 $('lang').value=state.config.lang
 // Older versions saved a shared prefix. Restore it as editable per-format names.
 const prefix=state.config.name?.trim()
 if(prefix)for(const k in kinds)editedNames[k]=prefix+'-'+state.suffixes[k]
 Object.assign(editedNames,state.config.output_names)
 configurePaths();setupFields();apply(state.config)
 if(state.portable&&state.diagnosis?.python)restoreFormats(state.diagnosis.formats)
 $('notify').checked=!!state.notify
 $('notify').onchange=guard(async()=>{
  if($('notify').checked&&(!window.Notification||await Notification.requestPermission()!=='granted')){
   $('notify').checked=false
   alertUser(tr('ブラウザーの通知が許可されていません。|Browser notifications are unavailable.'))
  }
  await savePrefs({notify:$('notify').checked})
 })
 $('theme').onclick=guard(async()=>{
  theme=theme==='dark'?'light':'dark';colors();drawProgress(last)
  if(view==='history')drawHistory()
  await savePrefs({theme})
 })
 $('lang').onchange=guard(async()=>{localize();await savePrefs({lang:$('lang').value})})
 for(const b of all('[data-page]'))b.onclick=()=>goPage(b.dataset.page)
 document.querySelector('.inputs').oninput=e=>{
  if(e.target.id==='source'){editedNames={};$('prefix').removeAttribute('data-key')}
  refresh()
 }
 $('pickSource').onclick=guard(()=>pick('source'))
 $('toggleSource').onclick=()=>{$('sourceField').hidden=!$('sourceField').hidden;if(!$('sourceField').hidden)$('source').focus();refresh()}
 $('openDest').onclick=guard(()=>api('open',{path:$('dest').value}))
 $('go').onclick=guard(start)
 $('recheck').onclick=refresh
 window.addEventListener('focus',()=>{if(!$('recheck').hidden)refresh()})
 $('forceStop').onclick=guard(()=>control({op:'force',id:last.id}))
 $('cancel').onclick=guard(()=>control({op:'cancel',id:last.id}))
 $('hold').onclick=guard(()=>control({op:'hold',paused:!last.paused}))
 $('hideJob').onclick=()=>{hiddenJob=last.id;drawProgress(last)}
 $('record').onclick=guard(()=>api('open',{path:last.folder}))
 $('openSaved').onclick=guard(()=>api('open',{path:last.event[3]}))
 $('ongoing').onclick=()=>{goPage('convert');$('progressPanel').scrollIntoView({block:'start'})}
 $('quit').onclick=guard(async()=>{
  $('quit').disabled=true
  try{
   if(desktop)last=await api('status')
   const queue=(last.queue||[]).map(j=>j.id)
   const stop=!!(last.active||queue.length)
   if(stop&&!confirm(tr('変換を強制停止し、待機中のジョブをすべて取り消して終了しますか？ 保存済みのファイルは残ります。|Stop the worker, discard all queued jobs and exit? Completed files will be kept.')))return
   await destinationSave
   await api('quit',{stop,id:last.id,queue})
   closing=true;clearTimeout(timer)
   // Startup probes may still be completing when the window closes.
   document.body.inert=true
   if(!desktop){
    for(const child of document.body.children)child.hidden=true
    document.body.append(el('p',tr('終了しました。このタブを閉じてください。|You can close this tab now.')))
   }
  }finally{
   if(!closing){
    $('quit').disabled=false
    if(!disconnected)desktop?.postMessage('0\nstay')
   }
  }
 })
 desktop?.postMessage('0\nready')
 $('calOptions').onclick=()=>$('calDialog').showModal()
 $('closeCal').onclick=()=>$('calDialog').close()
 $('presetBtn').onclick=()=>{$('presets').showModal();$('presetName').focus()}
 $('closePreset').onclick=()=>$('presets').close()
 $('savePreset').onclick=guard(savePreset)
 $('pickAnalysis').onclick=guard(()=>pick('analysisPath'))
 $('analysisPath').onkeydown=e=>{if(e.key==='Enter')guard(()=>analyzeFile(e.target.value))()}
 $('currentModel').onclick=guard(()=>analyzeFile(read().source))
 $('reload').onclick=loadHistory
 localize()
 if(state.firstSetup)guard(openEnvironment)()
 else if(!state.diagnosis)checkEnvironment(true)
 await poll()
}
guard(setup)()
