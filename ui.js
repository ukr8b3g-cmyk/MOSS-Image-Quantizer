'use strict'
const $=id=>document.getElementById(id), all=s=>Array.from(document.querySelectorAll(s))
const el=(tag,text='',cls='')=>Object.assign(document.createElement(tag),{textContent:text,className:cls})
const put=(id,text)=>$(id).textContent=text
const tr=s=>s.split('|')[$('lang').value==='ja'?0:1]??s
const fmt=n=>n.toLocaleString($('lang').value==='ja'?'ja-JP':'en-US',{maximumFractionDigits:2})
const timeText=s=>s==null?'—':(s>=3600?Math.floor(s/3600)+':':'')+[Math.floor(s/60)%60,Math.floor(s)%60].map(x=>String(x).padStart(2,'0')).join(':')
const base=p=>p.replaceAll('/','\\').split('\\').pop()
const api=async(path,data={})=>{
 const r=await fetch('/'+path,{method:'POST',headers:{'X-Moss':document.querySelector('meta[name=session]').content,'Content-Type':'application/json'},body:JSON.stringify(data)})
 if(!r.headers.get('content-type')?.includes('application/json'))throw Error(tr('接続を確認してください。|Check the connection.'))
 const obj=await r.json();if(!r.ok)throw Error(obj.error)
 return obj
}
const guard=fn=>(...args)=>Promise.resolve().then(()=>fn(...args)).catch(alertUser)
const btn=(text,fn,cls='')=>Object.assign(el('button',text,cls),{onclick:guard(fn)})
const metric=(name,val)=>{const r=el('div','','metric');r.append(el('span',name),el('b',val));return r}
const icon=id=>'<svg aria-hidden="true"><use href="#'+id+'"/></svg>'
const title=(node,str)=>{node.title=str;node.setAttribute('aria-label',str)}
const alertUser=e=>{put('notice',e.message||String(e));$('notice').hidden=false;$('notice').scrollIntoView({block:'nearest'})}
const phases={
 identify:'元モデルを照合中|Identifying source',hash:'テンソルを照合中|Checking tensors',start:'準備中|Starting',check:'入力を確認中|Checking input',ctq:'ctq 版を作成中|Creating ctq reference',wait:'GPU の空き待ち|Waiting for GPU',init:'環境を準備中|Initializing',text:'プロンプトを処理中|Encoding prompts',load:'モデルを読み込み中|Loading model',warm:'ウォームアップ|Warm-up',sample:'画像を生成中|Generating image',decode:'画像を評価中|Evaluating images',analyze:'層の構成を記録中|Recording layers',cal:'入力を収集中|Calibrating',rank:'感度を測定中|Measuring sensitivity',quant:'量子化中|Quantizing',save:'保存中|Saving',cleanup:'一時モデルを削除中|Removing temporary models',error:'失敗|Failed',cancelled:'中止しました|Cancelled',done:'完了|Complete',running:'実行中|Running',unknown:'未完了|Incomplete'}
const kinds={
 hq:['INT8 HQ','GPTQ で誤差を補正|GPTQ error compensation'],
 quality:['INT8 Quality','出力投影42層を BF16 で保持|Keep 42 attention outputs in BF16'],
 int8:['INT8','ConvRot・行単位スケール|ConvRot · per-row scaling'],
 fp8:['FP8','E4M3・テンソル単位スケール|E4M3 · per-tensor scaling'],
 balanced:['W6A8 Balanced','6bit と INT8 を併用、12層を保護|6-bit and INT8, protect 12 layers'],
 compact:['W4A8 Compact','4bit・6bit・INT8 で軽量化|4, 6 and 8 bits for smaller files']
}
const names=k=>kinds[k]?.[0]||({bf16:'BF16',ctq:'ctq INT8'})[k]||k
const fields={source:'入力モデル|Input model',dest:'保存先|Destination',te:'テキストエンコーダー|Text encoder',vae:'VAE',baseline:'比較用 INT8（空欄なら ctq で作成）|INT8 reference (blank to build with ctq)',analysisPath:'分析するモデルのパス|Model path'}
const nums={calsize:'解像度|Resolution',calsteps:'ステップ|Steps',rows:'抽出行数|Rows',size:'解像度|Resolution',steps:'ステップ|Steps',cfg:'CFG',seed:'シード|Seed'}
const reportURL=id=>'/runs/'+id+'/report.html?lang='+$('lang').value+'&theme='+theme
let state,theme,action,view='convert',sequence=0,pending=false,last={},plans,progressTimer,inspector,chosen=0,hiddenJob='',historyItems=[],alertVersion=0
const selected=()=>Object.keys(kinds).filter(k=>$(k).checked)
const savePrefs=data=>api('prefs',data)
function read(){
 const c={lang:$('lang').value,theme,action,compare:action!=='save',name:$('name').value.trim(),modes:selected(),images:$('images').value==='yes',reuse:$('reuse').checked,auto:$('auto').checked}
 for(const k in fields)if(k!=='analysisPath')c[k]=$(k).value.trim().replace(/^"|"$/g,'').replaceAll('/','\\')
 for(const k in nums)c[k]=$(k).valueAsNumber
 for(const k of ['cal','tests'])c[k]=$(k).value.split(/\r?\n/).map(s=>s.trim()).filter(Boolean)
 if(action==='compare'&&!c.reuse)c.name=''
 c.include_ctq=$('includeCtq').checked
 if(!c.include_ctq)c.baseline=''
 c.ctq_device=$('ctqDevice').value
 c.ctq_seed=$('ctqSeed').valueAsNumber;c.repeats=Number($('repeats').value)
 c.allow_unverified=$('allowUnverified').checked
 c.deterministic=$('deterministic').checked
 return c
}
function apply(c){
 $('allowUnverified').checked=false
 action=c.action||action
 for(const k of Object.keys(fields).concat(Object.keys(nums),['name']))if(k in c)$(k).value=c[k]??''
 for(const k of ['cal','tests'])if(k in c)$(k).value=c[k].join('\n')
 if(c.modes)for(const k in kinds)$(k).checked=c.modes.includes(k)
 for(const k of ['auto','reuse','deterministic'])if(k in c)$(k).checked=c[k]
 if('images' in c)$('images').value=c.images?'yes':'no'
 if('include_ctq' in c)$('includeCtq').checked=c.include_ctq
 if('ctq_seed' in c)$('ctqSeed').value=c.ctq_seed
 if('repeats' in c)$('repeats').value=c.repeats
 if('ctq_device' in c)$('ctqDevice').value=c.ctq_device
 refresh()
}
function chooseSource(path){
 $('allowUnverified').checked=false;$('source').value=path;$('name').value='';$('baseline').value='';$('sourceField').hidden=true
 refresh()
}
function selectList(id,items,def,fn){
 const sel=$(id);sel.replaceChildren(new Option(tr(def),''))
 for(const path of items){const opt=new Option(base(path)||path,path);opt.title=path;sel.append(opt)}
 sel.hidden=!items.length
 sel.onchange=()=>{if(sel.value)fn(sel.value);sel.value=''}
}
function recent(){
 selectList('recent',[...new Set([...state.recent,...state.models])],'履歴と検出モデル|Recent and detected',chooseSource)
 selectList('recentDests',state.destinations,'最近の保存先|Recent folders',p=>{$('dest').value=p;refresh()})
}
async function pick(key,name=''){
 const v=await api('pick',{key,path:$(key).value||$('source').value,name})
 if(v)await usePath(key,v.replaceAll('/','\\'))
}
async function usePath(k,path){
 if(k==='source')chooseSource(path)
 else if(k==='analysisPath')await analyzeFile(path)
 else{$('allowUnverified').checked=false;$(k).value=path;refresh()}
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
   const buf=await crypto.subtle.digest('SHA-256',await f.slice(0,65536).arrayBuffer())
   const digest=Array.from(new Uint8Array(buf),x=>x.toString(16).padStart(2,'0')).join('')
   const path=await api('locate',{source:$('source').value,dest:$('dest').value,name:f.name,size:f.size,digest})
   if(path)return usePath(key,path)
   alertUser(tr('ブラウザーから場所を取得できません。ファイルを選択してください。|The browser hid the path. Select the file to confirm its location.'))
   await pick(key,f.name)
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
  const l=el('label'),a=el('span'),inp=el('input');a.dataset.t=s;inp.id=k;inp.type='number';inp.step=k.includes('size')?16:k==='cfg'?'any':1;inp.min=k==='seed'||k==='cfg'?0:inp.step;l.append(a,inp);$( ['rows','calsteps','calsize'].includes(k)?'calGrid':'testGrid').append(l)
 }
 for(const k of ['cal','tests']){
  const l=el('label'),ta=el('textarea');l.htmlFor=k;l.dataset.t='プロンプト（1行に1件）|Prompts (one per line)';ta.id=k;ta.rows=5;$(k+'Text').append(l,ta)
 }
 const home=btn('',()=>{$('dest').value=state.defaultDest;refresh()},'plain')
 home.dataset.t='既定の保存先|Default folder'
 const same=btn('',()=>{$('dest').value=read().source.split('\\').slice(0,-1).join('\\');refresh()},'plain')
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
let approvedInputs=''
function refresh(){
 const c=read(),ticket=++sequence
 const inputKey=JSON.stringify([c.source,c.include_ctq,c.baseline,c.action,c.dest,c.name,c.modes,c.reuse])
 if(inputKey!==approvedInputs){
  c.allow_unverified=false;$('allowUnverified').checked=false
  approvedInputs=inputKey
 }
 availability()
 $('repeatHint').hidden=c.repeats===1
 $('detHint').hidden=!c.deterministic
 $('unverifiedRow').hidden=$('unverifiedNote').hidden=true
 plans=null;$('go').disabled=true;$('notice').hidden=true;$('warning').hidden=true
 const comparing=action!=='save',only=action==='compare',using=only&&c.reuse
 for(const b of all('[data-action]'))b.setAttribute('aria-pressed',String(b.dataset.action===action))
 for(const b of $('catalog').children)b.setAttribute('aria-pressed',String(b.title===c.source))
 for(const k in fields)$(k).title=$(k).value
 put('sourceName',base(c.source)||tr('モデルをドロップ|Drop a model here'))
 if(!c.source)put('facts',tr('BF16 の safetensors をドロップできます|Drop a BF16 safetensors file'))
 put('toggleSource',$('sourceField').hidden?tr('ファイルの場所を表示|Show file path'):tr('場所を隠す|Hide file path'))
 put('destLabel',only?(using?tr('変換済みモデルの場所|Existing models'):tr('一時モデルの作業場所|Temporary folder')):tr('保存先|Destination'))
 $('reuseRow').hidden=!only;$('prefix').hidden=only&&!using;$('comparison').hidden=!comparing
 $('baselineRow').hidden=!c.include_ctq
 $('ctqOptions').hidden=!c.include_ctq||!!c.baseline
 $('ctqDifference').hidden=c.ctq_device!=='cuda'
 $('calOptions').hidden=!comparing&&!c.modes.some(k=>!['fp8','int8'].includes(k))
 const needsCal=!using&&c.modes.some(k=>!['fp8','int8'].includes(k))
 for(const k of ['cfg','seed']){
  const grid=$(comparing?'testGrid':'calGrid'),label=$(k).parentElement
  if(label.parentElement!==grid)grid.append(label)
 }
 $('calText').hidden=$('calGrid').hidden=!needsCal
 $('sensitivity').hidden=using||!c.modes.includes('balanced')
 put('destNote',only?(using?tr('元のファイルはそのまま使用します。|Existing files will stay intact.'):tr('比較用に作成したモデルは、終了・中止・エラー時に自動削除します。|Temporary models are removed after completion, cancellation or errors.')):tr('形式名を末尾に追加します。既存ファイルは上書きしません。|The format suffix is added automatically. No overwriting.'))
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
   $('name').placeholder=d.stem
   const files=d.unverified||[]
   $('unverifiedRow').hidden=$('unverifiedNote').hidden=!files.length
   if(files.length)put('unverifiedNote',tr('元ファイルの SHA-256 がありません。マージ元の一致は確認できません。|Source SHA-256 is missing. The original merge cannot be verified. ')+files.join(', '))
   put('facts','MOSS-Image · BF16 · 42 '+tr('ブロック|blocks')+' · '+fmt(d.size/1e9)+' GB · '+tr('ドロップで変更|Drop to replace'))
   put('controlInfo',!c.include_ctq?tr('元の BF16 と選択した形式を比較します。ctq は不要です。|Compare the selected formats against BF16. No ctq installation required.'):d.control?tr('指定した INT8  |Selected INT8  ')+d.control:tr('ctq 版を一時作成し、比較後に自動削除します。|A temporary ctq reference is automatically removed after comparison.'))
   summary(c,d)
   if(d.problem){
    if(d.problem.includes('Qwen3.5'))$('calOptions').open=true
    if(d.problem.includes('VAE')||d.problem.includes('INT8 reference'))$('comparison').querySelector('details').open=true
    throw Error(d.problem)
   }
   plans=d;$('go').disabled=pending
  }catch(e){if(ticket===sequence){
   if($('estimate').classList.contains('checking')){$('estimate').hidden=true;put('facts','');put('controlInfo','')}
   put('warning',msg(e));$('warning').hidden=false
  }}
 },100)
}
function summary(c,d){
 $('estimate').classList.remove('checking')
 $('estimate').hidden=!c.modes.length
 const only=action==='compare',size=d.size/1e9
 put('estimateLabel',tr(only?'一時モデルの容量|Temporary models':'保存するモデルの容量|Models to save'))
 put('amount',(only?d.temporary:d.keep).toFixed(2)+' GB')
 const reduction=100*(1-d.keep/size)
 put('saving',!only&&reduction>0?reduction.toFixed(1)+tr('% 削減|% smaller'):only?tr('保存 0 GB|0 GB retained'):'')
 const cap=document.querySelector('.capacity')
 cap.hidden=only||reduction<=0;cap.firstElementChild.style.width=Math.min(100,100*d.keep/size)+'%'
 $('files').replaceChildren()
 for(const [k,f] of Object.entries(d.files)){
  const item=el('div','','file'),r=el('div','','row')
  r.append(el('b',names(k)),el('span',f.size.toFixed(2)+' GB'))
  item.append(r,el('small',d.transient?tr('比較後に自動削除|Auto-delete after comparison'):f.name+(f.exists?tr('（既存）| (existing)'):'')))
  $('files').append(item)
 }
 if(c.compare&&c.include_ctq)$('files').append(metric((d.control?'INT8':'ctq INT8')+(d.control?'':' · '+c.ctq_device.toUpperCase()),d.control?tr('既存ファイル|Existing file'):tr('一時 5.41 GB|5.41 GB temporary')))
 $('disk').replaceChildren(metric(tr('必要な空き容量|Space required'),fmt(d.keep+d.temporary)+' GB'),metric(tr('ドライブの空き|Available'),fmt(d.free/1e9)+' GB'))
 if(d.memory)$('disk').append(metric(tr('必要な空き VRAM（目安）|Est. free VRAM needed'),fmt(d.memory/1024)+' GiB'))
 if(d.device==='cpu')$('disk').append(metric(tr('処理デバイス|Device'),'CPU'))
 if(c.compare)$('disk').append(el('p',c.size+'² · '+c.steps+tr(' ステップ| steps')+' · '+c.tests.length+tr(' 件| prompts')+' × '+c.repeats+' · '+tr(c.images?'画像あり|With images':'数値のみ|Metrics only')))
}
function goLabel(){
 const label=last.active||last.paused?'キューに追加|Add to queue':({save:'変換開始|Convert',both:'変換して比較|Convert and compare',compare:'比較開始|Start comparison'})[action]
 document.querySelector('#go span').textContent=tr(label)
}

function drawGpu(g){
 if(!g&&state.environment.gpu==='cpu'){put('gpuName','CPU');put('gpuStats',tr('FP8・INT8 の変換保存|FP8 and INT8 export'));return}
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
 $('quit').disabled=!!(s.active||waiting.length)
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
 $('reportLink').hidden=!s.report;$('reportLink').href=reportURL(s.id)
 $('outcome').hidden=s.active
 if(!s.active){
  $('outcome').classList.toggle('error',stage==='error')
  put('outcome',stage==='done'?timeText(s.elapsed)+' · '+detail:msg(detail))
  const note=qualityNote(s.quality);if(note)$('outcome').append(note)
  if(s.cleanup)$('outcome').append(el('p',tr('一時モデルを削除済み  |Temporary models removed  ')+fmt(s.cleanup/1e9)+' GB'))
  return
 }
 put('pct',s.percent+'%');$('overall').value=s.percent
 const generating=['sample','cal'].includes(stage),unknown=!i||stage==='wait'
 const current=generating?s.step:i,limit=generating?s.steps:n
 $('step').max=limit
 if(unknown)$('step').removeAttribute('value')
 else $('step').value=current
 put('phase',caption);put('units',unknown?'':current+' / '+limit+(generating?tr(' ステップ| steps'):stage==='quant'?tr(' 層| layers'):''))
 const captionFor=m=>s.external&&m==='ctq'?tr('外部 INT8|External INT8'):names(m)
 let sub=detail
 if(generating){
  sub=(s.model?captionFor(detail)+' ('+s.model+'/'+s.models+') · ':'')+tr('プロンプト |Prompt ')+s.scene+' / '+s.scenes
 }else if(stage==='wait')sub=tr('空き VRAM |Waiting for ')+fmt(detail/1024)+tr(' GiB 以上を確認中| GiB of free VRAM')
 else if(stage==='cleanup'||stage==='done')sub=''
 else sub=captionFor(detail)
 if(s.repeats>1)sub=tr('繰り返し |Repeat ')+s.repeat+' / '+s.repeats+' · '+sub
 put('detail',sub)
 const stats=$('liveStats')
 stats.replaceChildren(metric(tr('経過時間|Elapsed'),timeText(s.elapsed)),metric(tr('全体の残り時間（目安）|Est. time left'),timeText(s.remaining)))
 if(s.rate&&generating)stats.append(metric(tr('生成速度|Sampling speed'),s.rate>=1?s.rate.toFixed(2)+' it/s':(1/s.rate).toFixed(2)+' s/it'),metric(tr('この画像の残り時間|Current image ETA'),timeText(Math.round((s.steps-s.step)/s.rate))))
 $('log').replaceChildren(...s.log.map(([t,k,m])=>el('div',timeText(t)+'   '+tr(phases[k]||k)+' '+captionFor(m))))
 if(s.cancelling)put('detail',tr('現在の処理の区切りで中止します。|Stopping at the next safe point.'))
}
let timer=0,statusVersion=0
async function poll(){
 clearTimeout(timer)
 const version=++statusVersion
 try{
  const s=await api('status')
  if(version!==statusVersion)return
  const ended=last.active&&(!s.active||last.id!==s.id)
  const changed=last.id!==s.id
  if(ended&&$('notify').checked&&window.Notification?.permission==='granted'){
   try{new Notification('MOSS Image Quantizer',{body:last.name+' · '+(changed?tr('処理終了|Job finished'):tr(phases[s.event[0]]||s.event[0]))})}catch{}
  }
  last=s;drawProgress(s)
  document.title=(s.active?s.percent+'% · ':'')+'MOSS Image Quantizer'
  if(ended||changed){if(view==='history')loadHistory();refresh()}
 }catch(e){alertUser(e)}
 finally{if(version===statusVersion)timer=setTimeout(poll,last.active?750:!last.gpu?650:4000)}
}
async function start(){
 if(!plans||pending)return
 const c=read()
 pending=true;$('go').disabled=true
 try{
  const id=await api('start',c)
  $('allowUnverified').checked=false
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
  const note=qualityNote(item.quality);if(note)d.append(note)
  if(item.report){
   const a=el('a',tr('レポート ↗|Report ↗'),'button')
   a.href=reportURL(item.id);a.target='_blank';a.rel='noopener';buttons.append(a)
  }
  if(item.layers.length)buttons.append(btn(tr('層を表示|Show layers'),()=>savedAnalysis(item,item.layers.at(-1))))
  buttons.append(btn(tr('設定を再利用|Reuse settings'),async()=>{const c=await api('config',{id:item.id});apply(c);goPage('convert')}),btn(tr('記録を開く|Open folder'),()=>api('open',{path:item.folder}),'plain'))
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
 state=await api('init')
 theme=state.config.theme==='light'?'light':'dark'
 $('lang').value=state.config.lang
 configurePaths();setupFields();apply(state.config)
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
 for(const b of all('[data-action]'))b.onclick=()=>{action=b.dataset.action;$('allowUnverified').checked=false;refresh()}
 document.querySelector('.inputs').oninput=e=>{
  if(['source','dest','name','baseline','reuse',...Object.keys(kinds)].includes(e.target.id))$('allowUnverified').checked=false
  if(e.target.id==='source'){$('baseline').value='';$('name').value=''}
  refresh()
 }
 $('pickSource').onclick=guard(()=>pick('source'))
 $('toggleSource').onclick=()=>{$('sourceField').hidden=!$('sourceField').hidden;if(!$('sourceField').hidden)$('source').focus();refresh()}
 $('autoName').onclick=()=>{$('name').value='';refresh()}
 $('openDest').onclick=guard(()=>api('open',{path:$('dest').value}))
 $('go').onclick=guard(start)
 $('cancel').onclick=guard(()=>control({op:'cancel',id:last.id}))
 $('hold').onclick=guard(()=>control({op:'hold',paused:!last.paused}))
 $('hideJob').onclick=()=>{hiddenJob=last.id;drawProgress(last)}
 $('record').onclick=guard(()=>api('open',{path:last.folder}))
 $('openSaved').onclick=guard(()=>api('open',{path:last.event[3]}))
 $('ongoing').onclick=()=>{goPage('convert');$('progressPanel').scrollIntoView({block:'start'})}
 $('quit').onclick=guard(async()=>{await api('quit');clearTimeout(timer);document.body.textContent=tr('終了しました。このタブを閉じてください。|You can close this tab now.')})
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
