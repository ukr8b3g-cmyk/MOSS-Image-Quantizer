const {chromium}=require('playwright'),assert=require('node:assert/strict'),path=require('node:path'),{pathToFileURL}=require('node:url')
;(async()=>{
 const b=await chromium.launch({executablePath:process.env.PW_BROWSER,headless:true,args:['--disable-gpu']})
 try{
 const page=await b.newPage({viewport:{width:1220,height:890}})
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 for(const name of process.argv.slice(2)){
  const folder=path.resolve('runs',name)
  const {records,verification,previous,differences=[]}=JSON.parse(require('node:fs').readFileSync(path.join(folder,'results.json'),'utf8'))
  const modes=new Set(records.map(r=>r.mode)).size
  await page.goto(pathToFileURL(path.join(folder,'report.html')).href)
  assert.equal(await page.locator('#stats tr').count(),modes+1)
  if(verification){
   assert.ok(await page.locator('#evidence').isVisible())
   assert.ok((await page.locator('#digests').textContent()).includes(verification.source))
   if(!verification.control){
    assert.ok(!records.some(r=>r.mode==='ctq'))
    assert.doesNotMatch(await page.locator('#spec').innerText(),/ctq|外部 INT8|External INT8/i)
    assert.doesNotMatch(await page.locator('#evidenceRows').innerText(),/比較用 INT8|INT8 reference|External file|外部ファイル/)
   }
   if(previous)assert.ok((await page.locator('#evidenceRows').innerText()).includes(previous.id))
   const changed=[...differences,...(previous?.stages||[])].some(x=>x.mode==='bf16')
   if(changed)assert.ok((await page.locator('#reliability').innerText()).includes('BF16'))
   if(previous?.tensors?.ctq?.count){
    const keys=await page.locator('#evidenceRows pre').first().textContent()
    assert.ok(keys.includes(previous.tensors.ctq.changed[0]))
   }
  }else assert.ok(await page.locator('#evidence').isHidden())
  if(records.every(r=>r.file===null)){
   assert.ok(await page.locator('#stack').isHidden())
   assert.equal(await page.locator('#gallery figure').count(),modes)
   assert.equal(await page.locator('img[src]').count(),0)
   await page.locator('#lang').selectOption('en')
   assert.equal(await page.locator('#compare').innerText(),'Metrics only')
   const theme=await page.locator('html').getAttribute('data-theme')
   await page.locator('#theme').click()
   assert.notEqual(await page.locator('html').getAttribute('data-theme'),theme)
   assert.deepEqual(errors,[])
   console.log(name,'PASS metrics only')
   continue
  }
  for(let i=0;i<3;i++){
   await page.locator('#scene').selectOption(String(i))
   await page.evaluate(async()=>Promise.all([...document.images].map(x=>x.decode())))
   assert.equal(await page.locator('#gallery img').count(),3)
   assert.ok(await page.evaluate(()=>[...document.images].every(x=>x.naturalWidth===1024)))
   if(process.env.MOSS_UI_CAPTURE)await page.screenshot({path:'runs/ui-check/'+name.replaceAll('/','-')+'/view-'+(i+1)+'.png'})
  }
  await page.locator('#lang').selectOption('en')
  assert.equal(await page.locator('#summary').textContent(),'Summary · 3 images')
  await page.locator('#left').selectOption('ctq')
  await page.locator('#slider').focus()
  await page.keyboard.press('ArrowRight')
  assert.equal(await page.locator('#slider').inputValue(),'51')
  await page.locator('#lang').selectOption('ja')
  assert.deepEqual(errors,[])
  console.log(name,'PASS')
 }
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
