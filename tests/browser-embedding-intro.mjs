import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir} from 'node:fs/promises';
const {chromium}=createRequire(process.execPath)('playwright-core');
const browser=await chromium.launch({channel:'chrome',headless:true}),page=await browser.newPage({viewport:{width:1366,height:768},reducedMotion:'no-preference'}),errors=[];
page.on('pageerror',e=>errors.push(e.message));
await page.addInitScript(()=>{window.audit=[];const Original=Worker;window.Worker=class extends Original{constructor(...args){super(...args);this.addEventListener('message',e=>{if(e.data.rows?.length>1)window.realRows=e.data.rows;if(e.data.config)window.modelConfig=e.data.config;});}postMessage(m,...args){window.audit.push(m.action);return super.postMessage(m,...args);}};});
const output=process.env.EMBEDDING_SCREENSHOT_DIR||'docs/embedding-intro';await mkdir(output,{recursive:true});
const settled=async n=>page.waitForFunction(n=>document.querySelector('#stage-content').dataset.lessonStep===String(n)&&document.querySelector('#stage-content').dataset.animationStatus==='settled',n,{timeout:60000});
async function actual(){
 const cells=await page.evaluate(()=>{const root=document.querySelector('.embedding-intro'),position=+root.dataset.embeddingPosition,id=+root.querySelector('[data-embedding-row]').dataset.embeddingRow;return {id,position,shape:root.querySelector('[data-embedding-shape]').dataset.embeddingShape,cells:[...root.querySelectorAll('[data-embedding-value]')].map(e=>({shown:+e.dataset.embeddingValue,expected:window.realRows[position].token[+e.dataset.embeddingDim]}))};});
 assert.equal(cells.cells.length,5);for(const c of cells.cells)assert.equal(c.shown,c.expected);assert.ok(cells.id!==cells.position);assert.equal(await page.locator('.ei-token-map [aria-pressed=true][data-token-id]').getAttribute('data-token-id'),String(cells.id));return cells;
}
try{
 await page.goto(process.env.LAB_URL||'http://127.0.0.1:8880/');await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:240000});
 await page.locator('[data-stage="2"]').click();await page.locator('#transport-mode').selectOption('history');
 await page.locator('[data-stage="1"]').click();await settled(1);
 assert.equal(await page.locator('.ei-token-strip [aria-pressed=true]').innerText(),'你');assert.equal(await page.locator('.ei-token-strip button').count(),4);assert.equal(await page.locator('.embedding-intro math').count(),2);assert.equal(await page.locator('.matrix-workbench').count(),0);
 const unchanged=await page.locator('.embedding-intro').innerHTML();await page.waitForTimeout(1500);assert.equal(await page.locator('.embedding-intro').innerHTML(),unchanged);await page.locator('[data-playback-toggle]').dispatchEvent('click');await page.locator('#replay-play').dispatchEvent('click');await settled(1);assert.equal(await page.locator('.embedding-intro').innerHTML(),unchanged);
 for(const [width,height]of [[1366,768],[1440,900],[1024,768],[390,844]]){
  await page.setViewportSize({width,height});
  for(let i=0;i<4;i++){await page.locator(`.ei-token-strip [data-embedding-token="${i}"]`).click();await settled(1);await actual();assert.equal(await page.locator('[aria-label="Embedding 教学进度"]').getAttribute('value'),'1');assert.equal(await page.locator('#previous').isDisabled(),true);}
  await page.locator('.ei-token-strip [data-embedding-token="0"]').click();await actual();
  const geometry=await page.evaluate(()=>{const r=e=>{const b=e.getBoundingClientRect();return {top:b.top,bottom:b.bottom,left:b.left,right:b.right};},root=document.querySelector('.embedding-intro'),scroll=document.querySelector('.visualization-scroll'),main=root.querySelector('.ei-main'),vector=root.querySelector('.ei-vector');return {overflow:document.documentElement.scrollWidth>innerWidth||document.documentElement.scrollHeight>innerHeight+1,scroll:scroll.scrollTop,scrollOverflow:scroll.scrollHeight>scroll.clientHeight+1,mainOverflow:main.scrollHeight>main.clientHeight+1||main.scrollWidth>main.clientWidth+1,vectorOverflow:vector.scrollWidth>vector.clientWidth+1,main:r(main),notes:r(root.querySelector('.ei-notes')),footer:r(document.querySelector('.transport')),sections:[...main.querySelectorAll('section')].map(r)};});
  assert.equal(geometry.overflow,false,JSON.stringify({width,geometry}));assert.ok(geometry.footer.bottom<=height+1);
  if(width>=1024){assert.equal(geometry.scrollOverflow,false,JSON.stringify({width,geometry}));assert.equal(geometry.mainOverflow,false,JSON.stringify({width,geometry}));assert.equal(geometry.vectorOverflow,false,JSON.stringify({width,geometry}));for(const section of geometry.sections)assert.ok(section.top>=geometry.main.top-1&&section.bottom<=geometry.main.bottom+1,'lookup chain fits the main region');assert.ok(geometry.main.bottom<=geometry.notes.top);assert.equal(geometry.scroll,0);await page.screenshot({path:`${output}/embedding-intro-${width}x${height}.png`});}
  for(const selector of ['[data-playback-toggle]','.transport-caption','.generation-dock'])assert.equal(await page.locator(selector).isVisible(),false);
 }
 await page.setViewportSize({width:1440,height:900});await page.locator('.ei-token-strip [data-embedding-token="2"]').click();const source=await actual();await page.locator('#next').click();await settled(4);assert.equal(await page.locator('#transport-mode').inputValue(),'lesson','explicit teaching navigation leaves history mode');assert.equal(await page.locator('.embedding-intro').count(),0);assert.equal(await page.locator('.matrix-workbench').count(),1);assert.equal(await page.locator('[aria-label="Embedding 教学进度"]').getAttribute('value'),'2');assert.match(await page.locator('[data-output-coordinate]').innerText(),new RegExp(`E\\[${source.id},`));
 await page.locator('[data-output-row]').fill('0');await page.locator('[data-output-row]').press('Tab');
 assert.match(await page.locator('[data-output-coordinate]').innerText(),/E\[0,/);
 await page.locator('[data-stage="0"]').click();await page.locator('[data-stage="1"]').click();await settled(1);assert.equal((await actual()).id,source.id);
 await page.locator('#next').click();await settled(4);assert.match(await page.locator('[data-output-coordinate]').innerText(),new RegExp(`E\\[${source.id},`),'the continuation uses the tracked Token, not a stale arbitrary inspected row');
 await page.locator('#previous').click();await settled(1);assert.equal((await actual()).id,source.id);await page.locator('#next').click();await settled(4);
 for(const n of [5,6]){await page.locator('#next').click();await settled(n);assert.equal(await page.locator('[aria-label="Embedding 教学进度"]').getAttribute('value'),String(n-2));}
 await page.locator('#next').click();assert.equal(await page.locator('[data-stage="2"]').getAttribute('aria-current'),'step');
 const actions=await page.evaluate(()=>window.audit);assert.equal(actions.filter(a=>a==='prefill').length,1);assert.equal(actions.filter(a=>a==='append').length,0);assert.deepEqual(errors,[]);
 console.log('PASS: genuine five-component embedding lookup for all four Tokens, ID/row/position link, no autoplay, stable 1/4 progress, three desktop screens + mobile, unchanged final three matrix views and back navigation, no repeated inference or browser errors.');
}finally{await browser.close();}
