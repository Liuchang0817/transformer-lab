import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir,writeFile} from 'node:fs/promises';
import {RMS_NORM_EPS} from '../qwen2-runtime.js';
const {chromium}=createRequire(process.execPath)('playwright-core');
const browser=await chromium.launch({channel:'chrome',headless:true}),page=await browser.newPage({viewport:{width:1366,height:768},reducedMotion:'no-preference'}),errors=[],layouts=[];
page.on('pageerror',e=>errors.push(e.message));
await page.addInitScript(()=>{window.audit=[];const Original=Worker;window.Worker=class extends Original{constructor(...args){super(...args);this.addEventListener('message',e=>{if(e.data.rows?.length>1)window.rows=e.data.rows;if(e.data.tensorConfig)window.config=e.data.tensorConfig;if(e.data.norms)window.norms=e.data.norms;});}postMessage(m,...args){window.audit.push(m.action);return super.postMessage(m,...args);}};});
const output=process.env.RMS_SCREENSHOTS||'docs/rmsnorm';await mkdir(output,{recursive:true});
const settle=async p=>page.waitForSelector(`.rmsnorm-lesson[data-rms-page="${p}"]`);
async function actual(){const checks=await page.evaluate(epsilon=>{
 const root=document.querySelector('.rmsnorm-lesson'),p=+root.dataset.rmsPosition,l=+root.dataset.rmsLayer,r=window.rows[p].layers[l],gamma=window.norms.blocks[l].rms1;
 const mean=r.input.reduce((sum,x)=>sum+x*x,0)/r.input.length,divisor=Math.sqrt(mean+epsilon);
 return [...root.querySelectorAll('[data-rms-value]')].map(e=>{const d=+e.dataset.rmsDim,role=e.dataset.rmsRole;return {role,shown:+e.dataset.rmsValue,actual:{input:r.input[d],square:r.input[d]*r.input[d],normalized:r.rms1.normalized[d],output:r.rms1.out[d],gamma:gamma[d],meanSquare:mean,plusEpsilon:mean+epsilon,epsilon,divisor,selectedInput:r.input[d],selectedSquare:r.input[d]*r.input[d],selectedNormalized:r.rms1.normalized[d],selectedGamma:gamma[d],selectedOutput:r.rms1.out[d]}[role]};});
 },RMS_NORM_EPS);for(const c of checks)assert.equal(c.shown,c.actual,c.role);assert.equal(checks.filter(c=>c.role==='input').length,5);}
async function geometry(width,p){const g=await page.evaluate(()=>{
 const r=e=>{const b=e.getBoundingClientRect();return {top:b.top,bottom:b.bottom,left:b.left,right:b.right};},root=document.querySelector('.rmsnorm-lesson'),main=root.querySelector('.rn-main'),scroll=document.querySelector('.visualization-scroll');
 return {overflow:document.documentElement.scrollWidth>innerWidth||document.documentElement.scrollHeight>innerHeight+1,scrollOverflow:scroll.scrollHeight>scroll.clientHeight+1,mainOverflow:main.scrollHeight>main.clientHeight+1||main.scrollWidth>main.clientWidth+1,main:r(main),rule:r(root.querySelector('.rn-rule')),notes:r(root.querySelector('.rn-explanation')),footer:r(document.querySelector('.transport')),sections:[...main.querySelectorAll('.rn-purpose>section,.rn-process,.rn-local-calculation,.rn-example,.rn-gamma-strips,.rn-gamma-example')].map(r)};
 });layouts.push({width,page:p,...g});assert.equal(g.overflow,false,JSON.stringify({width,p,g}));assert.ok(g.footer.bottom<=await page.evaluate(()=>innerHeight)+1);
 if(width>=1024){assert.equal(g.scrollOverflow,false,JSON.stringify({width,p,g}));assert.equal(g.mainOverflow,false,JSON.stringify({width,p,g}));assert.ok(g.main.top>=g.rule.bottom);assert.ok(g.main.bottom<=g.notes.top);for(const s of g.sections)assert.ok(s.top>=g.main.top-1&&s.bottom<=g.main.bottom+1,`content clipped ${JSON.stringify({width,p,s,g})}`);}
}
try{
 await page.goto(process.env.LAB_URL||'http://127.0.0.1:8880/');await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:240000});
 for(const [width,height]of [[1366,768],[1440,900],[1024,768],[390,844]]){
  await page.setViewportSize({width,height});await page.locator('[data-stage="0"]').click();await page.locator('[data-stage="2"]').click();await settle(1);
  assert.equal(await page.locator('.ei-token-strip [aria-pressed=true]').innerText(),'你');assert.equal(await page.locator('.ei-token-strip button').count(),4);assert.equal(await page.locator('#previous').isDisabled(),true);
  for(const p of [1,2,3]){
   if(p>1)await page.locator('#next').click();await settle(p);if(width>=1024)await page.screenshot({path:`${output}/rmsnorm-${p}-${width}x${height}.png`});await actual();await geometry(width,p);
   assert.equal(await page.locator('[aria-label="RMSNorm 教学进度"]').getAttribute('value'),String(p));
   for(const s of ['[data-playback-toggle]','.transport-caption','.generation-dock','[data-step-restart]','[data-stage-restart]'])assert.equal(await page.locator(s).isVisible(),false);
   const stable=await page.locator('.rmsnorm-lesson').innerHTML();await page.waitForTimeout(400);await page.locator('[data-playback-toggle]').dispatchEvent('click');await page.locator('#replay-play').dispatchEvent('click');assert.equal(await page.locator('.rmsnorm-lesson').innerHTML(),stable,'no automatic or hidden playback');
  }
  await page.locator('#previous').click();await settle(2);await page.locator('#previous').click();await settle(1);
 }
 await page.setViewportSize({width:1366,height:768});await page.locator('#next').click();await settle(2);
 for(const token of [0,1,2,3])for(const layer of ['0','7','23']){
  await page.locator(`[data-rms-token="${token}"]`).click();await page.locator('select[data-rms-layer]').selectOption({value:layer});assert.equal(await page.locator('select[data-rms-layer]').inputValue(),layer);await actual();assert.equal(await page.locator('.rmsnorm-lesson').getAttribute('data-rms-page'),'2');
 }
 await page.locator('#next').click();await settle(3);
 for(const dim of ['0','4','895']){await page.locator('[data-rms-dimension-input]').fill(dim);await page.locator('[data-rms-dimension-input]').dispatchEvent('change');await actual();assert.equal(await page.locator('[data-rms-dimension-input]').inputValue(),dim);}
 await page.locator('[data-rms-strip="input"] [data-rms-dimension="2"]').click();assert.equal(await page.locator('[data-rms-dimension-input]').inputValue(),'2');await actual();
 await page.locator('#previous').click();await settle(2);assert.equal(await page.locator('[data-rms-dimension-input]').inputValue(),'2');assert.equal(await page.locator('select[data-rms-layer]').inputValue(),'23');assert.equal(await page.locator('[data-rms-token="3"]').getAttribute('aria-pressed'),'true');await actual();
 await page.locator('#next').click();await settle(3);assert.equal(await page.locator('[data-stage="2"]').getAttribute('data-completed'),'true');await page.locator('#next').click();await page.waitForSelector('.attention-lesson');assert.equal(await page.locator('[data-stage="4"]').getAttribute('aria-current'),'step');
 await page.locator('[data-stage="7"]').click();await page.waitForSelector('.matrix-workbench');assert.equal(await page.locator('.rmsnorm-lesson').count(),0);assert.equal(await page.locator('[data-playback-toggle]').isVisible(),true);assert.equal(await page.locator('#stage-content').getAttribute('data-lesson-step'),'0');
 const audit=await page.evaluate(()=>window.audit);assert.equal(audit.filter(x=>x==='prefill').length,1);assert.equal(audit.filter(x=>x==='append').length,0);assert.deepEqual(errors,[]);
 await writeFile(`${output}/layout-checks.json`,JSON.stringify({layouts,browserErrors:errors,prefill:1,append:0,manual:true,tokenLayerDimensionUpdates:true,backForward:true,ffnStageUnchanged:true},null,2)+'\n');
 console.log('PASS: three manual RMSNorm pages, nine desktop single-screen layouts + mobile, exact Worker inputs/gamma/outputs, four Tokens, layers 0/7/23, dimensions 0/4/895, selection/progress/back/forward, no autoplay or repeated inference, Attention exit and independent FFN RMSNorm.');
}finally{await browser.close();}
