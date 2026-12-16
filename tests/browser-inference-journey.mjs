import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir,writeFile} from 'node:fs/promises';
const {chromium}=createRequire(process.execPath)('playwright-core');
const browser=await chromium.launch({channel:'chrome',headless:true}),page=await browser.newPage({viewport:{width:1366,height:768}}),errors=[],checks=[];
const output='docs/inference-mainline';await mkdir(output,{recursive:true});page.on('pageerror',e=>errors.push(e.message));
await page.addInitScript(()=>{window.journeyActions=[];const W=Worker;window.Worker=class extends W{postMessage(m,...a){window.journeyActions.push(m.action);return super.postMessage(m,...a);}};});
const phase=async id=>{await page.locator(`.inference-navigation [data-inference-phase="${id}"]`).click();await page.waitForFunction(p=>document.querySelector('#lab').dataset.inferencePhase===p,id);};
const home=async()=>{await page.locator('[data-pf-home]').click();await page.waitForSelector('[data-pl-ready=true]');};
async function geometry(name){
 const g=await page.evaluate(()=>{const s=document.querySelector('.visualization-scroll'),f=document.querySelector('.transport').getBoundingClientRect(),root=document.querySelector('#stage-content').getBoundingClientRect();return {scroll:s.scrollHeight-s.clientHeight,footerTop:f.top,footerBottom:f.bottom,rootBottom:root.bottom,width:innerWidth,height:innerHeight,background:getComputedStyle(document.body).backgroundColor};});
 checks.push({name,...g});assert.ok(g.scroll<=2,JSON.stringify({name,...g}));assert.ok(g.footerBottom<=g.height+1);assert.equal(g.background,'rgb(255, 255, 255)');
 if(name.includes('overview')||name.includes('expanded')||name.includes('returned'))await page.screenshot({path:`${output}/${name}-${g.width}x${g.height}.png`});
}
async function identity(){
 assert.equal(await page.locator('#lab').getAttribute('data-surface'),'inference');assert.equal(await page.locator('#stage-content').getAttribute('data-lesson-stage'),'inference-prefill');
 assert.equal(await page.locator('.independent-navigation [aria-current]').count(),0);assert.equal(await page.locator('.inference-navigation [aria-current]').getAttribute('data-inference-phase'),'prefill');
 assert.match(await page.locator('.journey-breadcrumb').innerText(),/推理过程.*Prefill.*Transformer Layer/s);assert.equal(await page.locator('.journey-progress [aria-current]').getAttribute('data-inference-phase'),'prefill');assert.match(await page.locator('#step-count').innerText(),/2 \/ 5/);
}
try{
 await page.goto('http://127.0.0.1:8880/');await page.waitForFunction(()=>document.querySelector('[data-nav-main]')&&!document.querySelector('#generate').disabled,{},{timeout:240000});
 assert.equal(await page.locator('[data-journey-page=input]').count(),1);assert.equal(await page.locator('.inference-navigation [data-inference-phase]').count(),5);assert.equal(await page.locator('.independent-navigation [data-nav-main]').count(),9);assert.equal(await page.locator('.attention-navigation [data-prefill-entry]').count(),0);
 await geometry('input-preparation');
 await phase('prefill');await identity();assert.equal(await page.locator('[data-pf-layer-select]').inputValue(),'0');assert.equal(await page.locator('.pl-path-node').count(),8);assert.equal(await page.locator('.pl-bypass').count(),2);await geometry('prefill-overview');
 await page.locator('.stage-sidebar').screenshot({path:`${output}/left-navigation-1366x768.png`});await page.locator('.transport').screenshot({path:`${output}/mainline-footer-1366x768.png`});
 for(const l of [0,11,23]){
  await page.locator(`.pl-layers [data-pf-layer="${l}"]`).click();
  if(l===11)await geometry('layer-12-overview');
  for(const name of ['rms','attention','ffnRms','swiglu']){
   await page.locator(`.pl-path [data-pf-module="${name}"]`).click();if(name==='swiglu')await page.waitForSelector('[data-sg-ready=true]');
   while(+(await page.locator('#stage-content').getAttribute('data-lesson-step'))>1)await page.locator('#previous').click();
   await page.locator('#next').click();if(name==='swiglu')await page.waitForSelector('[data-sg-ready=true]');await identity();
   assert.equal(await page.locator('[data-pf-layer-select]').inputValue(),String(l));await geometry(`layer-${l+1}-${name}-expanded`);
   await home();await identity();await geometry(`layer-${l+1}-${name}-returned`);
   await page.locator(`.pl-path [data-pf-module="${name}"]`).click();assert.equal(await page.locator('#stage-content').getAttribute('data-lesson-step'),'2');await home();
  }
  if(l===11)await geometry('layer-12-overview');
 }
 // Both residual nodes open the original corresponding calculation, not a new lesson.
 await page.locator('[data-pl-residual=attention]').click();assert.equal(await page.locator('.attention-guide').getAttribute('data-guide-step'),'6');await home();
 await page.locator('[data-pl-residual=swiglu]').click();await page.waitForSelector('[data-sg-ready=true]');assert.equal(await page.locator('[data-sg-page]').getAttribute('data-sg-page'),'4');await home();
 // Inference phase 3 remains a clearly labelled pending mainline page.
 await page.locator('#next').click();await page.waitForSelector('[data-journey-page=first]');assert.equal(await page.locator('.final-logits-lesson').count(),0);await geometry('first-pending');
 for(const id of ['decode','stop']){await phase(id);assert.equal(await page.locator(`[data-journey-page=${id}]`).count(),1);assert.match(await page.locator('.journey-status').innerText(),/待接入/);await geometry(id+'-pending');}
 // Explicitly opening a free course gives it a distinct identity and retains its view.
 await page.locator('[data-nav-main][data-stage="4"]').click();await page.waitForSelector('.attention-guide');await page.locator('[data-attention-token]').nth(1).click();await page.locator('[data-attention-head]').selectOption('7');await page.locator('#layer').selectOption('3');
 const original=await page.locator('.attention-lesson').evaluate(e=>({row:e.dataset.attentionQuery,head:e.dataset.attentionSelectedHead}));const pageBefore=await page.locator('.attention-guide').getAttribute('data-guide-step');
 await phase('prefill');assert.equal(await page.locator('[data-pf-layer-select]').inputValue(),'23');await identity();await page.locator('.pl-path [data-pf-module=attention]').click();await page.locator('select[data-pf-head]').selectOption('13');await page.locator('[data-pf-layer-select]').selectOption('11');await home();
 await page.locator('[data-nav-main][data-stage="4"]').click();await page.waitForSelector('.attention-guide');assert.equal(await page.locator('#lab').getAttribute('data-surface'),'course');assert.equal(await page.locator('#layer').inputValue(),'3');assert.deepEqual(await page.locator('.attention-lesson').evaluate(e=>({row:e.dataset.attentionQuery,head:e.dataset.attentionSelectedHead})),original);assert.equal(await page.locator('.attention-guide').getAttribute('data-guide-step'),pageBefore);
 await phase('first');await page.locator('.journey-course-links [data-open-course="9"]').click();await page.waitForSelector('.final-logits-lesson');assert.equal(await page.locator('#lab').getAttribute('data-surface'),'course');assert.equal(await page.locator('.inference-navigation [aria-current]').count(),0);assert.equal(await page.locator('.independent-navigation [aria-current=step]').getAttribute('data-stage'),'9');
 await phase('prefill');await geometry('returned-prefill-overview');await page.setViewportSize({width:1440,height:900});await geometry('prefill-overview');
 for(const selector of ['[data-playback-toggle]','#generate','#run','#replay-play'])await page.locator(selector).dispatchEvent('click');
 const actions=await page.evaluate(()=>window.journeyActions);assert.equal(actions.filter(a=>a==='prefill').length,1);assert.equal(actions.filter(a=>a==='append').length,0);assert.deepEqual(errors,[]);
 await writeFile(`${output}/journey-checks.json`,JSON.stringify({checks,errors,actions,fiveIndependentMainlineRoutes:true,prefillOutsideAttention:true,legacyCourseContextRestored:true,pendingPhasesExplicit:true,mainlineNeverRoutesToLegacyFinal:true},null,2)+'\n');
 console.log(`PASS: ${checks.length} mainline/module layouts; two navigation areas, five product routes, proper Prefill identity and footer, three Layers/four modules, original lesson state restore, explicit placeholders, one Prefill/no generation.`);
}catch(e){await page.screenshot({path:`${output}/journey-failure.png`,fullPage:true});throw e;}finally{await browser.close();}
