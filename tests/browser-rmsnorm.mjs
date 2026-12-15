import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {execFileSync} from 'node:child_process';
import {EMBEDDING_INTRO_CSS} from '../embedding-intro.js';
import {mkdir,writeFile} from 'node:fs/promises';
import {RMS_NORM_EPS} from '../qwen2-runtime.js';
import {auditRmsLayout} from './rmsnorm-layout-audit.mjs';
const {chromium}=createRequire(process.execPath)('playwright-core');
const browser=await chromium.launch({channel:'chrome',headless:true}),page=await browser.newPage({viewport:{width:1366,height:768},reducedMotion:'no-preference'}),errors=[],layouts=[],fallbackLayouts=[];let legacyReproduction;
page.on('pageerror',e=>errors.push(e.message));
await page.addInitScript(()=>{window.audit=[];const Original=Worker;window.Worker=class extends Original{constructor(...args){super(...args);this.addEventListener('message',e=>{if(e.data.rows?.length>1)window.rows=e.data.rows;if(e.data.tensorConfig)window.config=e.data.tensorConfig;if(e.data.norms)window.norms=e.data.norms;});}postMessage(m,...args){window.audit.push(m.action);return super.postMessage(m,...args);}};});
const output=process.env.RMS_SCREENSHOTS||'docs/rmsnorm';await mkdir(output,{recursive:true});
const settle=async p=>page.waitForSelector(`.rmsnorm-lesson[data-rms-page="${p}"]`);
async function actual(){const checks=await page.evaluate(epsilon=>{
 const root=document.querySelector('.rmsnorm-lesson'),p=+root.dataset.rmsPosition,l=+root.dataset.rmsLayer,r=window.rows[p].layers[l],gamma=window.norms.blocks[l].rms1;
 const mean=r.input.reduce((sum,x)=>sum+x*x,0)/r.input.length,divisor=Math.sqrt(mean+epsilon);
 return [...root.querySelectorAll('[data-rms-value]')].map(e=>{const d=+e.dataset.rmsDim,role=e.dataset.rmsRole;return {role,shown:+e.dataset.rmsValue,actual:{input:r.input[d],square:r.input[d]*r.input[d],normalized:r.rms1.normalized[d],output:r.rms1.out[d],gamma:gamma[d],meanSquare:mean,plusEpsilon:mean+epsilon,epsilon,divisor,selectedInput:r.input[d],selectedSquare:r.input[d]*r.input[d],selectedNormalized:r.rms1.normalized[d],selectedGamma:gamma[d],selectedOutput:r.rms1.out[d]}[role]};});
 },RMS_NORM_EPS);for(const c of checks)assert.equal(c.shown,c.actual,c.role);assert.equal(checks.filter(c=>c.role==='input').length,5);}
async function geometry(width,p,variant='default'){
 const g=await auditRmsLayout(page);const {text,containers,...details}=g;layouts.push({...details,variant,checkedTextLines:text.length,containers:containers.map(({rect,...metrics})=>metrics)});
 const context=()=>JSON.stringify({width,p,variant,clips:g.clips.slice(0,4),textBounds:g.textBounds.slice(0,3),svg:g.svgIssues,math:g.mathIssues,scrollbars:g.scrollbars.map(e=>e.name),scrollRange:g.scrollRange,documentScrollRange:g.documentScrollRange});
 assert.equal(g.documentOverflowX,false,context());assert.deepEqual(g.clips,[],context());assert.deepEqual(g.textBounds,[],context());assert.deepEqual(g.svgIssues,[],context());assert.deepEqual(g.mathIssues,[],context());
 assert.deepEqual(g.scrollbars,[],context());assert.equal(g.scrollRange,0,context());
 assert.ok(g.footer.top>=0&&g.footer.bottom<=g.height+1,context());
 const badContainers=g.containers.filter(e=>e.scrollHeight>e.clientHeight+1&&['hidden','clip'].includes(e.overflowY));assert.deepEqual(badContainers,[],context());
 if(width>=1024){
  assert.equal(g.documentOverflowY,false,context());
  for(const region of g.regions)assert.ok(region.rect.top>=g.scrollRect.top-1&&region.rect.bottom<=g.footer.top-1,`region outside teaching surface ${JSON.stringify(region)} ${context()}`);
  for(const line of g.text)assert.ok(line.rect.top>=g.scrollRect.top-1&&line.rect.bottom<=g.footer.top-1,`text outside teaching surface ${JSON.stringify(line)} ${context()}`);
 }else{
  // Scroll each actual content block into view, then check it clears the sticky
  // navigation. A document with no overflow is not evidence of visibility.
  for(const selector of ['.rn-rule','.rn-purpose>section','svg','.rn-process','.rn-full-dimension','.rn-vector-strip','.rn-example','.rn-gamma-example','.rn-explanation','.rn-why>p','.ei-next'])for(const element of await page.locator(selector).all()){
   await element.evaluate(e=>e.scrollIntoView({block:'center',behavior:'instant'}));
   const visible=await element.evaluate(e=>{const b=e.getBoundingClientRect(),f=document.querySelector('.transport').getBoundingClientRect();return {top:b.top,bottom:b.bottom,left:b.left,right:b.right,footerTop:f.top,height:innerHeight};});
   assert.ok(visible.top>=-1&&visible.bottom<=visible.footerTop+1&&visible.left>=-1&&visible.right<=width+1,`unreachable mobile region ${selector}: ${JSON.stringify(visible)}`);
   assert.ok(visible.footerTop>=0&&visible.footerTop<visible.height,'navigation remains in viewport');
  }
 }
 const controls=await page.locator('#previous,#next').evaluateAll(es=>es.map(e=>{const b=e.getBoundingClientRect(),hit=document.elementFromPoint(b.x+b.width/2,b.y+b.height/2);return {id:e.id,visible:b.top>=0&&b.bottom<=innerHeight,uncovered:e.contains(hit)};}));assert.ok(controls.every(c=>c.visible&&c.uncovered),JSON.stringify(controls));
}

try{
 await page.goto(process.env.LAB_URL||'http://127.0.0.1:8880/');await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:240000});
 for(const [width,height]of [[1366,768],[1440,900],[1024,768],[390,844]]){
  await page.setViewportSize({width,height});await page.locator('[data-stage="0"]').click();await page.locator('[data-stage="2"]').click();await settle(1);
  assert.equal(await page.locator('.ei-token-strip [aria-pressed=true]').innerText(),'你');assert.equal(await page.locator('.ei-token-strip button').count(),4);assert.equal(await page.locator('#previous').isDisabled(),true);
  for(const p of [1,2,3]){
   if(p>1)await page.locator('#next').click();await settle(p);await page.evaluate(()=>window.scrollTo(0,0));await actual();await geometry(width,p);if(width<1024)await page.evaluate(()=>window.scrollTo(0,document.scrollingElement.scrollHeight));await page.screenshot({path:`${output}/rmsnorm-${p}-${width}x${height}.png`,fullPage:width<1024});
   assert.equal(await page.locator('[aria-label="RMSNorm 教学进度"]').getAttribute('value'),String(p));
   for(const s of ['[data-playback-toggle]','.transport-caption','.generation-dock','[data-step-restart]','[data-stage-restart]'])assert.equal(await page.locator(s).isVisible(),false);
   const stable=await page.locator('.rmsnorm-lesson').innerHTML();await page.waitForTimeout(400);await page.locator('[data-playback-toggle]').dispatchEvent('click');await page.locator('#replay-play').dispatchEvent('click');assert.equal(await page.locator('.rmsnorm-lesson').innerHTML(),stable,'no automatic or hidden playback');
  }
  await page.locator('#previous').click();await settle(2);await page.locator('#previous').click();await settle(1);
 }
 // Long values, the final real dimension and a different Token/layer must also
 // fit. Restore defaults before each independent size to avoid hiding regressions.
 for(const [width,height]of [[1366,768],[1440,900],[1024,768],[390,844]]){
  await page.setViewportSize({width,height});await page.locator('select[data-rms-layer]').selectOption({value:'23'});await page.locator('[data-rms-token="3"]').click();
  for(const p of [1,2,3]){if(p>1)await page.locator('#next').click();if(p>1){await page.locator('[data-rms-dimension-input]').fill('895');await page.locator('[data-rms-dimension-input]').dispatchEvent('change');}await actual();await page.evaluate(()=>window.scrollTo(0,0));await geometry(width,p,'last-layer-last-dimension');}
  await page.locator('#previous').click();await page.locator('#previous').click();
 }
 await page.setViewportSize({width:1366,height:768});await page.locator('#next').click();await settle(2);
 for(const token of [0,1,2,3])for(const layer of ['0','7','23']){
  await page.locator(`[data-rms-token="${token}"]`).click();await page.locator('select[data-rms-layer]').selectOption({value:layer});assert.equal(await page.locator('select[data-rms-layer]').inputValue(),layer);await actual();assert.equal(await page.locator('.rmsnorm-lesson').getAttribute('data-rms-page'),'2');
 }
 await page.locator('#next').click();await settle(3);
 for(const dim of ['0','4','895']){await page.locator('[data-rms-dimension-input]').fill(dim);await page.locator('[data-rms-dimension-input]').dispatchEvent('change');await actual();assert.equal(await page.locator('[data-rms-dimension-input]').inputValue(),dim);}
 await page.locator('[data-rms-strip="input"] [data-rms-dimension="2"]').click();assert.equal(await page.locator('[data-rms-dimension-input]').inputValue(),'2');await actual();
 await page.locator('#previous').click();await settle(2);assert.equal(await page.locator('[data-rms-dimension-input]').inputValue(),'2');assert.equal(await page.locator('select[data-rms-layer]').inputValue(),'23');assert.equal(await page.locator('[data-rms-token="3"]').getAttribute('aria-pressed'),'true');await actual();
 // Reproduce the original height/overflow failure on the SAME real DOM/data
 // in a shorter desktop viewport, then verify the replacement CSS can reveal
 // every block through a single outer scroll surface instead of clipping it.
 await page.setViewportSize({width:1024,height:600});
 const original=execFileSync('git',['show','0505756:rmsnorm-lesson.js'],{encoding:'utf8'}),marker='const RMS_CSS=`',legacyCss=original.slice(original.indexOf(marker)+marker.length,original.lastIndexOf('`;'));
 await page.evaluate(css=>document.querySelector('#stage-content>style').textContent=css,EMBEDDING_INTRO_CSS+legacyCss);
 const legacy=await auditRmsLayout(page);assert.ok(legacy.clips.length>0&&legacy.scrollbars.some(e=>e.name.includes('rn-main')),'baseline exposes the original nested scroll/top clipping');legacyReproduction={width:1024,height:600,page:2,clips:legacy.clips.slice(0,4),clipCount:legacy.clips.length,scrollbars:legacy.scrollbars.map(e=>e.name)};
 await page.locator('#previous').click();await settle(1);
 for(const p of [1,2,3]){
  if(p>1)await page.locator('#next').click();await page.locator('.visualization-scroll').evaluate(e=>e.scrollTop=0);await actual();const g=await auditRmsLayout(page);
  assert.deepEqual(g.clips,[]);assert.deepEqual(g.textBounds,[]);assert.deepEqual(g.mathIssues,[]);assert.deepEqual(g.svgIssues,[]);assert.ok(g.scrollbars.every(e=>e.name==='div.visualization-scroll'),'only the outer surface scrolls when height is insufficient');
  for(const selector of ['.rn-purpose>section','.rn-process','.rn-vector-strip','.rn-example','.rn-gamma-example','.rn-explanation','.ei-next'])for(const element of await page.locator(selector).all()){
   await element.evaluate(e=>e.scrollIntoView({block:'center',behavior:'instant'}));const b=await element.boundingBox(),f=await page.locator('.transport').boundingBox();assert.ok(b.y>=g.scrollRect.top-1&&b.y+b.height<=f.y+1,`short-height content unreachable: ${selector}`);
  }
  fallbackLayouts.push({page:p,width:g.width,height:g.height,scrollRange:g.scrollRange,scrollbars:g.scrollbars.map(e=>e.name),clips:g.clips,textBounds:g.textBounds,mathIssues:g.mathIssues,svgIssues:g.svgIssues});
 }
 await page.setViewportSize({width:1366,height:768});await settle(3);assert.equal(await page.locator('[data-stage="2"]').getAttribute('data-completed'),'true');await page.locator('#next').click();await page.waitForSelector('.attention-lesson');assert.equal(await page.locator('[data-stage="4"]').getAttribute('aria-current'),'step');
 await page.locator('[data-stage="7"]').click();await page.waitForSelector('.ffn-rmsnorm-lesson');assert.equal(await page.locator('.rmsnorm-lesson:not(.ffn-rmsnorm-lesson)').count(),0);assert.equal(await page.locator('[data-playback-toggle]').isVisible(),false);assert.equal(await page.locator('#stage-content').getAttribute('data-lesson-step'),'1');
 // RMSNorm's document-scroll rules must disappear when leaving it on mobile.
 await page.setViewportSize({width:390,height:844});await page.locator('[data-stage="0"]').click();await page.locator('[data-stage="2"]').click();await settle(1);await page.locator('#next').click();await settle(2);await page.locator('#next').click();await settle(3);await page.locator('#next').click();await page.waitForSelector('.attention-lesson');
 const restored=await page.evaluate(()=>({overflow:getComputedStyle(document.body).overflowY,height:document.documentElement.scrollHeight,viewport:innerHeight,wide:document.documentElement.scrollWidth>innerWidth}));assert.equal(restored.overflow,'hidden');assert.equal(restored.wide,false);assert.ok(restored.height<=restored.viewport+1,'other modules keep their original viewport layout');
 const audit=await page.evaluate(()=>window.audit);assert.equal(audit.filter(x=>x==='prefill').length,1);assert.equal(audit.filter(x=>x==='append').length,0);assert.deepEqual(errors,[]);
 await writeFile(`${output}/layout-checks.json`,JSON.stringify({layoutBaseline:'0505756',checkedTextAndClippingAncestors:true,checkedEveryContainerHeight:true,checkedSvgAndMathBounds:true,checkedMobileRegionReachability:true,screenshots:12,layouts,legacyReproduction,fallbackLayouts,browserErrors:errors,prefill:1,append:0,manual:true,tokenLayerDimensionUpdates:true,backForward:true,ffnStageUnchanged:true,mobileExitRestoresWorkbench:true},null,2)+'\n');
 console.log('PASS: three manual RMSNorm pages, nine desktop single-screen layouts + three mobile document-scroll layouts (12 actual screenshots), exact Worker inputs/gamma/outputs, four Tokens, layers 0/7/23, dimensions 0/4/895, selection/progress/back/forward, no autoplay or repeated inference, Attention exit and independent FFN RMSNorm.');
}finally{await browser.close();}
