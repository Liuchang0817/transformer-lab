import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir} from 'node:fs/promises';
const {chromium}=createRequire(process.execPath)('playwright-core');
const browser=await chromium.launch({channel:'chrome',headless:true}),ctx=await browser.newContext({viewport:{width:1440,height:900},reducedMotion:'reduce'}),page=await ctx.newPage(),errors=[];
page.on('pageerror',e=>{errors.push(e.message);console.log('BROWSER ERROR',e.message);});
await page.addInitScript(()=>{window.audit=[];const Original=Worker;window.Worker=class extends Original{constructor(...args){super(...args);this.addEventListener('message',e=>{if(e.data.rows?.length>1)window.realRows=e.data.rows;});}postMessage(m,...args){window.audit.push(m.action);return super.postMessage(m,...args);}};});
const output=process.env.SCREENSHOT_DIR||'docs/attention-single-screen';await mkdir(output,{recursive:true});
const settle=async step=>page.waitForFunction(n=>{const r=document.querySelector('#stage-content');return r.dataset.animationStatus==='settled'&&r.dataset.lessonStep===String(n);},step,{timeout:60000});
const shot=async name=>page.screenshot({path:`${output}/${name}.png`});
const geometry=()=>page.evaluate(()=>{
 const r=s=>{const b=document.querySelector(s).getBoundingClientRect();return {top:b.top,bottom:b.bottom,height:b.height,width:b.width};};
 const v=document.querySelector('.visualization-scroll'),a=document.querySelector('.attention-native');
 return {pageOverflow:document.documentElement.scrollWidth>innerWidth||document.documentElement.scrollHeight>innerHeight+1,viewport:r('.visualization-scroll'),caption:r('.guide-caption'),formula:r('.guide-formula'),question:r('.attention-guide h2'),result:r('.guide-result'),range:r('.matrix-range'),footer:r('.transport'),scroll:v.scrollTop,overflow:v.scrollHeight>v.clientHeight+2||a.scrollHeight>a.clientHeight+2,font:parseFloat(getComputedStyle(document.querySelector('.guide-caption')).fontSize)};
});
try{
 await page.goto(process.env.LAB_URL||'http://127.0.0.1:8880/');await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:240000});await page.locator('[data-stage="4"]').click();await page.locator('.attention-guide').waitFor();
 const initialToken=await page.locator('[data-attention-token-choice]').inputValue();
 for(const [width,height]of [[1366,768],[1440,900],[1024,768],[390,844]]){
  await page.setViewportSize({width,height});await page.locator('[data-stage-restart]').click();await settle(1);
  for(let n=1;n<=6;n++){
   if(n>1){await page.locator('#next').click();await settle(n);}
   assert.equal(await page.locator('[data-attention-token-choice]').inputValue(),initialToken);
   assert.equal(await page.locator('.guide-visual .matrix-view').count(),1);
   const shape=JSON.parse(await page.locator('.guide-visual').getAttribute('data-source-shape'));assert.equal(shape[0],1);assert.equal(shape[1],[1,6].includes(n)?64:await page.evaluate(()=>window.realRows.length),'weight rows retain all T positions, including causal zeros');
   const g=await geometry();assert.equal(g.pageOverflow,false,JSON.stringify({width,n,g}));assert.ok(g.font>=15);
   if(width>760){assert.equal(g.overflow,false,`overflow ${JSON.stringify({width,n,g})}`);for(const name of ['question','formula','caption','result','range'])assert.ok(g[name].top>=g.viewport.top-1&&g[name].bottom<=g.viewport.bottom+1,`${name} invisible ${JSON.stringify({width,n,g})}`);assert.equal(g.scroll,0);}
   if(width<=760){await page.locator('.attention-native').evaluate(el=>el.scrollTop=el.scrollHeight);const bounds=await page.locator('.guide-result').boundingBox();assert.ok(bounds.y+bounds.height<=g.footer.top+1,'mobile result remains reachable above fixed controls');await page.locator('.attention-native').evaluate(el=>el.scrollTop=0);}
   assert.ok(g.footer.bottom<=height+1);if(width===1440)await shot(`section-${n}-${width}x${height}`);if(n===4)await shot(`layout-${width}x${height}`);
  }
 }
 console.log('PASS: six sections at all four requested sizes; one actual row/vector, readable text, no desktop outer scroll or layout jump.');
 await page.setViewportSize({width:1440,height:900});await page.locator('[data-stage-restart]').click();await settle(1);
 for(const kind of ['K','V','Q']){await page.locator(`[data-guide-kind="${kind}"]`).click();assert.match(await page.locator('.matrix-header strong').innerText(),new RegExp(kind));}
 const beforeInspector=(await page.locator('.attention-native').boundingBox()).width;await page.locator('[data-guide-dimensions]').click();assert.equal((await page.locator('.attention-native').boundingBox()).width,beforeInspector,'inspector never squeezes the central visual');assert.match(await page.locator('#learning-panel').innerText(),/896/);await page.locator('[data-inspector-tab="math"]').click();assert.match(await page.locator('#learning-panel').innerText(),/Q：查询表示/);await page.locator('[data-inspector-close]').click();
 await page.locator('#next').click();await settle(2);await page.locator('[data-guide-key]').fill('26');await page.locator('[data-guide-key]').press('Tab');assert.match(await page.locator('.guide-result').innerText(),/Key 26/);await page.locator('[data-guide-scale]').click();assert.match(await page.locator('.guide-formula').innerText(),/√/);
 await page.locator('#next').click();await settle(3);await page.locator('[data-guide-mask]').click();assert.match(await page.locator('.matrix-header strong').innerText(),/Mask 前/);await page.locator('[data-guide-mask]').click();assert.match(await page.locator('.matrix-header strong').innerText(),/−∞/);
 await page.locator('#next').click();await settle(4);for(const phase of ['masked','center','exp','weight'])await page.locator(`[data-guide-phase="${phase}"]`).click();assert.match(await page.locator('.guide-result').innerText(),/整行和=1/);
 await page.locator('#next').click();await settle(5);await page.locator('[data-guide-dim]').fill('9');await page.locator('[data-guide-dim]').press('Tab');await page.locator('[data-guide-term]').fill('2');assert.match(await page.locator('.guide-result').innerText(),/V\[2,9\]/);assert.match(await page.locator('.matrix-range').innerText(),/选中 \[2\]/,'weighted contribution and selected Key remain aligned');
 await page.locator('#next').click();await settle(6);
 const actual=await page.evaluate(()=>{const q=+document.querySelector('[data-attention-token-choice]').value,h=+document.querySelector('[data-attention-head]').value;const d=+document.querySelector('.matrix-detail').getAttribute('aria-label').match(/\[0,(\d+)\]/)[1];return window.realRows[q].layers[0].mixed[h*64+d];});const label=await page.locator('.matrix-detail').getAttribute('aria-label');assert.ok(Math.abs(Number(label.split(' = ')[1])-actual)<1e-5*Math.max(1,Math.abs(actual)));
 await page.locator('#previous').click();await settle(5);await page.locator('[data-step-restart]').click();await settle(5);
 await page.locator('[data-attention-mode]').click();await settle(5);for(const tab of ['qkvfull','score','scale','mask','softmax','aggregate']){await page.locator(`[data-attention-tab="${tab}"]`).click();await settle(5);assert.ok(await page.locator('.matrix-view').count()>=2);if(tab==='qkvfull'){assert.match(await page.locator('[data-matrix-view="Q"] .matrix-header').innerText(),/33, 896/);assert.match(await page.locator('[data-matrix-view="K"] .matrix-header').innerText(),/33, 128/);}}
 await page.locator('[data-attention-tab="heads-output"]').click();await settle(5);assert.match(await page.locator('[data-matrix-view="H"] .matrix-header').innerText(),/33, 896/);await page.locator('[data-attention-tab="aggregate"]').click();await settle(5);
 await page.locator('[data-output-col]').fill('9');await page.locator('[data-output-col]').press('Tab');await page.locator('.dot-final b').first().waitFor();assert.match(await page.locator('.dot-terms thead').innerText(),/V\[k,d\]/);await shot('free-exploration');
 await page.locator('[data-output-row]').fill('12');await page.locator('[data-output-row]').press('Tab');assert.equal(await page.locator('[data-attention-token-choice]').inputValue(),'12','arbitrary context-row inspection keeps tracking label truthful');if(await page.locator('[data-inspector-close]').isVisible())await page.locator('[data-inspector-close]').click();await page.locator('[data-attention-token-choice]').selectOption(initialToken);await settle(5);
 await page.locator('[data-attention-head]').selectOption('7');await settle(5);assert.equal(await page.locator('.attention-lesson').getAttribute('data-attention-selected-head'),'7');
 await page.locator('[data-attention-mode]').click();await settle(5);assert.equal(await page.locator('.guide-visual .matrix-view').count(),1);assert.equal(await page.locator('[data-guide-dim]').inputValue(),'9','free/guided mode preserves output dimension');
 await page.emulateMedia({reducedMotion:'no-preference'});await page.locator('[data-stage-restart]').click();await page.waitForFunction(()=>document.querySelector('#stage-content').dataset.animationStatus==='playing');await page.locator('[data-playback-toggle]').click();const paused=await page.locator('.matrix-detail').evaluate(c=>c.toDataURL());await page.waitForTimeout(180);assert.equal(await page.locator('.matrix-detail').evaluate(c=>c.toDataURL()),paused);await page.locator('[data-playback-toggle]').click();await settle(1);
 await page.locator('#next').click();await page.locator('[data-attention-token-choice]').selectOption('26');await settle(2);assert.equal(await page.locator('.attention-lesson').getAttribute('data-attention-query'),'26');
 const actions=await page.evaluate(()=>window.audit);assert.equal(actions.filter(a=>a==='prefill').length,1);assert.equal(actions.filter(a=>a==='append').length,0);
 for(const s of [0,1,2,3,5,6,7,8,9,10,11]){await page.locator(`[data-stage="${s}"]`).click();assert.equal(await page.locator('.attention-lesson').count(),0);}
 await page.locator('#generate').click();await page.waitForFunction(()=>!document.querySelector('#generate').disabled&&document.querySelectorAll('#generated button').length===1,{},{timeout:120000});assert.deepEqual(errors,[]);
 console.log('PASS: six computations, runtime output match, key/dimension/k, Mask/Softmax, back/replay, full QKV/Score/Mask/Weight/Value/Output, GQA, other eleven stages and real generation.');
}catch(error){console.log('STATE',await page.locator('#model-message').innerText().catch(()=>''),errors);throw error;}finally{await browser.close();}
