import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir} from 'node:fs/promises';
import {LESSONS} from '../lesson-curriculum.js';
let pw;try{pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||'playwright-core');}catch{pw=createRequire(process.execPath)(process.env.PLAYWRIGHT_MODULE||'playwright-core');}
const browser=await pw.chromium.launch({channel:'chrome',headless:true}),ctx=await browser.newContext({viewport:{width:1440,height:1000},reducedMotion:'no-preference'}),page=await ctx.newPage(),errors=[];
page.on('pageerror',e=>errors.push(e.message));
await page.addInitScript(()=>{
  window.lessonAudit={actions:[],failRope:false};const Original=Worker;
  window.Worker=class extends Original{postMessage(message,...rest){window.lessonAudit.actions.push(message.action);if(message.action==='inspectRope'&&window.lessonAudit.failRope){window.lessonAudit.failRope=false;setTimeout(()=>this.dispatchEvent(new MessageEvent('message',{data:{request:message.request,error:'test read failure'}})),0);return;}return super.postMessage(message,...rest);}};
});
const output=process.env.SCREENSHOT_DIR;if(output)await mkdir(output,{recursive:true});
const shot=async name=>{if(output)await page.screenshot({path:`${output}/${name}.png`});};
const stage=async n=>{if(await page.locator(`[data-stage="${n}"]`).getAttribute("aria-current")==="step")await page.locator(`[data-stage="${(n+1)%12}"]`).click();await page.locator(`[data-stage="${n}"]`).click();await page.waitForFunction(()=>document.querySelector('#stage-content').dataset.animationStatus==='idle');};
const settle=async n=>page.waitForFunction(n=>{const el=document.querySelector('#stage-content');return el.dataset.lessonStep===String(n)&&el.dataset.animationStatus==='settled';},n,{timeout:60000});
const next=async n=>{await page.locator('#next').click();await settle(n);};
try{
 await page.goto(process.env.LAB_URL||'http://127.0.0.1:8880/');await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:240000});
 await page.locator('[data-playback-speed]').selectOption('700');
 let checked=0;
 for(let s=0;s<12;s++){
  await stage(s);assert.ok((await page.locator('#stage-content').innerText()).length>(s===0?5:20));
  for(let n=1;n<=LESSONS[s].length;n++){
   await next(n);checked++;
   const explanation=await page.locator('#transport-explanation').innerText();
   assert.ok(explanation.includes('正在发生')&&explanation.includes('为什么')&&explanation.includes('得到了什么'));
   assert.ok(explanation.includes(LESSONS[s][n-1].action));
   assert.ok(!/NaN|undefined/.test(await page.locator('#stage-content').innerText()),`invalid data at ${s}/${n}`);
   if(s===3&&n===5){await page.locator('.visualization-scroll').evaluate(el=>el.scrollTop=0);await shot('qkv-matrices');}
   if(s===5)assert.match(await page.locator('.matrix-equation strong').innerText(),n<=7?/row Softmax/:/Attention Weight × V/);
   if(s===3&&n===7){await page.locator('.matrix-calculation').scrollIntoViewIfNeeded();await shot('qkv-products');}
   if(s===3&&n===8){assert.match(await page.locator('.matrix-lesson-readout').innerText(),/Σ/);await shot('qkv-accumulation');}
   if(s===3&&n===14){assert.equal(await page.locator('.rope-lesson-plane').getAttribute('data-progress'),'1');await page.locator('.rope-lesson-plane').scrollIntoViewIfNeeded();await shot('rope-real-rotation');}
   if(s===4&&n===10){await page.locator('.operation-matrices').scrollIntoViewIfNeeded();await shot('attention-causal-mask');}
   if(s===5&&n===6){assert.match(await page.locator('.matrix-lesson-readout').innerText(),/实际权重/);await shot('attention-softmax');}
   if(s===5&&n===13){await page.locator('.matrix-calculation').scrollIntoViewIfNeeded();await shot('aggregation-sum');}
   if(s===8&&n===6){assert.equal(await page.locator('.silu-lesson-curve').getAttribute('data-progress'),'1');await page.locator('.silu-lesson-curve').scrollIntoViewIfNeeded();await shot('swiglu-silu');}
   if(s===10&&n===12){assert.match(await page.locator('.sampling-summary').innerText(),/教学预览/);}
  }
  console.log(`PASS: stage ${s+1}, ${LESSONS[s].length} real-data microsteps`);
  const before=await page.locator('#stage-content').innerText();await page.locator('#previous').click();await settle(LESSONS[s].length-1);assert.notEqual(await page.locator('#stage-content').innerText(),before,'previous restores the previous operation');
  await page.locator('[data-step-restart]').click();await settle(LESSONS[s].length-1);
  await page.locator('#next').click();await settle(LESSONS[s].length);
  if(s<11){await page.locator('#next').click();assert.equal(await page.locator('[aria-current=step]').getAttribute('data-stage'),String(s+1));}
 }
 const actions=await page.evaluate(()=>window.lessonAudit.actions);assert.equal(actions.filter(a=>a==='prefill').length,1);assert.equal(actions.filter(a=>a==='append').length,0,'112 teaching steps never run model inference');
 // Pause freezes the same Canvas frame and numerical selection, then resumes.
 await stage(3);await page.locator('[data-playback-speed]').selectOption('1800');
 for(let n=1;n<7;n++)await next(n);
 await page.locator('#next').click();await page.waitForFunction(()=>document.querySelector('#stage-content').dataset.animationStatus==='playing');
 await page.waitForTimeout(160);await page.locator('[data-playback-toggle]').click();
 assert.equal(await page.locator('#stage-content').getAttribute('data-animation-status'),'paused');
 const paused=await page.locator('#stage-content').getAttribute('data-animation-progress'),coordinates=await page.locator('[data-output-coordinate]').innerText();
 const image=await page.locator('[data-matrix-view="C"] canvas.matrix-detail').evaluate(c=>c.toDataURL());
 await page.waitForTimeout(250);assert.equal(await page.locator('#stage-content').getAttribute('data-animation-progress'),paused);assert.equal(await page.locator('[data-matrix-view="C"] canvas.matrix-detail').evaluate(c=>c.toDataURL()),image);
 await page.locator('[data-learning-depth="derivation"]').click();assert.equal(await page.locator('[data-output-coordinate]').innerText(),coordinates);
 if(await page.locator('#context-inspector').isVisible())await page.locator('[data-inspector-close]').click();
 await page.locator('[data-playback-toggle]').click();await settle(7);
 await page.locator('[data-step-restart]').click();await page.waitForFunction(()=>Number(document.querySelector('#stage-content').dataset.animationProgress)<1);await settle(7);
 // Rapid input: latest explicit step wins; stage/layer/head/token changes cancel it.
 await stage(3);for(let i=0;i<5;i++)await page.locator('#next').click();await settle(5);
 await page.locator('#next').click();await page.locator('#layer').selectOption('1');assert.equal(await page.locator('#stage-content').getAttribute('data-animation-status'),'idle');
 await page.locator('#next').click();await page.locator('[data-head-select]').selectOption('7');assert.equal(await page.locator('#stage-content').getAttribute('data-animation-status'),'idle');
 await page.locator('#next').click();await page.locator('#position').selectOption('26');assert.equal(await page.locator('#stage-content').getAttribute('data-animation-status'),'idle');
 await page.locator('#next').click();await stage(4);await page.waitForTimeout(200);assert.equal(await page.locator('#stage-content').getAttribute('data-animation-status'),'idle');
 // Explicit Worker read failure never invents a rotation; replay retries it.
 await stage(3);await page.locator('.playback-options summary').click();await page.locator('[data-reduced-motion]').check();await page.locator('.playback-options summary').click();
 for(let n=1;n<=12;n++)await next(n);
 await page.evaluate(()=>window.lessonAudit.failRope=true);await page.locator('#next').click();await page.waitForFunction(()=>document.querySelector('#stage-content').dataset.animationStatus==='error');assert.match(await page.locator('#transport-explanation').innerText(),/读取未完成/);
 await page.locator('[data-step-restart]').click();await settle(13);await next(14);
 // Narrow control paths and reduced-motion endpoints.
 for(const width of [390,360]){await page.setViewportSize({width,height:900});await stage(5);await next(1);assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);assert.ok(await page.locator('[data-step-restart]').isVisible());await shot(`teaching-${width}`);}
 // A real generation still works independently, and cache playback uses real data.
 await page.setViewportSize({width:1440,height:1000});await stage(11);await page.locator('#generate').click();await page.waitForFunction(()=>document.querySelectorAll('#generated button').length===1&&!document.querySelector('#generate').disabled,{},{timeout:120000});
 for(let n=1;n<=8;n++)await next(n);
 await page.locator('#previous').click();await settle(7);assert.equal(await page.locator('.lesson-kv-records .matrix-view').count(),2);await shot('actual-kv-cache');
 assert.deepEqual(errors,[]);console.log(`PASS: ${checked} microsteps, back/replay, pause/resume identical frame, rapid clicks, context/depth changes, Worker failure/retry, reduced motion, 390/360 layouts, inference isolation, real generation and real K/V playback; no browser errors.`);
}finally{await browser.close();}
