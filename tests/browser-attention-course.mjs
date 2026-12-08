import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir} from 'node:fs/promises';
import {ATTENTION_COURSE} from '../attention-course.js';
const {chromium}=createRequire(process.execPath)('playwright-core');
const browser=await chromium.launch({channel:'chrome',headless:true}),context=await browser.newContext({viewport:{width:1440,height:1000},reducedMotion:'no-preference'}),page=await context.newPage(),errors=[];
page.on('pageerror',e=>{errors.push(e.message);console.log('BROWSER ERROR:',e.message);});
await page.addInitScript(()=>{window.attentionAudit=[];const Original=Worker;window.Worker=class extends Original{postMessage(m,...args){window.attentionAudit.push(m.action);return super.postMessage(m,...args);}};});
const folder=process.env.SCREENSHOT_DIR||'docs/attention-course';await mkdir(folder,{recursive:true});
const settle=async n=>page.waitForFunction(n=>{const r=document.querySelector('#stage-content');return r.dataset.animationStatus==='settled'&&r.dataset.lessonStep===String(n);},n,{timeout:60000});
const shot=async name=>page.screenshot({path:`${folder}/${name}.png`});
try{
 await page.goto(process.env.LAB_URL||'http://127.0.0.1:8880/');await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:240000});
 await page.locator('[data-stage="4"]').click();await page.locator('.attention-lesson').waitFor();
 assert.ok(await page.locator('[data-attention-token]').count()>0);const tokenLabels=await page.locator('[data-attention-token]').allTextContents();assert.ok(tokenLabels.some(t=>t.includes('ID')));assert.ok(tokenLabels.some(t=>t.includes('什么')),'actual BPE tokens are not individual Chinese characters');
 await shot('01-question');await page.locator('[data-playback-speed]').selectOption('700');
 for(let n=1;n<=ATTENTION_COURSE.length;n++){
  await page.locator('#next').click();await settle(n);assert.match(await page.locator('[data-attention-title]').innerText(),new RegExp(`第 ${ATTENTION_COURSE[n-1].lesson}/9`));
  const narration=await page.locator('#transport-explanation').innerText();assert.ok(narration.includes(ATTENTION_COURSE[n-1].action));assert.ok(narration.includes(ATTENTION_COURSE[n-1].why));assert.ok(narration.includes(ATTENTION_COURSE[n-1].result));
  assert.ok(!/NaN|undefined/.test(await page.locator('.attention-lesson').innerText()));
  if(n===3){const description=await page.locator('.attention-meaning').innerText();for(const part of ['完整 Q 投影 [T,896]','K 投影 [T,128]','V 投影 [T,128]','14 个 Query Heads','2 个 KV Heads','[T,64]'])assert.ok(description.includes(part),part);assert.equal(await page.locator('.attention-qkv .matrix-view').count(),3);await shot('02-qkv-meaning');}
  if(n===7){assert.deepEqual(await page.locator('.dot-terms thead th').allTextContents(),['k','Q[i,k]','K[j,k]','乘积','累加到 k']);assert.match(await page.locator('.dot-current').innerText(),/Q\[\d+,\d+\][\s\S]*K\[\d+,\d+\]/);assert.ok(!(await page.locator('.matrix-calculation').innerText()).includes('INT8'));assert.match(await page.locator('.dot-current').innerText(),/本项乘积/);await shot('03-qk-dot');}
  if(n===11){assert.match(await page.locator('.matrix-equation strong').innerText(),/Mask/);await shot('05-causal-mask');}
  if(n===17){assert.match(await page.locator('.matrix-equation strong').innerText(),/Softmax/);await shot('06-softmax');}
  if(n===20){assert.deepEqual(await page.locator('.dot-terms thead th').allTextContents(),['k','A[i,k]','V[k,d]','乘积','累加到 k']);assert.match(await page.locator('.dot-current').innerText(),/A\[\d+,\d+\][\s\S]*V\[\d+,\d+\]/);assert.match(await page.locator('.matrix-equation strong').innerText(),/Attention Weight × V/);await shot('07-weighted-sum');}
  if(n===22){await page.locator('.attention-review').scrollIntoViewIfNeeded();await shot('08-review');}
  // Every local state supports going back and replaying without new inference.
  if(n>1){await page.locator('#previous').click();await settle(n-1);await page.locator('[data-step-restart]').click();await settle(n-1);await page.locator('#next').click();await settle(n);}
 }
 assert.equal(await page.locator('#next').isDisabled(),true);assert.equal(await page.locator('[aria-current=step]').getAttribute('data-stage'),'4');
 await page.locator('[data-attention-compare]').click();await page.locator('[data-attention-token]').last().click();await settle(23);assert.match(await page.locator('.attention-fact').innerText(),/对照 Query/);
 await page.locator('[data-attention-head]').selectOption('7');await settle(23);assert.match(await page.locator('.attention-context').innerText(),/Q8 使用共享 K2\/V2/);
 await page.locator('[data-attention-tab="aggregate"]').click();await settle(23);await page.locator('[data-output-col]').fill('9');await page.locator('[data-output-col]').press('Tab');await page.locator('.dot-final b').first().waitFor();
 assert.match(await page.locator('[data-output-coordinate]').innerText(),/,\s*9/);
 await page.locator('[data-dot-k][type=number]').fill('2');await page.locator('[data-dot-k][type=number]').press('Tab');assert.match(await page.locator('.dot-current').innerText(),/V\[2,9\]/);await page.locator('[data-full-expression] summary').click();assert.match(await page.locator('[data-full-expression] pre').innerText(),/k=2:/);assert.ok(!(await page.locator('.matrix-calculation').innerText()).includes('B[k,j]'));
 if(await page.locator('[data-inspector-close]').isVisible())await page.locator('[data-inspector-close]').click();
 for(const width of [1024,390,360]){await page.setViewportSize({width,height:900});assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);await page.locator('[data-attention-tab="softmax"]').click();await settle(23);await page.locator('.attention-context').scrollIntoViewIfNeeded();await shot(`09-explore-${width}`);}
 console.log('PASS: all 23 steps, Token/head/element selection, comparison and narrow layouts');
 // Replay a phase slowly: pause must freeze the actual Canvas frame.
 await page.setViewportSize({width:1440,height:1000});await page.locator('[data-stage-restart]').click();await settle(1);await page.locator('[data-playback-speed]').selectOption('1800');
 await page.locator('#next').click();await page.waitForFunction(()=>document.querySelector('#stage-content').dataset.animationStatus==='playing');await page.locator('[data-playback-toggle]').click();
 const canvas=page.locator('.attention-native [data-matrix-view="C"] canvas.matrix-detail'),paused=await canvas.evaluate(c=>c.toDataURL());await page.waitForTimeout(250);assert.equal(await canvas.evaluate(c=>c.toDataURL()),paused);await page.locator('[data-playback-toggle]').click();await settle(2);
 const actions=await page.evaluate(()=>window.attentionAudit);assert.equal(actions.filter(x=>x==='append').length,0);assert.equal(actions.filter(x=>x==='prefill').length,1);
 // Other stages retain their original curriculum and original workspace.
 for(const stage of [0,1,2,3,5,6,7,8,9,10,11]){await page.locator(`[data-stage="${stage}"]`).click();assert.equal(await page.locator('.attention-lesson').count(),0);assert.ok((await page.locator('#stage-content').innerText()).length>4);if(stage===3)assert.equal(await page.locator('[data-head-select]').inputValue(),'0','local Attention head does not alter the QKV teaching state');}
 await page.locator('#generate').click();await page.waitForFunction(()=>!document.querySelector('#generate').disabled&&document.querySelectorAll('#generated button').length===1,{},{timeout:120000});
 assert.deepEqual(errors,[]);console.log('PASS: nine lessons / 23 steps, real tokenizer, QKV/Score/Mask/Softmax/AV, back/replay, pause/resume, local Token/GQA head/selection/comparison, free exploration stays in stage 05, 1440/1024/390/360px, other eleven workspaces, inference isolation and real generation; no browser errors.');
}catch(error){console.log('FAIL STATE:',await page.locator('#model-message').innerText().catch(()=>''),errors);throw error;}finally{await browser.close();}
