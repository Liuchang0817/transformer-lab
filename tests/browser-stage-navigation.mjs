import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir} from 'node:fs/promises';
const {chromium}=createRequire(process.execPath)('playwright-core');
const browser=await chromium.launch({channel:'chrome',headless:true}),page=await browser.newPage({viewport:{width:1440,height:900},reducedMotion:'reduce'}),errors=[];
page.on('pageerror',e=>errors.push(e.message));
await page.addInitScript(()=>{window.actions=[];const Original=Worker;window.Worker=class extends Original{constructor(...args){super(...args);this.addEventListener('message',e=>{if(e.data.rows?.length>1)window.realRows=e.data.rows;});}postMessage(m,...args){window.actions.push(m.action);return super.postMessage(m,...args);}};});
const output=process.env.NAVIGATION_SCREENSHOT_DIR||'docs/bpe-navigation';await mkdir(output,{recursive:true});
const settled=async n=>page.waitForFunction(n=>document.querySelector('#stage-content').dataset.lessonStep===String(n)&&document.querySelector('#stage-content').dataset.animationStatus==='settled',n);
const shot=async name=>page.screenshot({path:`${output}/${name}.png`});
async function geometry(){const g=await page.evaluate(()=>({wide:document.documentElement.scrollWidth>innerWidth,tall:document.documentElement.scrollHeight>innerHeight+1,ffnMobile:innerWidth<=760&&Boolean(document.querySelector('.ffn-rmsnorm-lesson'))}));assert.equal(g.wide,false);if(!g.ffnMobile)assert.equal(g.tall,false);}
try{
 await page.goto(process.env.LAB_URL||'http://127.0.0.1:8880/');await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:240000});
 assert.deepEqual(await page.locator('[data-nav-main]').evaluateAll(es=>es.map(e=>+e.dataset.stage)),[0,1,2,4,7,8,9,10,11]);
 assert.deepEqual(await page.locator('[data-nav-main] .stage-number').allTextContents(),['01','02','03','04','05','06','07','08','09']);
 for(const [width,height]of [[1366,768],[1440,900],[1024,768]]){
  await page.setViewportSize({width,height});await page.locator('[data-stage="1"]').click();await page.locator('[data-stage="0"]').click();
  await page.locator('#next').click();await page.locator('#next').click();await settled(3);
  assert.match(await page.locator('h2').innerText(),/BPE 如何将字节组织成 Token/);
  assert.equal(await page.locator('.tk-symbols,.tk-rules,[data-rule-rank]').count(),0);
  assert.equal(await page.locator('.tk-tokens button').count(),4);
  await page.locator('[data-tk-token="2"]').click();assert.equal(await page.locator('[data-bpe-fragment]').innerText(),'「什么」');
  const bounds=await page.locator('.tk-main').boundingBox();for(const el of await page.locator('.tk-bpe-role,.tk-bpe-result').all()){const b=await el.boundingBox();assert.ok(b.y>=bounds.y-1&&b.y+b.height<=bounds.y+bounds.height+1,'all three BPE teaching parts are visible');}
  await geometry();await shot(`bpe-${width}x${height}`);
  await page.locator('#next').click();await settled(4);assert.equal(await page.locator('[data-tk-token="2"]').getAttribute('aria-pressed'),'true');
  await page.locator('#previous').click();await settled(3);assert.equal(await page.locator('[data-bpe-fragment]').innerText(),'「什么」');
 }
 await page.setViewportSize({width:1440,height:900});await page.locator('[data-stage="2"]').click();
 for(let n=2;n<=3;n++){await page.locator('#next').click();await settled(n);}
 await page.locator('#next').click();await settled(1);assert.equal(await page.locator('[data-stage="4"]').getAttribute('aria-current'),'step');
 assert.equal(await page.locator('[data-attention-page]').count(),6);assert.equal(await page.locator('[data-attention-page="2"]').isDisabled(),true);
 const token=await page.locator('[data-attention-token-choice] option').nth(2).getAttribute('value');
 await page.locator(`[data-attention-token="${token}"]`).click();await settled(1);await page.locator('[data-attention-head]').selectOption('7');await settled(1);
 await page.locator('#next').click();await settled(2);await page.locator('#layer').selectOption('3');await settled(2);
 assert.equal(await page.locator('[data-attention-head]').inputValue(),'7');assert.equal(await page.locator('[data-attention-token-choice]').inputValue(),token);
 await page.locator('[data-attention-page="1"]').click();await settled(1);await page.locator('[data-attention-page="2"]').click();await settled(2);
 assert.equal(await page.locator('[data-attention-page="2"]').getAttribute('aria-current'),'page');
 for(let n=3;n<=6;n++){await page.locator('#next').click();await settled(n);}
 assert.equal(await page.locator('#step-count').innerText(),'04 / 9');
 await shot('navigation-attention-1440x900');
 const stable=await page.locator('.attention-guide').innerHTML();await page.waitForTimeout(600);assert.equal(await page.locator('.attention-guide').innerHTML(),stable);
 const originalValues=await page.locator('[data-role="ResidualOutput"]').evaluateAll(es=>es.map(e=>e.dataset.rawValue));
 await page.locator('#next').click();assert.equal(await page.locator('[data-stage="7"]').getAttribute('aria-current'),'step');
 assert.equal(await page.locator('#step-count').innerText(),'05 / 9');assert.match(await page.locator('.stage-overline').innerText(),/STAGE 05 \/ 9/);
 assert.equal(await page.locator('[data-stage="4"]').getAttribute('data-completed'),'true');assert.equal(await page.locator('#position').inputValue(),token);assert.equal(await page.locator('#layer').inputValue(),'3');assert.equal(await page.locator('#previous').isEnabled(),true);
 await shot('navigation-ffn-1440x900');await geometry();
 await page.locator('#previous').click();await settled(6);assert.equal(await page.locator('[data-attention-head]').inputValue(),'7');assert.equal(await page.locator('[data-attention-token-choice]').inputValue(),token);assert.equal(await page.locator('#layer').inputValue(),'3');
 assert.deepEqual(await page.locator('[data-role="ResidualOutput"]').evaluateAll(es=>es.map(e=>e.dataset.rawValue)),originalValues);
 assert.equal(await page.locator('[aria-label="Attention 教学进度"]').getAttribute('value'),'6');
 await page.locator('#previous').click();await settled(5);await page.locator('#next').click();await settled(6);
 await page.locator('[data-attention-page="3"]').click();await settled(3);await page.locator('[data-stage="7"]').click();await page.locator('#previous').click();await settled(3);assert.equal(await page.locator('[data-attention-page="3"]').getAttribute('aria-current'),'page');
 for(const stage of [3,5,6]){if(!(await page.locator('.attention-compute-routes').evaluate(el=>el.open)))await page.locator('.attention-compute-routes summary').click();await page.locator(`[data-nav-compute][data-stage="${stage}"]`).click();assert.equal(await page.locator('#stage-content').getAttribute('data-lesson-stage'),String(stage));assert.equal(await page.locator('#step-count').innerText(),'04 / 9');assert.equal(await page.locator('[data-nav-main][data-stage="4"]').getAttribute('aria-current'),'step');}
 const audit=await page.evaluate(()=>window.actions);assert.equal(audit.filter(a=>a==='prefill').length,1);assert.equal(audit.filter(a=>a==='append').length,0);
 for(const width of [1024,390]){await page.setViewportSize({width,height:768});await page.locator('[data-nav-main][data-stage="7"]').click();await geometry();}
 assert.deepEqual(errors,[]);console.log('PASS: nine mapped stages / original IDs, real BPE results and one-click 3↔4, RMSNorm→Attention→FFN, six page navigation/progress, FFN back to tracked Attention page, Layer/Token/Head and exact output retained, legacy optional routes, no repeated Prefill/Append, desktop/mobile layouts.');
}finally{await browser.close();}
