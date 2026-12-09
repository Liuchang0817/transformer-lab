import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir} from 'node:fs/promises';
let pw;try{pw=createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE||'playwright-core');}catch{pw=createRequire(process.execPath)(process.env.PLAYWRIGHT_MODULE||'playwright-core');}
const browser=await pw.chromium.launch({headless:true,...(process.env.CHROME_PATH?{executablePath:process.env.CHROME_PATH}:{channel:'chrome'})});
const ctx=await browser.newContext({viewport:{width:1440,height:1000},reducedMotion:'reduce'}),page=await ctx.newPage(),errors=[];
page.on('pageerror',error=>errors.push(error.message));
await page.addInitScript(()=>{
  window.matrixAudit={requests:[],replies:[],config:null};
  const Original=window.Worker;
  window.Worker=class extends Original{
    constructor(...args){super(...args);this.addEventListener('message',({data})=>{if(data.tensorConfig)window.matrixAudit.config=data.tensorConfig;if(data.tensor)window.matrixAudit.replies.push({shape:data.tensor.shape,cells:data.tensor.values.length,mode:data.tensor.aggregation?'overview':'slice'});});}
    postMessage(data,...args){window.matrixAudit.requests.push({action:data.action,query:data.action==='inspectTensor'?data.ids[0]:null});return super.postMessage(data,...args);}
  };
});
const output=process.env.SCREENSHOT_DIR;if(output)await mkdir(output,{recursive:true});
const shot=async name=>{if(output)await page.screenshot({path:`${output}/${name}.png`});};
const stage=async n=>{await page.locator(`[data-stage="${n}"]`).click();if(n===4)await page.locator('.attention-lesson').waitFor();else if(n>=1&&n<=9)await page.locator(`[data-matrix-stage="${n}"]`).waitFor();};
const change=async(selector,value)=>{await page.locator(selector).fill(String(value));await page.locator(selector).press('Tab');};
const close=async()=>{if(await page.locator('#context-inspector').isVisible())await page.locator('[data-inspector-close]').click();};
const proof=async()=>{await page.locator('.dot-final b').first().waitFor({timeout:60000});return page.locator('.dot-final').innerText();};
const choose=async(row,col)=>{await change('[data-output-row]',row);await change('[data-output-col]',col);};
const position=async key=>({row:await page.locator(`[data-matrix-view="${key}"] [data-matrix-row]`).inputValue(),col:await page.locator(`[data-matrix-view="${key}"] [data-matrix-col]`).inputValue()});
const capture=async name=>{await page.locator('.visualization-scroll').evaluate(el=>el.scrollTop=0);await shot(name);};
try{
  await page.goto(process.env.LAB_URL||'http://127.0.0.1:8877/');
  await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:240000});
  const config=await page.evaluate(()=>window.matrixAudit.config);assert.equal(config.width,896);assert.equal(config.heads,14);assert.equal(config.kvHeads,2);
  console.log('PASS: real model/metadata loaded');
  await stage(3);await proof();
  assert.equal(await page.locator('.matrix-view').count(),3);assert.equal(await page.locator('canvas').count(),6);
  await choose(26,81);await proof();
  await page.waitForFunction(()=>document.querySelector('[data-matrix-view="A"] [data-matrix-row]').value==='26'&&document.querySelector('[data-matrix-view="B"] [data-matrix-col]').value==='81');
  assert.deepEqual(await position('A'),{row:'26',col:'0'});assert.deepEqual(await position('B'),{row:'0',col:'81'});
  await change('input[type=number][data-dot-k]',895);
  assert.deepEqual(await position('A'),{row:'26',col:'895'});assert.deepEqual(await position('B'),{row:'895',col:'81'});
  assert.equal(await page.locator('[data-head-select]').inputValue(),'1');
  await page.locator('[data-inspect-output]').click();
  assert.match(await page.locator('#learning-panel').innerText(),/A 第 26 行 × B 第 81 列/);
  await capture('qkv-projection');await close();
  await page.locator('.matrix-calculation').scrollIntoViewIfNeeded();await shot('qkv-dot-product');
  await proof();await page.locator('[data-full-expression] summary').click();await page.waitForFunction(()=>document.querySelector('[data-full-expression] pre')?.textContent.includes('k=895'));
  await page.locator('[data-matrix-tab="K"]').click();await proof();
  assert.match(await page.locator('[data-matrix-view="B"] .matrix-header').innerText(),/896, 128/);
  await page.locator('[data-matrix-tab="V"]').click();await proof();
  await page.locator('[data-matrix-tab="Q"]').click();await proof();await close();
  // Direct canvas element selection and overview rectangular selection.
  const canvas=page.locator('[data-matrix-view="C"] .matrix-detail');await canvas.scrollIntoViewIfNeeded();
  const rect=await canvas.boundingBox();await page.mouse.click(rect.x+40+72*1.5,rect.y+24+14);await proof();
  assert.equal(await page.locator('#context-inspector').isVisible(),true);await close();
  const overview=page.locator('[data-matrix-view="A"] .matrix-overview');await overview.scrollIntoViewIfNeeded();const box=await overview.boundingBox();
  await page.mouse.move(box.x+box.width*.2,box.y+box.height*.3);await page.mouse.down();await page.mouse.move(box.x+box.width*.7,box.y+box.height*.7,{steps:8});await page.mouse.up();
  assert.match(await page.locator('[data-matrix-view="A"] .matrix-range').innerText(),/框选/);
  await page.locator('[data-matrix-view="A"] [data-zoom-selection]').click();assert.match(await page.locator('[data-matrix-view="A"] .matrix-range').innerText(),/框选/);
  await page.locator('[data-matrix-view="A"] [data-matrix-zoom]').selectOption('2');
  await page.locator('[data-matrix-view="A"] [data-reset-region]').click();await close();
  const selection=await page.locator('[data-output-coordinate]').innerText();
  await page.locator('[data-learning-depth="calculation"]').click();assert.equal(await page.locator('[data-output-coordinate]').innerText(),selection,'display depth preserves selection');
  await stage(4);await page.locator('[data-attention-mode]').click();await page.waitForFunction(()=>document.querySelector('#stage-content').dataset.animationStatus==='settled');await page.locator('[data-attention-head]').selectOption('7');await page.waitForFunction(()=>document.querySelector('#stage-content').dataset.animationStatus==='settled');
  await choose(24,25);await page.locator('[data-inspect-output]').click();
  const attention=await page.locator('#learning-panel').innerText();assert.match(attention,/Q8 → K2\/V2/);assert.match(attention,/未来位置.*权重 0/);
  await capture('attention-softmax');await close();
  await page.locator('[data-matrix-tab="score"]').click();await proof();
  assert.match(await page.locator('.matrix-equation').innerText(),/Q × Kᵀ/);
  await page.locator('[data-matrix-tab="scale"]').click();assert.match(await page.locator('.element-equation').innerText(),/√64/);
  await page.locator('[data-matrix-tab="mask"]').click();assert.match(await page.locator('.element-equation').innerText(),/−∞/);
  await page.locator('[data-matrix-tab="transpose"]').click();assert.match(await page.locator('[data-matrix-view="C"] .matrix-header').innerText(),/64, 33/);
  await stage(5);await page.locator('[data-head-select]').selectOption('13');await choose(26,17);await proof();
  assert.match(await page.locator('.dot-controls input[type=number]').getAttribute('max'),/32/);
  await change('input[type=number][data-dot-k]',10);await page.locator('[data-inspect-output]').click();
  assert.match(await page.locator('#learning-panel').innerText(),/Q14 → K2\/V2/);
  await capture('attention-aggregation');await close();
  await stage(8);await choose(25,1234);
  assert.match(await page.locator('.matrix-equation').innerText(),/SiLU\(Gate\) ⊙ Up/);assert.match(await page.locator('[data-matrix-view="C"] .matrix-header').innerText(),/33, 4864/);
  await page.locator('[data-inspect-output]').click();await capture('swiglu-gating');await close();
  for(const tab of ['gate','up','down']){await page.locator(`[data-matrix-tab="${tab}"]`).click();await proof();}
  await page.locator('[data-matrix-tab="residual"]').click();assert.match(await page.locator('.element-equation').innerText(),/\+/);
  await stage(6);await proof();await page.locator('[data-matrix-tab="residual"]').click();assert.match(await page.locator('.matrix-equation').innerText(),/R = X \+ O/);
  await stage(2);assert.equal(await page.locator('.vector-view').count(),2);await change('[data-output-col]',63);assert.match(await page.locator('.element-equation').innerText(),/y\[63\]/);
  await stage(3);await page.locator('[data-matrix-tab="rope"]').click();assert.equal(await page.locator('.vector-view').count(),4);await change('[data-output-col]',40);assert.match(await page.locator('.element-equation').first().innerText(),/\[8, 40\]/);
  await stage(1);assert.match(await page.locator('[data-matrix-view="A"] .matrix-header').innerText(),/151936, 896/);
  await choose(56568,17);await page.locator('[data-matrix-view="A"] .matrix-overview').waitFor();
  await page.waitForFunction(()=>!document.querySelector('[data-matrix-view="A"] [data-overview-status]').textContent.includes('正在读取'),{},{timeout:90000});
  await page.locator('[data-inspect-output]').click();assert.match(await page.locator('#learning-panel').innerText(),/INT8/);await capture('embedding-lookup');await close();
  await stage(9);await proof();await page.locator('[data-matrix-tab="norm"]').click();assert.equal(await page.locator('.vector-view').count(),2);
  const audit=await page.evaluate(()=>window.matrixAudit);assert.ok(audit.replies.every(r=>r.cells<=65536));
  assert.equal(audit.requests.filter(r=>r.action==='prefill').length,1);assert.equal(audit.requests.filter(r=>r.action==='append').length,0,'all matrix inspection leaves inference untouched');
  console.log('PASS: Q/K/V and transpose, full dot expression and k navigation, canvas clicks/region zoom, configurable GQA, true Attention/Mask/Softmax, A×V, SwiGLU/FFN, residual, VectorView/RoPE, full embedding and LM Head, bounded read-only worker requests');
  for(const width of [1440,1024,390,360]){
    await close();await page.setViewportSize({width,height:900});await stage(3);await page.locator('[data-matrix-tab="Q"]').click();await proof();
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false,`page overflow at ${width}`);
    assert.ok(await page.locator('#next').isVisible());assert.ok(await page.locator('#generate').isVisible());
    await change('[data-output-col]',81);await proof();await page.locator('[data-inspect-output]').click();assert.ok(await page.locator('#context-inspector').isVisible());
    await page.keyboard.press('Escape');assert.equal(await page.locator('#context-inspector').isVisible(),false);
    await capture(`matrix-layout-${width}`);
  }
  await page.setViewportSize({width:1440,height:1000});await close();await stage(11);
  const n=await page.locator('#generated button').count();await page.locator('#generate').click();await page.waitForFunction(n=>document.querySelectorAll('#generated button').length>n,n,{timeout:120000});
  await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:120000});
  await page.locator('#transport-mode').selectOption('history');await page.locator('#round').selectOption('1');await page.locator('#transport-mode').selectOption('lesson');
  await stage(5);await proof();assert.match(await page.locator('[data-matrix-view="A"] .matrix-header').innerText(),/34, 34/);
  assert.deepEqual(errors,[]);
  console.log(`PASS: layouts 1440/1024/390/360, drawers and controls, actual generation after matrix inspection and updated 34×34 matrix; ${audit.replies.length} bounded tensor replies, zero browser errors`);
}finally{await browser.close();}
