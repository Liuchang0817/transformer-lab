// Integration acceptance against the real local model and browser Worker.
// Requires playwright-core and Chrome/Chromium; no mocked inference or network.
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir} from 'node:fs/promises';
const require=createRequire(import.meta.url);
let playwright;
try{playwright=require(process.env.PLAYWRIGHT_MODULE||'playwright-core');}
catch(error){
  if(error.code!=='MODULE_NOT_FOUND')throw error;
  playwright=createRequire(process.execPath)(process.env.PLAYWRIGHT_MODULE||'playwright-core');
}
const {chromium}=playwright;
const browser=await chromium.launch({headless:true,...(process.env.CHROME_PATH?{executablePath:process.env.CHROME_PATH}:process.platform==='win32'?{channel:'chrome'}:{})});
const output=process.env.SCREENSHOT_DIR;
if(output)await mkdir(output,{recursive:true});
const context=await browser.newContext({viewport:{width:1440,height:900},reducedMotion:'reduce'});
const page=await context.newPage(),errors=[];
page.on('pageerror',error=>errors.push(error.message));
const shot=async name=>{if(output)await page.screenshot({path:`${output}/${name}.png`});};
const layout=async()=>page.evaluate(()=>{
  const bounds=selector=>{const r=document.querySelector(selector).getBoundingClientRect();return {x:r.x,y:r.y,width:r.width,height:r.height,right:r.right,bottom:r.bottom};};
  return {width:innerWidth,height:innerHeight,overflow:document.documentElement.scrollWidth>innerWidth,workspace:bounds('.central-workspace'),visual:bounds('.visualization-scroll'),footer:bounds('.transport'),generation:bounds('.generation-dock')};
});
try{
  await page.goto(process.env.LAB_URL||'http://127.0.0.1:8765/');
  await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:240000});
  console.log('PASS: real model loaded through browser Worker');
  assert.equal(await page.locator('.stage-nav-button').count(),12);
  assert.equal(await page.locator('#position').inputValue(),'24');
  assert.equal(await page.locator('.lesson-id-row [data-lesson-token]').count(),4,'the stable text scene contains all actual tokens');
  assert.ok(await page.locator('.visualization-scroll #transport-explanation').isVisible(),'guidance belongs next to the visualization');
  const initialSteps=Number(await page.locator('#execution-controls progress').first().getAttribute('max'));
  for(let step=0;step<initialSteps;step++)await page.locator('#next').click();
  assert.match(await page.locator('#next').innerText(),/下一阶段/);
  await page.locator('[data-lesson-token="2"]').click();
  assert.equal(await page.locator('#context-inspector').isVisible(),true);
  assert.match(await page.locator('#learning-panel').innerText(),/Token ID[\s\S]*序列位置/);
  await page.locator('[data-inspector-close]').click();
  await page.locator('#next').click();
  assert.equal(await page.locator('[aria-current=step]').getAttribute('data-stage'),'1');
  assert.equal(await page.locator('.vector-view').count(),1,'embedding has a full-dimension VectorView before advancing');
  await page.locator('[data-stage="3"]').click();
  assert.equal(await page.locator('.matrix-view').count(),3);
  assert.equal(await page.locator('.teaching-scene').count(),0,'central view must not nest another flow diagram');
  await page.locator('#layer').selectOption('5');
  await page.locator('[data-head-select]').selectOption('7');
  assert.equal(await page.locator('#layer').inputValue(),'5');
  await page.locator('[data-inspector-toggle]').click();
  assert.match(await page.locator('#learning-panel').innerText(),/K2 \/ V2/);
  await page.locator('[data-inspector-close]').click();
  await page.locator('[data-matrix-tab="K"]').click();
  await page.locator('[data-inspect-output]').click();
  assert.equal(await page.locator('#context-inspector').isVisible(),true);
  assert.match(await page.locator('#learning-panel').innerText(),/K|k/);
  assert.ok(await page.locator('.component-value').isVisible(),'selected value is immediately visible');
  await page.locator('.dot-controls').waitFor();assert.ok(await page.locator('.dot-controls').isVisible(),'local multiplication is accessible');
  await shot('desktop-projection');
  await page.locator('[data-inspector-close]').click();
  await page.locator('[data-stage="4"]').click();
  await page.locator('[data-attention-mode]').click();await page.waitForFunction(()=>document.querySelector('#stage-content').dataset.animationStatus==='settled');
  assert.equal(await page.locator('.matrix-view').count(),2);
  await page.locator('[data-output-row]').fill('24');await page.locator('[data-output-row]').press('Tab');
  await page.locator('[data-output-col]').fill('25');await page.locator('[data-output-col]').press('Tab');
  await page.locator('[data-inspect-output]').click();
  assert.match(await page.locator('#learning-panel').innerText(),/未来位置.*0/);
  await page.locator('[data-inspector-tab="experiment"]').click();
  assert.ok(await page.locator('.lab-settings input').count()>0,'existing mathematical experiments remain accessible');
  await page.locator('[data-inspector-close]').click();
  for(let stage=0;stage<12;stage++){
    await page.locator(`[data-stage="${stage}"]`).click();
    assert.equal(await page.locator('#stage-content').isVisible(),true);
    assert.ok((await page.locator('#stage-content').innerText()).length>(stage===0?5:20));
    assert.ok(!/NaN|undefined/.test(await page.locator('#stage-content').innerText()),`invalid stage ${stage}`);
  }
  await page.locator('[data-stage="10"]').click();
  await shot('desktop-probability');
  const count=await page.locator('#generated button').count();
  await page.locator('#generate').click();
  await page.waitForFunction(n=>document.querySelectorAll('#generated button').length>n,count,{timeout:120000});
  await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:120000});
  assert.equal(await page.locator('[aria-current=step]').getAttribute('data-stage'),'10','real generation preserves the learning stage');
  console.log('PASS: all 12 stages, projections, causal mask, mathematical experiment, real single-token generation');
  await page.locator('#run').click();
  await page.waitForFunction(()=>document.querySelector('#run').textContent==='暂停生成');
  await page.locator('#run').click();
  await page.waitForFunction(()=>!document.querySelector('#run').textContent.includes('完成当前'),{},{timeout:120000});
  await page.locator('#transport-mode').selectOption('history');
  assert.equal(await page.locator('#replay-play').isVisible(),true);
  assert.equal(await page.locator('#generate').isVisible(),true);
  await page.locator('#transport-mode').selectOption('lesson');
  const metrics=[];
  for(const width of [1440,1024,760,390,360]){
    await page.setViewportSize({width,height:844});
    await page.locator('[data-stage="3"]').click();
    const r=await layout();
    assert.equal(r.overflow,false,`horizontal page overflow at ${width}`);
    assert.ok(r.visual.height>=90,`main visualization remains usable at ${width}: ${JSON.stringify(r)}`);
    assert.ok(r.footer.bottom<=r.height+1,`teaching controls remain in viewport at ${width}`);
    assert.ok(r.generation.bottom<=r.footer.y+1,`separate model control region at ${width}`);
    const text=await page.locator('#stage-title').evaluate(el=>parseFloat(getComputedStyle(el).fontSize));
    assert.ok(text>=23,`readable stage title at ${width}`);
    if(width<=390)assert.ok(r.visual.height>=330,`more mobile space for visualization at ${width}: ${r.visual.height}`);
    metrics.push({width,visualHeight:Math.round(r.visual.height),teachingHeight:Math.round(r.footer.height),generationHeight:Math.round(r.generation.height)});
    for(const selector of ['#previous','[data-playback-toggle]','[data-stage-restart]','#next','#generate','#run','[data-playback-speed]'])assert.ok(await page.locator(selector).isVisible(),`${selector} remains visible at ${width}`);
    await shot(`layout-${width}`);
    if(width===390)await shot('mobile-projection');
    await page.locator('[data-inspector-toggle]').click();
    assert.ok(await page.locator('[data-inspector-close]').isVisible());
    if(width===390)await shot('mobile-inspector');
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('#context-inspector').isVisible(),false);
    await page.locator('[data-nav-toggle]').click();
    assert.equal(await page.locator('#lab').getAttribute('data-nav'),'collapsed');
    await page.locator('[data-nav-toggle]').click();
    for(const stage of [0,1,4,8,10]){
      await page.locator(`[data-stage="${stage}"]`).click();
      assert.ok((await page.locator('#transport-explanation').innerText()).length>15);
      assert.equal((await layout()).overflow,false,`stage ${stage} at ${width}`);
    }
    await page.locator('#transport-mode').selectOption('history');
    assert.equal((await layout()).overflow,false,`history controls at ${width}`);
    await page.locator('#transport-mode').selectOption('lesson');
  }
  console.log('LAYOUT',JSON.stringify(metrics));
  await page.setViewportSize({width:1440,height:900});
  await page.locator('[data-stage="0"]').click();
  await shot('desktop-start');
  let shardFetches=0;
  const countShards=request=>{if(/\.bin(?:\?|$)/.test(request.url()))shardFetches++;};
  page.on('request',countShards);
  await page.reload();
  await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:240000});
  assert.equal(shardFetches,0,'reload restores real weights from Cache Storage without fetching binary shards');
  assert.equal(await page.locator('#generated button').count(),0,'reload starts an independent run');
  assert.deepEqual(errors,[]);
  console.log('PASS: continuous generation pause, history isolation, inspector/Escape, collapsible navigation, layouts 1440/1024/760/390/360, cache restore without shard fetches, no browser errors');
}finally{await browser.close();}
