import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir} from 'node:fs/promises';
const {chromium}=createRequire(process.execPath)('playwright-core');
const browser=await chromium.launch({channel:'chrome',headless:true}),ctx=await browser.newContext({viewport:{width:1440,height:900},reducedMotion:'no-preference'}),page=await ctx.newPage(),errors=[];
page.on('pageerror',e=>{errors.push(e.message);console.log('BROWSER ERROR',e.message);});
await page.addInitScript(()=>{window.audit=[];const Original=Worker;window.Worker=class extends Original{constructor(...args){super(...args);this.addEventListener('message',e=>{if(e.data.rows?.length>1)window.realRows=e.data.rows;});}postMessage(m,...args){window.audit.push(m.action);return super.postMessage(m,...args);}};});
const output=process.env.SCREENSHOT_DIR||'docs/attention-manual';await mkdir(output,{recursive:true});
const settle=async step=>page.waitForFunction(n=>{const r=document.querySelector('#stage-content');return r.dataset.animationStatus==='settled'&&r.dataset.lessonStep===String(n);},step,{timeout:60000});
const shot=async name=>page.screenshot({path:`${output}/${name}.png`});
async function enter(){await page.locator('[data-stage="0"]').click();await page.locator('[data-stage="4"]').click();await page.waitForSelector('.attention-guide');while(+(await page.locator('.attention-guide').getAttribute('data-guide-step'))>1){const n=+(await page.locator('.attention-guide').getAttribute('data-guide-step'));await page.locator('#previous').click();await settle(n-1);}await settle(1);}
const geometry=()=>page.evaluate(()=>{
 const r=s=>{const b=document.querySelector(s).getBoundingClientRect();return {left:b.left,right:b.right,top:b.top,bottom:b.bottom,height:b.height,width:b.width};};
 const v=document.querySelector('.visualization-scroll'),a=document.querySelector('.attention-native'),step=+document.querySelector('.attention-guide').dataset.guideStep;
 return {pageOverflow:document.documentElement.scrollWidth>innerWidth||document.documentElement.scrollHeight>innerHeight+1,viewport:r('.visualization-scroll'),caption:r('.guide-caption'),formula:r('.guide-formula'),question:r(step===1?'.qkv-page-title':step===2?'.score-page-title':step===4?'.softmax-page-title':step===5?'.value-page-title':step===6?'.heads-page-title':'.attention-guide h2'),result:r('.guide-result'),range:r([3,4].includes(step)?'.guide-comparison':'.guide-diagram'),footer:r('.transport'),scroll:v.scrollTop,overflow:v.scrollHeight>v.clientHeight+2||a.scrollHeight>a.clientHeight+2,font:parseFloat(getComputedStyle(document.querySelector('.guide-caption')).fontSize)};
});
async function actualCells(){
 const cells=await page.evaluate(()=>{
  const q=+document.querySelector('[data-attention-token-choice]').value,h=+document.querySelector('[data-attention-head]').value,l=+document.querySelector('#layer').value,layer=window.realRows[q].layers[l],D=layer.q.length/document.querySelector('[data-attention-head]').options.length,kv=Math.floor(h/(layer.q.length/layer.k.length)),first=!!document.querySelector('.qkv-flow');
  return [...document.querySelectorAll('.guide-diagram [data-raw-value],.guide-comparison [data-comparison-value],.guide-result [data-raw-value]')].map(e=>{
   const {role,position,dim,head:sourceHead,feature,rawValue,comparisonValue}=e.dataset,j=+(position??q),d=+(dim??0);let expected;
   if(role==='Q')expected=layer[first?'qRaw':'q'][h*D+d];
   if(role==='K'||role==='V')expected=window.realRows[j].layers[l][role==='K'&&first?'kRaw':role.toLowerCase()][kv*D+d];
   if(role==='HeadOutput')expected=layer.mixed[(+sourceHead)*D+d];
   if(role==='Concat')expected=layer.mixed[+feature];
   if(role==='ResidualInput')expected=layer.input[d];
   if(role==='ResidualOutput')expected=layer.residual[d];
   if(role==='Projected')expected=layer.projected[d];
   if(role==='A')expected=layer.weights[h][j]??0;
   if(role==='H'||role==='SelectedOutput')expected=layer.mixed[h*D+d];
   if(role==='Contribution'){expected=(layer.weights[h][j]??0)*window.realRows[j].layers[l].v[kv*D+d];if(expected===0)expected=0;}
   if(['Score','RawScore','Masked','Centered','Exp'].includes(role)){
    const scores=window.realRows.map((r,j)=>{let raw=0;for(let k=0;k<D;k++)raw+=layer.q[h*D+k]*r.layers[l].k[kv*D+k];return {raw,scaled:Math.fround(raw/Math.sqrt(D)),j};});
    const masked=scores.map(s=>s.j>q?-Infinity:s.scaled),max=Math.max(...masked),center=masked[j]-max;
    expected=role==='RawScore'?scores[j].raw:role==='Score'?document.querySelector('.guide-formula mfrac')?scores[j].scaled:scores[j].raw:role==='Masked'?masked[j]:role==='Centered'?center:Math.exp(center);
    if(role==='Score'&&document.querySelector('.mask-comparison'))expected=scores[j].scaled;
   }
   return {role,displayed:rawValue!==undefined?+rawValue:+comparisonValue,expected};
  });
 });
 for(const cell of cells)assert.equal(cell.displayed,cell.expected,`real Worker source ${JSON.stringify(cell)}`);
 if(await page.locator('.av-lesson').count()){
  const check=await page.evaluate(()=>{
   const q=+document.querySelector('[data-attention-token-choice]').value,h=+document.querySelector('[data-attention-head]').value,l=+document.querySelector('#layer').value,d=+document.querySelector('[data-guide-dim]').value,layer=window.realRows[q].layers[l],D=layer.q.length/document.querySelector('[data-attention-head]').options.length,kv=Math.floor(h/(layer.q.length/layer.k.length));
   let sum=0;for(let k=0;k<window.realRows.length;k++)sum+=(layer.weights[h][k]??0)*window.realRows[k].layers[l].v[kv*D+d];
   return {sum,actual:layer.mixed[h*D+d],shownSum:+document.querySelector('[data-value-sum]').dataset.valueSum,shownOutput:+document.querySelector('[data-value-output]').dataset.valueOutput,key:+document.querySelector('.av-selected-row').dataset.valueRow,selectedWeight:+document.querySelector('.av-weight-row [aria-pressed=true]').dataset.slideTerm};
  });
  assert.equal(check.shownSum,check.sum);assert.equal(check.shownOutput,check.actual);assert.equal(Math.fround(check.sum),check.actual);assert.equal(check.key,check.selectedWeight);
 }
 if(await page.locator('.softmax-lesson').count()){
  const row=await page.evaluate(()=>{
   const q=+document.querySelector('[data-attention-token-choice]').value,h=+document.querySelector('[data-attention-head]').value,l=+document.querySelector('#layer').value,layer=window.realRows[q].layers[l],d=layer.q.length/document.querySelector('[data-attention-head]').options.length,kv=Math.floor(h/(layer.q.length/layer.k.length));
   const masked=window.realRows.map((r,j)=>{let s=0;for(let k=0;k<d;k++)s+=layer.q[h*d+k]*r.layers[l].k[kv*d+k];return j>q?-Infinity:Math.fround(s/Math.sqrt(d));});
   const max=Math.max(...masked),denominator=masked.reduce((s,x)=>s+Math.exp(x-max),0),sum=Array.from(layer.weights[h]).reduce((s,x)=>s+x,0);
   return {max,denominator,sum,shownMax:+document.querySelector('[data-softmax-max]').dataset.softmaxMax,shownDenominator:+document.querySelector('[data-softmax-denominator]').dataset.softmaxDenominator,shownSum:+document.querySelector('[data-softmax-sum]').dataset.softmaxSum,selected:[...document.querySelectorAll('[data-softmax-stage] button[aria-pressed=true]')].map(e=>+e.dataset.softmaxCell)};
  });
  assert.equal(row.shownMax,row.max);assert.equal(row.shownDenominator,row.denominator,'denominator uses all valid positions, not the visible window');assert.equal(row.shownSum,row.sum);assert.ok(Math.abs(row.sum-1)<1e-6);assert.equal(row.selected.length,4);assert.ok(row.selected.every(j=>j===row.selected[0]),'all four stages highlight the same Key');
 }

}
try{
 await page.goto(process.env.LAB_URL||'http://127.0.0.1:8880/');await page.waitForFunction(()=>document.querySelector('[data-nav-main]')&&!document.querySelector('#generate').disabled,{},{timeout:240000});await enter();
 const initialToken=await page.locator('[data-attention-token-choice]').inputValue(),T=await page.evaluate(()=>window.realRows.length);
 for(const [width,height]of [[1366,768],[1440,900],[1024,768],[390,844],[360,844]]){
  await page.setViewportSize({width,height});await enter();assert.ok(await page.locator('#previous').isDisabled());
  for(let n=1;n<=6;n++){
   if(n>1){await page.locator('#next').click();await settle(n);}
   assert.equal(await page.locator('[data-attention-token-choice]').inputValue(),initialToken);
   for(const selector of ['[data-playback-toggle]','[data-step-restart]','[data-stage-restart]','.transport-mode-label','.transport-caption'])assert.equal(await page.locator(selector).isVisible(),false,`${selector} removed in Attention only`);
   if(n===1){assert.equal(await page.locator('.slide-role').count(),3);for(const role of ['Q','K','V'])assert.equal(await page.locator(`.slide-role [data-role="${role}"]`).count(),5);}
   if(n===2){assert.equal(await page.locator('.slide-operation [data-role="Q"]').count(),6);assert.equal(await page.locator('.score-row [data-role="Score"]').count(),T);assert.equal(await page.locator('.score-keys thead th').count(),7);}
   if(n===3){assert.equal(await page.locator('.mask-pair .matrix-view').count(),2);for(const shape of await page.locator('.mask-pair .matrix-header code').allTextContents())assert.equal(shape,`[${T}, ${T}]`);assert.equal(await page.locator('.mask-future-note').isVisible(),true);}
   if(n===4){
    assert.equal(await page.locator('[data-softmax-stage]').count(),4);assert.equal(await page.locator('.softmax-key-steps>li').count(),4);
    for(const role of ['Masked','Centered','Exp','A'])assert.deepEqual(await page.locator(`[data-softmax-stage="${role}"] [data-position]`).evaluateAll(es=>es.map(e=>+e.dataset.position)),Array.from({length:T},(_,j)=>j));
    assert.ok(Math.abs(+(await page.locator('[data-softmax-sum]').getAttribute('data-softmax-sum'))-1)<1e-6);assert.match(await page.locator('.softmax-window-note').innerText(),/局部窗口不重新归一化/);
   }
   if(n===5){assert.equal(await page.locator('.av-output-prefix [data-role="H"]').count(),5);assert.equal(await page.locator('[data-value-row]').count(),T);assert.equal(await page.locator('.av-weight-row [data-role="A"]').count(),T);assert.ok(await page.locator('.av-selected-row').count()===1);assert.equal(await page.locator('.av-source-table [data-role="V"]').count(),T*3);}
   if(n===6){const heads=await page.locator('[data-attention-head] option').count();assert.equal(await page.locator('.mh-head-list>button').count(),heads);assert.equal(await page.locator('.mh-concat-strip>button').count(),heads);assert.equal(await page.locator('.mh-before-after [data-role="ResidualInput"]').count(),5);assert.equal(await page.locator('.mh-before-after [data-role="ResidualOutput"]').count(),5);assert.equal(await page.locator('.attention-flow').count(),0);assert.equal(await page.locator('#next').isEnabled(),true);}
   await actualCells();
   const g=await geometry();assert.equal(g.pageOverflow,false,JSON.stringify({width,n,g}));assert.ok(g.font>=15);
   if(width>760&&!([4,5,6].includes(n)&&width<=1150)){assert.equal(g.overflow,false,`overflow ${JSON.stringify({width,n,g})}`);for(const name of ['question','formula','caption','result','range'])assert.ok(g[name].left>=g.viewport.left-1&&g[name].right<=g.viewport.right+1&&g[name].top>=g.viewport.top-1&&g[name].bottom<=g.viewport.bottom+1,`${name} invisible ${JSON.stringify({width,n,g})}`);assert.equal(g.scroll,0);for(const box of await page.locator('.softmax-process-steps>div,.mask-side,.slide-operand').all()){const b=await box.boundingBox();assert.ok(b.x>=g.viewport.left-1&&b.x+b.width<=g.viewport.right+1,'operands/process remain fully visible');}assert.ok(g.range.top>=Math.max(g.formula.bottom,g.caption.bottom)-1,`visual overlaps formula ${JSON.stringify({width,n,g})}`);assert.ok(g.result.top>=g.range.bottom-1,`result overlaps visual ${JSON.stringify({width,n,g})}`);}
   if(width<=760||([4,5,6].includes(n)&&width<=1150)){await page.locator('.attention-native').evaluate(el=>el.scrollTop=el.scrollHeight);const bounds=await page.locator('.guide-result').boundingBox();assert.ok(bounds.y+bounds.height<=g.footer.top+1,'narrow-screen result reachable without shrinking text');if([3,4].includes(n))await shot(`mobile-result-${n}-${width}x${height}`);await page.locator('.attention-native').evaluate(el=>el.scrollTop=0);}
   if(n===6&&[1366,1440].includes(width)&&process.env.HEADS_SCREENSHOT_DIR){await mkdir(process.env.HEADS_SCREENSHOT_DIR,{recursive:true});await page.screenshot({path:`${process.env.HEADS_SCREENSHOT_DIR}/attention-heads-${width}x${height}.png`});}
   if(n===5&&[1366,1440].includes(width)&&process.env.VALUE_SCREENSHOT_DIR){await mkdir(process.env.VALUE_SCREENSHOT_DIR,{recursive:true});await page.screenshot({path:`${process.env.VALUE_SCREENSHOT_DIR}/attention-value-${width}x${height}.png`});}
   assert.ok(g.footer.bottom<=height+1);assert.ok(await page.locator('.guide-formula math').count()>0);if(width===1440||width===1366)await shot(`section-${n}-${width}x${height}`);if([3,4].includes(n))await shot(`layout-${n}-${width}x${height}`);
  }
 }
 console.log('PASS: six manual lessons, full T×T Mask pair, four aligned Softmax stages and a linked Key calculation, exact five-prefix QKV/Query, Value matrix, actual source cells, five viewport sizes.');
 await page.setViewportSize({width:1440,height:900});await enter();
 const unchanged=await page.locator('.attention-guide').innerHTML();await page.waitForTimeout(3200);assert.equal(await page.locator('.attention-guide').innerHTML(),unchanged,'no opening animation or timed changes');
 await page.locator('[data-playback-toggle]').dispatchEvent('click');await page.locator('#replay-play').dispatchEvent('click');await page.waitForTimeout(1300);await settle(1);assert.equal(await page.locator('.attention-guide').innerHTML(),unchanged,'hidden/programmatic playback cannot advance Attention');
 assert.match(await page.locator('.qkv-full-dimensions').innerText(),/896/);assert.match(await page.locator('.qkv-full-dimensions').innerText(),/128/);
 await page.locator('#next').click();await settle(2);await page.locator('.score-row [data-slide-key="26"]').click();assert.match(await page.locator('.guide-result').innerText(),/Key 26/);assert.equal(await page.locator('.guide-formula mfrac').count(),1);assert.equal(await page.locator('.score-keys [data-slide-key="26"]').getAttribute('aria-pressed'),'true');await actualCells();
 const pageTwoToken=await page.locator('[data-attention-token-choice]').inputValue();
 const bodyTokens=await page.locator('[data-attention-token]').evaluateAll(es=>es.map(e=>e.dataset.attentionToken));
 for(const token of bodyTokens){
  await page.locator(`[data-attention-token="${token}"]`).click();await settle(2);
  for(const head of ['0','7','13']){await page.locator('[data-attention-head]').selectOption(head);await settle(2);await actualCells();assert.equal(await page.locator(`[data-attention-token="${token}"]`).getAttribute('aria-pressed'),'true');}
 }
 await page.locator(`[data-attention-token="${pageTwoToken}"]`).click();await settle(2);await page.locator('[data-attention-head]').selectOption('0');await settle(2);
 await page.locator(`.score-row [data-slide-key="${T-1}"]`).click();assert.equal(await page.locator(`.score-keys [data-slide-key="${T-1}"]`).getAttribute('aria-pressed'),'true');await actualCells();
 const pageTwoHTML=await page.locator('.attention-guide').innerHTML();await page.waitForTimeout(900);assert.equal(await page.locator('.attention-guide').innerHTML(),pageTwoHTML);
 await page.locator('#next').click();await settle(3);
 const before=page.locator('[data-mask-view="before"] .matrix-overview'),rect=await before.boundingBox();await before.click({position:{x:30+(rect.width-40)*26.5/T,y:12+100*24.5/T}});assert.match(await page.locator('.guide-result').innerText(),/Query 24 \/ Key 26/);assert.match(await page.locator('.guide-result').innerText(),/−∞/);await actualCells();
 const after=page.locator('[data-mask-view="after"] .matrix-overview');await after.focus();await after.press('ArrowLeft');assert.match(await page.locator('.guide-result').innerText(),/Key 25/);await after.press('ArrowLeft');assert.match(await page.locator('.guide-result').innerText(),/可访问位置/);
 await page.locator('#next').click();await settle(4);await page.locator('[data-softmax-stage="Masked"] [data-softmax-cell="26"]').click();assert.match(await page.locator('.softmax-key-steps').innerText(),/−∞/);assert.equal(await page.locator('.softmax-key-example [data-role="A"]').textContent(),'0');await actualCells();await shot('softmax-future-zero');await page.locator('[data-attention-head]').selectOption('7');await settle(4);await actualCells();await page.locator('[data-attention-head]').selectOption('0');await settle(4);
 await page.locator('[data-softmax-stage="A"] [data-softmax-cell="24"]').click();await actualCells();const staticPhase=await page.locator('.softmax-lesson').innerHTML();await page.waitForTimeout(1400);assert.equal(await page.locator('.softmax-lesson').innerHTML(),staticPhase);

 const softmaxToken=await page.locator('[data-attention-token-choice]').inputValue();
 for(let j=0;j<T;j++){const role=['Masked','Centered','Exp','A'][j%4];await page.locator(`[data-softmax-stage="${role}"] [data-softmax-cell="${j}"]`).click();await actualCells();}
 const fullDenominator=await page.locator('[data-softmax-denominator]').getAttribute('data-softmax-denominator');await page.locator('.softmax-row-scroll').evaluate(e=>e.scrollLeft=0);await actualCells();assert.equal(await page.locator('[data-softmax-denominator]').getAttribute('data-softmax-denominator'),fullDenominator);
 for(const token of bodyTokens){
  await page.locator(`[data-attention-token="${token}"]`).click();await settle(4);
  for(const head of ['0','7','13']){await page.locator('[data-attention-head]').selectOption(head);await settle(4);await actualCells();await page.locator(`[data-softmax-stage="A"] [data-softmax-cell="${T-1}"]`).click();await actualCells();}
 }
 await page.locator(`[data-attention-token="${softmaxToken}"]`).click();await settle(4);await page.locator('[data-attention-head]').selectOption('0');await settle(4);
 await page.locator('[data-attention-mode]').click();await settle(4);assert.ok(await page.locator('.matrix-view').count()>0,'original free exploration remains available from page 4');await page.locator('[data-attention-mode]').click();await settle(4);assert.equal(await page.locator('.softmax-lesson').count(),1);await actualCells();
 await page.locator('#next').click();await settle(5);await page.locator('[data-guide-dim]').fill('9');await page.locator('[data-guide-dim]').press('Tab');await page.locator('[data-slide-term="24"]').first().click();assert.equal(await page.locator('[data-guide-dim]').inputValue(),'9');assert.equal(await page.locator('.av-selected-row').getAttribute('data-value-row'),'24');await actualCells();

 const valueToken=await page.locator('[data-attention-token-choice]').inputValue();
 for(const dimension of [0,4,17,63,9]){
  await page.locator('[data-guide-dim]').fill(String(dimension));await page.locator('[data-guide-dim]').press('Tab');await actualCells();assert.equal(await page.locator('.av-source-table thead [data-value-dim][aria-pressed=true]').getAttribute('data-value-dim'),String(dimension));
 }
 for(let k=0;k<T;k++){await page.locator(`.av-weight-row [data-slide-term="${k}"]`).click();await actualCells();}
 for(const token of bodyTokens){
  await page.locator(`[data-attention-token="${token}"]`).click();await settle(5);
  for(const head of ['0','7','13']){await page.locator('[data-attention-head]').selectOption(head);await settle(5);await actualCells();}
 }
 await page.locator(`[data-attention-token="${valueToken}"]`).click();await settle(5);await page.locator('[data-attention-head]').selectOption('0');await settle(5);
 const valueStatic=await page.locator('.av-lesson').innerHTML();await page.waitForTimeout(1200);assert.equal(await page.locator('.av-lesson').innerHTML(),valueStatic,'Value aggregation never advances or animates automatically');
 await page.locator('#next').click();await settle(6);assert.ok(await page.locator('#next').isEnabled());await actualCells();
 const headsState=await page.locator('.mh-diagram').innerHTML();await page.waitForTimeout(1400);assert.equal(await page.locator('.mh-diagram').innerHTML(),headsState,'no automatic Head changes or page advance');
 for(const head of ['0','7','13']){await page.locator(`[data-final-head="${head}"]`).first().click();await settle(6);assert.equal(await page.locator('[data-attention-head]').inputValue(),head);assert.equal(await page.locator('.mh-head-list [aria-pressed=true]').getAttribute('data-final-head'),head);await actualCells();}
 await page.locator('[data-attention-head]').selectOption('0');await settle(6);
 await page.locator('#previous').click();await settle(5);await page.locator('[data-attention-token="26"]').click();await settle(5);assert.equal(await page.locator('.attention-lesson').getAttribute('data-attention-query'),'26');await actualCells();
 await page.locator('[data-attention-mode]').click();await settle(5);for(const tab of ['qkvfull','score','scale','mask','softmax','aggregate','heads-output']){await page.locator(`[data-attention-tab="${tab}"]`).click();await settle(5);assert.ok(await page.locator('.matrix-view').count()>=1);}
 await page.locator('[data-attention-tab="aggregate"]').click();await settle(5);await page.locator('[data-output-col]').fill('9');await page.locator('[data-output-col]').press('Tab');assert.match(await page.locator('.dot-terms thead').innerText(),/V\[k,d\]/);await shot('free-exploration');
 await page.locator('[data-attention-head]').selectOption('7');await settle(5);await page.locator('[data-attention-mode]').click();await settle(5);assert.equal(await page.locator('[data-guide-dim]').inputValue(),'9');await actualCells();
 // Leave the final page only by the explicit Next click, carrying the tracked Token/Head.
 await page.locator('#next').click();await settle(6);const exitToken=await page.locator('[data-attention-token-choice]').inputValue();await page.locator('[data-attention-head]').selectOption('7');await settle(6);await actualCells();
 await page.locator('#next').click();await page.waitForFunction(()=>document.querySelector('[data-stage="7"]').getAttribute('aria-current')==='step');assert.equal(await page.locator('.attention-lesson').count(),0);assert.equal(await page.locator('#position').inputValue(),exitToken);assert.equal(await page.locator('#stage-content').getAttribute('data-animation-status'),'settled');
 const actions=await page.evaluate(()=>window.audit);assert.equal(actions.filter(a=>a==='prefill').length,1);assert.equal(actions.filter(a=>a==='append').length,0);
 for(const s of [0,1,2,7,8,9,10,11]){await page.locator(`[data-stage="${s}"]`).click();assert.equal(await page.locator('.attention-lesson').count(),0);assert.equal(await page.locator('[data-playback-toggle]').isVisible(),![0,1,2,7,8,9,10].includes(s),'Tokenization, Embedding, both RMSNorm, SwiGLU and Final RMSNorm modules are manual; Sampling is manual and Generation retains playback');}
 await page.locator('#generate').click();await page.waitForFunction(()=>document.querySelector('[data-nav-main]')&&!document.querySelector('#generate').disabled&&document.querySelectorAll('#generated button').length===1,{},{timeout:120000});assert.deepEqual(errors,[]);
 console.log('PASS: no automatic/hidden playback, no timed phase changes, no teaching Append, Mask click/keyboard links, future −∞→0, Head/Token/dimension, back, full free exploration, other-stage playback restoration and real generation.');
}catch(error){console.log('STATE',await page.locator('#model-message').innerText().catch(()=>''),errors);throw error;}finally{await browser.close();}
