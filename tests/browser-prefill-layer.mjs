import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir,writeFile} from 'node:fs/promises';
const {chromium}=createRequire(process.execPath)('playwright-core');
const browser=await chromium.launch({channel:'chrome',headless:true}),page=await browser.newPage({viewport:{width:1366,height:768}}),errors=[],layouts=[],checks=[];
const output=process.env.LAYER_SCREENSHOTS||'docs/prefill-layer';await mkdir(output,{recursive:true});let detailSourceChecks=0;
page.on('pageerror',e=>errors.push(e.message));
await page.addInitScript(()=>{window.pfAudit={actions:[],tensors:[]};const W=Worker;window.Worker=class extends W{constructor(...a){super(...a);this.addEventListener('message',({data:d})=>{if(d.rows?.length>1)window.pfAudit.rows=d.rows;if(d.tensorConfig)window.pfAudit.config=d.tensorConfig;if(d.norms)window.pfAudit.norms=d.norms;if(d.tensor)window.pfAudit.tensors.push(d.tensor);});}postMessage(m,...a){window.pfAudit.actions.push(m.action);return super.postMessage(m,...a);}};});
const main=()=>page.waitForSelector('[data-pl-ready=true]');
const home=async()=>{await page.locator('[data-pf-home]').click();await main();};
const open=async name=>{await page.locator(`.pl-path [data-pf-module="${name}"]`).click();if(name==='attention')await page.waitForSelector('.attention-guide');else await page.waitForSelector(name==='swiglu'?'.swiglu-lesson[data-sg-ready=true]':'.rmsnorm-lesson');};
async function detailValues(){
 const cells=await page.evaluate(()=>{
  const q=+document.querySelector('[data-pf-position]').value,h=+document.querySelector('select[data-pf-head]').value,rows=window.pfAudit.rows,c=window.pfAudit.config,layer=+document.querySelector('[data-pf-layer-select]').value,l=rows[q].layers[layer],D=c.headDim,kv=Math.floor(h/(c.heads/c.kvHeads)),first=!!document.querySelector('.qkv-flow');
  const scores=rows.map((r,j)=>{let raw=0;for(let k=0;k<D;k++)raw+=l.q[h*D+k]*r.layers[layer].k[kv*D+k];return {raw,scaled:Math.fround(raw/Math.sqrt(D))};}),masked=scores.map((s,j)=>j>q?-Infinity:s.scaled),max=Math.max(...masked);
  return [...document.querySelectorAll('.attention-guide [data-raw-value],.attention-guide [data-comparison-value]')].map(e=>{
   const {role,position,dim,head,feature,rawValue,comparisonValue}=e.dataset,j=+(position??q),d=+(dim??0);let expected;
   if(role==='Q')expected=l[first?'qRaw':'q'][h*D+d];
   if(role==='K'||role==='V')expected=rows[j].layers[layer][role==='K'&&first?'kRaw':role.toLowerCase()][kv*D+d];
   if(role==='A')expected=l.weights[h][j]??0;
   if(role==='H'||role==='SelectedOutput')expected=l.mixed[h*D+d];
   if(role==='Contribution')expected=(l.weights[h][j]??0)*rows[j].layers[layer].v[kv*D+d];
   if(role==='HeadOutput')expected=l.mixed[(+head)*D+d];if(role==='Concat')expected=l.mixed[+feature];
   if(role==='ResidualInput')expected=l.input[d];if(role==='ResidualOutput')expected=l.residual[d];if(role==='Projected')expected=l.projected[d];
   if(role==='RawScore')expected=scores[j].raw;if(role==='Score')expected=scores[j].scaled;if(role==='Masked')expected=masked[j];if(role==='Centered')expected=masked[j]-max;if(role==='Exp')expected=Math.exp(masked[j]-max);
   return {role,shown:+(rawValue??comparisonValue),expected};
  });
 });for(const x of cells)assert.equal(x.shown,x.expected===0?0:x.expected,JSON.stringify(x));detailSourceChecks+=cells.length;
}

async function sourceValues(){
 const result=await page.evaluate(()=>{
  const q=+document.querySelector('select[data-pf-position]').value,l=+document.querySelector('[data-pf-layer-select]').value,h=+document.querySelector('select[data-pf-head]').value,c=window.pfAudit.config,r=window.pfAudit.rows[q].layers[l],n=window.pfAudit.norms.blocks[l],ffn=!!document.querySelector('.ffn-rmsnorm-lesson'),norm=ffn?r.rms2:r.rms1,x=ffn?r.residual:r.input,gamma=ffn?n.rms2:n.rms1;
  const map={input:r.input,output:r.output,gamma1:n.rms1,rms1Out:r.rms1.out,projected:r.projected,residual:r.residual,gamma2:n.rms2,rms2Out:r.rms2.out,gate:r.gate,up:r.up,activated:r.activated,compressed:r.compressed};
  const out=[];
  for(const e of document.querySelectorAll('[data-pl-value]')){const d=+e.dataset.plDim,role=e.dataset.plRole,expected=map[role]?.[d]??({rmsDivisor:r.rms1.divisor,epsilon:1e-6,ffnDivisor:r.rms2.divisor,weight:r.weights[h][q]})[role];out.push({shown:+e.dataset.plValue,expected,role});}
  for(const e of document.querySelectorAll('[data-rms-value]')){const d=+e.dataset.rmsDim,role=e.dataset.rmsRole;let expected=({input:x[d],selectedInput:x[d],square:x[d]*x[d],selectedSquare:x[d]*x[d],normalized:norm.normalized[d],selectedNormalized:norm.normalized[d],output:norm.out[d],selectedOutput:norm.out[d],gamma:gamma[d],selectedGamma:gamma[d],divisor:norm.divisor,meanSquare:norm.meanSquare,epsilon:1e-6,plusEpsilon:norm.meanSquare+1e-6})[role];out.push({shown:+e.dataset.rmsValue,expected,role});}
  for(const e of document.querySelectorAll('[data-sg-value]')){const d=+e.dataset.sgDim,role=e.dataset.sgRole;let expected=({x:r.rms2.out,g:r.gate,u:r.up,h:r.activated,y:r.compressed,residual:r.residual,z:r.output})[role]?.[d];
   if(role==='sigmoid')expected=1/(1+Math.exp(-r.gate[d]));
   if(role==='a')expected=r.gate[d]/(1+Math.exp(-r.gate[d]));
   if(role==='weight'||role==='localProduct'){const name=role==='weight'?e.dataset.sgWeight:'down_proj',row=role==='weight'?+e.dataset.sgRow:d,col=role==='weight'?d:+e.dataset.sgOutput,t=window.pfAudit.tensors.findLast(t=>t.layer===l&&t.name===name&&row>=t.row&&row<t.row+t.rows&&col>=t.col&&col<t.col+t.cols);expected=t?.values[(row-t.row)*t.cols+col-t.col];if(role==='localProduct')expected*=r.activated[row];}
   out.push({shown:+e.dataset.sgValue,expected,role});
  }
  return {layer:l,position:q,values:out};
 });
 for(const v of result.values)assert.equal(v.shown,v.expected===0?0:v.expected,JSON.stringify(v));checks.push({layer:result.layer,position:result.position,values:result.values.length});
}
async function layout(name){
 const g=await page.evaluate(()=>{
  const root=document.querySelector('#stage-content'),scroll=document.querySelector('.visualization-scroll'),footer=document.querySelector('.transport').getBoundingClientRect(),clips=[],textIssues=[];
  const visible=e=>e.getClientRects().length&&getComputedStyle(e).visibility!=='hidden';
  for(const box of [document.querySelector('#stage-input-context'),root]){const w=document.createTreeWalker(box,NodeFilter.SHOW_TEXT);for(let n;n=w.nextNode();){const p=n.parentElement;if(!n.textContent.trim()||!visible(p)||p.closest('style,select,svg,math,.matrix-scroll,.pf-weight-row,.av-weight-row,.av-table-scroll,.score-row,.softmax-row-scroll'))continue;const r=document.createRange();r.selectNodeContents(n);for(const b of r.getClientRects()){if(!b.width||!b.height)continue;if(b.bottom>footer.top+1||b.left<0||b.right>innerWidth+1)textIssues.push({text:n.textContent.trim().slice(0,60),top:b.top,bottom:b.bottom,right:b.right});for(let a=p;a&&a!==scroll;a=a.parentElement){const c=getComputedStyle(a),t=a.getBoundingClientRect();if(['hidden','clip'].includes(c.overflowY)&&(b.top<t.top-2||b.bottom>t.bottom+2))clips.push({text:n.textContent.trim().slice(0,30),owner:a.className});}}}}
  return {width:innerWidth,height:innerHeight,scroll:scroll.scrollHeight-scroll.clientHeight,clips,textIssues,bodyBackground:getComputedStyle(document.body).backgroundColor,foreground:getComputedStyle(document.body).color};
 });layouts.push({name,...g});await page.screenshot({path:`${output}/${name}-${g.width}x${g.height}.png`});assert.ok(g.scroll<=2,JSON.stringify({name,...g}));assert.deepEqual(g.clips,[]);assert.deepEqual(g.textIssues,[]);assert.equal(await page.locator('#stage-content').getAttribute('data-lesson-stage'),'inference-prefill');assert.equal(await page.locator('.independent-navigation [aria-current]').count(),0);assert.equal(await page.locator('.inference-navigation [aria-current]').getAttribute('data-inference-phase'),'prefill');assert.equal(g.bodyBackground,'rgb(255, 255, 255)');assert.equal(g.foreground,'rgb(37, 44, 60)');
}
try{
 await page.goto('http://127.0.0.1:8880/');await page.waitForFunction(()=>document.querySelector('[data-nav-main]')&&!document.querySelector('#generate').disabled,{},{timeout:240000});await page.locator('[data-prefill-entry]').click();await main();assert.equal(await page.locator('[data-pf-layer-select]').inputValue(),'0');assert.equal(await page.locator('.pl-layers button').count(),24);await sourceValues();await layout('layer-overview');
 await page.locator('#next').click();await page.waitForSelector('[data-journey-page="first"]');assert.equal(await page.locator('.final-logits-lesson').count(),0);await page.locator('[data-prefill-entry]').click();await main();
 // All 24 indices, direct jumps, one record and one structure.
 for(const l of [23,11,1,0,...Array.from({length:24},(_,i)=>i)]){await page.locator(`.pl-layers [data-pf-layer="${l}"]`).click();await main();assert.equal(await page.locator('[data-pl-layer]').getAttribute('data-pl-layer'),String(l));await sourceValues();}
 for(const layer of [0,1,11,23]){
  await page.locator(`.pl-layers [data-pf-layer="${layer}"]`).click();
  for(const name of ['rms','attention','ffnRms','swiglu']){
   await open(name);while(+(await page.locator('#stage-content').getAttribute('data-lesson-step'))>1)await page.locator('#previous').click();const count={rms:3,attention:6,ffnRms:3,swiglu:4}[name];
   for(let n=1;n<=count;n++){
    if(n>1){await page.locator('#next').click();if(name==='swiglu')await page.waitForSelector('.swiglu-lesson[data-sg-ready=true]');}
    assert.equal(await page.locator('[data-pf-layer-select]').inputValue(),String(layer));await sourceValues();if(name==='attention')await detailValues();
    await layout(`layer-${layer+1}-${name}-${n}`);
   }
   await home();assert.equal(await page.locator('[data-pf-layer-select]').inputValue(),String(layer));await open(name);const resumed=await page.locator('#stage-content').getAttribute('data-lesson-step');assert.equal(resumed,String(count));await home();
  }
 }
 // Change the layer while a detailed lesson stays open; preserve its page/selection.
 await open('ffnRms');await page.locator('[data-rms-dimension-input]').fill('7');await page.locator('[data-rms-dimension-input]').dispatchEvent('change');await page.locator('[data-pf-layer-select]').selectOption('11');await sourceValues();assert.equal(await page.locator('.rmsnorm-lesson').getAttribute('data-rms-layer'),'11');assert.equal(await page.locator('[data-rms-dimension-input]').inputValue(),'7');await home();
 await page.locator('[data-pf-token]').nth(1).click();await page.locator('select[data-pf-head]').selectOption('7');await sourceValues();await open('swiglu');await page.locator('[data-sg-dimension]').fill('9');await page.locator('[data-sg-dimension]').dispatchEvent('change');await page.waitForSelector('.swiglu-lesson[data-sg-ready=true]');await page.locator('[data-pf-layer-select]').selectOption('23');await page.waitForSelector('.swiglu-lesson[data-sg-ready=true]');await sourceValues();await home();await open('swiglu');assert.equal(await page.locator('[data-sg-dimension]').inputValue(),'9');await home();
 // Representative modules at the second target desktop size.
 await page.setViewportSize({width:1440,height:900});await layout('layer-overview');
 for(const l of [0,11,23]){await page.locator(`.pl-layers [data-pf-layer="${l}"]`).click();for(const m of ['rms','attention','ffnRms','swiglu']){await open(m);await sourceValues();await layout(`layer-${l+1}-${m}-resumed`);await home();}}
 await page.screenshot({path:`${output}/returned-layer-24-1440x900.png`});
 const audit=await page.evaluate(()=>window.pfAudit.actions);assert.equal(audit.filter(a=>a==='prefill').length,1);assert.equal(audit.filter(a=>a==='append').length,0);
 await page.locator('#next').click();await page.waitForSelector('[data-journey-page="first"]');assert.equal(await page.locator('#lab').getAttribute('data-prefill-pilot'),'false');assert.equal(await page.locator('.final-logits-lesson').count(),0);assert.equal(await page.locator('.journey-pending').count(),1);
 await page.locator('[data-prefill-entry]').click();await main();assert.equal(await page.locator('[data-pf-layer-select]').inputValue(),'23');assert.equal(await page.locator('select[data-pf-head]').inputValue(),'7');await open('attention');await page.locator('[data-pf-layer-select]').selectOption('1');await detailValues();await home();
 assert.deepEqual(errors,[]);await writeFile(`${output}/browser-checks.json`,JSON.stringify({layouts,checks,detailSourceChecks,errors,workerActions:await page.evaluate(()=>window.pfAudit.actions),all24LayerIndices:true,moduleProgressPreserved:true,nextMainlinePhase:true,layerSwitchInDetail:true},null,2)+'\n');
 console.log(`PASS: ${layouts.length} layouts; ${checks.length} native source checks; ${detailSourceChecks} Attention detail values; all 24 layers, four reused modules, detail Layer switching, return/resume and the next mainline phase without extra inference.`);
}catch(e){await page.screenshot({path:`${output}/failure.png`,fullPage:true});await writeFile(`${output}/layout-diagnostic.json`,JSON.stringify({layouts,checks,errors},null,2)+'\n');console.log('STATE',await page.locator('#model-message').textContent(),errors);throw e;}finally{await browser.close();}
