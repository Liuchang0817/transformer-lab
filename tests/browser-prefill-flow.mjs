import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir,writeFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
const {chromium}=createRequire(process.execPath)('playwright-core');
const url=process.env.PREFILL_FLOW_URL||pathToFileURL(path.resolve('index.html')).href;
const output=process.env.PREFILL_FLOW_OUTPUT||'docs/prefill-flow';
await mkdir(output,{recursive:true});
const browser=await chromium.launch({channel:'chrome',headless:true,args:url.startsWith('file:')?['--allow-file-access-from-files']:[]});
const page=await browser.newPage({viewport:{width:1366,height:900}}),errors=[],checks=[],layouts=[];
page.on('pageerror',e=>errors.push(e.message));
await page.addInitScript(({fileMode})=>{
 window.flowAudit={actions:[],tensors:[]};const Native=Worker;
 window.Worker=class extends Native{
  constructor(url,options){
   // file:// returns a partial Range body with HTTP 200. Use whole local files in
   // this test transport only; the original loader still verifies all SHA-256s.
   const source=`import ${JSON.stringify(String(url))};const original=fetch;self.fetch=(url,options={})=>original(url,{...options,headers:{}});`;
   super(fileMode?URL.createObjectURL(new Blob([source],{type:'text/javascript'})):url,options);
   this.addEventListener('message',({data:d})=>{if(d.rows?.length>1)window.flowAudit.rows=d.rows;if(d.tensorConfig)window.flowAudit.config=d.tensorConfig;if(d.norms)window.flowAudit.norms=d.norms;if(d.cache)window.flowAudit.cache=d.cache;if(d.tensor)window.flowAudit.tensors.push(d.tensor);});
  }
  postMessage(m,...a){window.flowAudit.actions.push(m.action);return super.postMessage(m,...a);}
 };
},{fileMode:url.startsWith('file:')});
const step=async id=>{await page.locator(`.pflow-steps [data-pf-step="${id}"]`).click();await page.waitForFunction(id=>document.querySelector('#lab').dataset.prefillStep===id,id);};
const home=async()=>{await page.locator('[data-pf-home]').click();};
async function sourceValues(){
 const result=await page.evaluate(()=>{
  const q=+document.querySelector('[data-pf-position]').value,l=+document.querySelector('[data-pf-layer-select]').value,h=+document.querySelector('[data-pf-head]').value,{rows,config:c,norms}=window.flowAudit,r=rows[q].layers[l],kv=Math.floor(h/(c.heads/c.kvHeads)),out=[];
  for(const e of document.querySelectorAll('[data-flow-value]')){const {flowRole:role,flowDim:dim,flowValue:shown}=e.dataset;const d=+dim;const expected=({cacheK:r.k[kv*c.headDim+d],cacheV:r.v[kv*c.headDim+d],embedding:rows[q].token[d],firstInput:rows[q].layers[0].input[d],lastOutput:rows.at(-1).layers.at(-1).output[d]})[role];out.push({role,shown:+shown,expected});}
  const map={input:r.input,output:r.output,gamma1:norms.blocks[l].rms1,rms1Out:r.rms1.out,projected:r.projected,residual:r.residual,gamma2:norms.blocks[l].rms2,rms2Out:r.rms2.out,gate:r.gate,up:r.up,compressed:r.compressed};
  for(const e of document.querySelectorAll('[data-pl-value]')){const role=e.dataset.plRole,d=+e.dataset.plDim;out.push({role,shown:+e.dataset.plValue,expected:map[role]?.[d]??({rmsDivisor:r.rms1.divisor,ffnDivisor:r.rms2.divisor,epsilon:1e-6,weight:r.weights[h][q]})[role]});}
  const ffn=!!document.querySelector('.ffn-rmsnorm-lesson'),n=ffn?r.rms2:r.rms1,x=ffn?r.residual:r.input,g=ffn?norms.blocks[l].rms2:norms.blocks[l].rms1;
  for(const e of document.querySelectorAll('[data-rms-value]')){const role=e.dataset.rmsRole,d=+e.dataset.rmsDim;const expected=({input:x[d],selectedInput:x[d],square:x[d]*x[d],selectedSquare:x[d]*x[d],normalized:n.normalized[d],selectedNormalized:n.normalized[d],output:n.out[d],selectedOutput:n.out[d],gamma:g[d],selectedGamma:g[d],divisor:n.divisor,meanSquare:n.meanSquare,epsilon:1e-6,plusEpsilon:n.meanSquare+1e-6})[role];out.push({role,shown:+e.dataset.rmsValue,expected});}
  for(const e of document.querySelectorAll('[data-sg-value]')){const role=e.dataset.sgRole,d=+e.dataset.sgDim;let expected=({x:r.rms2.out,g:r.gate,u:r.up,h:r.activated,y:r.compressed,residual:r.residual,z:r.output})[role]?.[d];if(role==='sigmoid')expected=1/(1+Math.exp(-r.gate[d]));if(role==='a')expected=r.gate[d]/(1+Math.exp(-r.gate[d]));if(role==='weight'||role==='localProduct'){const name=role==='weight'?e.dataset.sgWeight:'down_proj',row=role==='weight'?+e.dataset.sgRow:d,col=role==='weight'?d:+e.dataset.sgOutput,t=window.flowAudit.tensors.findLast(t=>t.layer===l&&t.name===name&&row>=t.row&&row<t.row+t.rows&&col>=t.col&&col<t.col+t.cols);expected=t?.values[(row-t.row)*t.cols+col-t.col];if(role==='localProduct')expected*=r.activated[row];}out.push({role,shown:+e.dataset.sgValue,expected});}
  const first=!!document.querySelector('.qkv-flow'),scores=rows.map(row=>{let raw=0;for(let d=0;d<c.headDim;d++)raw+=r.q[h*c.headDim+d]*row.layers[l].k[kv*c.headDim+d];return {raw,scaled:Math.fround(raw/Math.sqrt(c.headDim))};}),masked=scores.map((s,j)=>j>q?-Infinity:s.scaled),max=Math.max(...masked);
  for(const e of document.querySelectorAll('.attention-guide [data-raw-value],.attention-guide [data-comparison-value]')){const {role,position,dim,head,feature,rawValue,comparisonValue}=e.dataset,j=+(position??q),d=+(dim??0);let expected;
   if(role==='Q')expected=r[first?'qRaw':'q'][h*c.headDim+d];if(role==='K'||role==='V')expected=rows[j].layers[l][role==='K'&&first?'kRaw':role.toLowerCase()][kv*c.headDim+d];if(role==='A')expected=r.weights[h][j]??0;if(role==='H'||role==='SelectedOutput')expected=r.mixed[h*c.headDim+d];if(role==='Contribution')expected=(r.weights[h][j]??0)*rows[j].layers[l].v[kv*c.headDim+d];if(role==='HeadOutput')expected=r.mixed[(+head)*c.headDim+d];if(role==='Concat')expected=r.mixed[+feature];if(role==='ResidualInput')expected=r.input[d];if(role==='ResidualOutput')expected=r.residual[d];if(role==='Projected')expected=r.projected[d];if(role==='RawScore')expected=scores[j].raw;if(role==='Score')expected=scores[j].scaled;if(role==='Masked')expected=masked[j];if(role==='Centered')expected=masked[j]-max;if(role==='Exp')expected=Math.exp(masked[j]-max);out.push({role,shown:+(rawValue??comparisonValue),expected});}
  return {layer:l,position:q,values:out};
 });
 for(const x of result.values)assert.equal(x.shown,x.expected===0?0:x.expected,JSON.stringify(x));
 checks.push({layer:result.layer,position:result.position,values:result.values.length});
}
async function screenshot(name){
 await page.locator('.visualization-scroll').evaluate(e=>e.scrollTop=0);
 const layout=await page.evaluate(()=>{const f=document.querySelector('.transport').getBoundingClientRect(),s=document.querySelector('.visualization-scroll');return {width:innerWidth,height:innerHeight,bodyWidth:document.body.scrollWidth,footerBottom:f.bottom,footerTop:f.top,scrollHeight:s.scrollHeight,clientHeight:s.clientHeight,background:getComputedStyle(document.body).backgroundColor};});
 assert.ok(layout.bodyWidth<=layout.width+1,JSON.stringify(layout));assert.ok(layout.footerBottom<=layout.height+1);assert.ok(layout.clientHeight>150);assert.equal(layout.background,'rgb(255, 255, 255)');
 layouts.push({name,...layout});await page.screenshot({path:`${output}/${name}.png`});
}
async function open(name,sidebar=false){
 const stage={rms:2,attention:4,ffnRms:7,swiglu:8}[name];
 await page.locator(sidebar?`.independent-navigation [data-nav-main][data-stage="${stage}"]`:`.pl-path [data-pf-module="${name}"]`).click();
 await page.waitForSelector(name==='attention'?'.attention-guide':name==='swiglu'?'.swiglu-lesson[data-sg-ready=true]':'.rmsnorm-lesson');
 assert.equal(await page.locator('#lab').getAttribute('data-surface'),'inference');
 assert.equal(await page.locator('.independent-navigation [data-flow-module-current=true]').getAttribute('data-stage'),String(stage));
}
try{
 await page.goto(url);await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:180000});
 await page.locator('[data-prefill-entry]').click();await page.waitForSelector('[data-pl-ready=true]');
 assert.equal(await page.locator('.pflow-steps button').count(),5);assert.equal(await page.locator('.pl-layers button').count(),24);
 assert.equal(await page.locator('.pflow-token-strip button').count(),await page.evaluate(()=>window.flowAudit.rows.length));
 await sourceValues();await screenshot('01-prefill-overview');
 await step('prompt');await screenshot('02-prompt-flow');await page.locator('#next').click();assert.equal(await page.locator('[data-pf-flow-page]').getAttribute('data-pf-flow-page'),'embedding');await sourceValues();
 await page.locator('[data-pf-layer-start]').click();assert.equal(await page.locator('[data-pf-layer-select]').inputValue(),'0');
 for(const l of Array.from({length:24},(_,i)=>i)){await page.locator(`.pl-layers [data-pf-layer="${l}"]`).click();await sourceValues();}
 await page.locator('.pl-layers [data-pf-layer="11"]').click();await page.locator('[data-pf-position]').selectOption('24');await page.locator('[data-pf-head]').selectOption('7');
 await page.locator('[data-pf-summary="ffnRms"]').click();assert.match(await page.locator('.independent-navigation [data-stage="7"] .pflow-module-tag').innerText(),/正在查看/);await screenshot('03-modules-in-flow');
 await page.locator('[data-pf-summary="attention"]').click();await screenshot('04-transformer-layer-12');
 for(const l of [0,11,23]){
  await page.locator(`.pl-layers [data-pf-layer="${l}"]`).click();
  for(const name of ['rms','attention','ffnRms','swiglu']){
   await open(name,true);await sourceValues();const count={rms:3,attention:6,ffnRms:3,swiglu:4}[name];
   while(+(await page.locator('#stage-content').getAttribute('data-lesson-step'))>1)await page.locator('#previous').click();
   for(let n=1;n<=count;n++){if(n>1)await page.locator('#next').click();if(name==='swiglu')await page.waitForSelector('[data-sg-ready=true]');await sourceValues();}
   if(l===11)await screenshot(`05-${name}-expanded`);
   await home();await page.waitForSelector('[data-pl-ready=true]');assert.equal(await page.locator('[data-pf-layer-select]').inputValue(),String(l));assert.equal(await page.locator('[data-pf-position]').inputValue(),'24');
   await open(name);assert.equal(await page.locator('#stage-content').getAttribute('data-lesson-step'),String(count));await home();
  }
 }
 await screenshot('06-returned-prefill');
 await step('cache');await sourceValues();await screenshot('07-kv-cache');
 await page.locator('.pflow-cache-timeline [data-pf-token="0"]').click();assert.equal(await page.locator('[data-flow-cache-position]').getAttribute('data-flow-cache-position'),'0');await sourceValues();
 await page.locator('.pflow-cache-timeline [data-pf-token="32"]').click();await page.locator('.pflow-cache-table [data-pf-layer="11"]').click();await sourceValues();
 await page.locator('.pflow-cache-details [data-pf-module="attention"]').click();await page.waitForSelector('.attention-guide');await home();assert.equal(await page.locator('[data-pf-flow-page]').getAttribute('data-pf-flow-page'),'cache');
 await step('complete');await sourceValues();await screenshot('08-prefill-complete');await page.locator('#next').click();await page.waitForSelector('[data-journey-page=first]');
 await page.locator('[data-prefill-entry]').click();assert.equal(await page.locator('[data-pf-layer-select]').inputValue(),'11');assert.equal(await page.locator('[data-pf-position]').inputValue(),'32');
 await step('layers');await page.setViewportSize({width:1366,height:768});await screenshot('09-prefill-1366x768');await step('cache');await screenshot('10-cache-1366x768');
 await page.setViewportSize({width:1024,height:768});await step('layers');await screenshot('11-prefill-1024x768');assert.ok(await page.locator('.pflow-cache-brief').isVisible());
 await page.setViewportSize({width:1440,height:900});await screenshot('12-prefill-1440x900');
 // The independent course still has its own identity; returning keeps the flow context.
 await page.locator('.inference-navigation [data-inference-phase=input]').click();await page.locator('.independent-navigation [data-stage="2"][data-nav-main]').click();assert.equal(await page.locator('#lab').getAttribute('data-surface'),'course');await page.locator('[data-prefill-entry]').click();assert.equal(await page.locator('[data-pf-layer-select]').inputValue(),'11');
 const actions=await page.evaluate(()=>window.flowAudit.actions);assert.equal(actions.filter(a=>a==='prefill').length,1);assert.equal(actions.filter(a=>a==='append').length,0);assert.deepEqual(errors,[]);
 await writeFile(`${output}/browser-checks.json`,JSON.stringify({transport:url.startsWith('file:')?'local file transport; whole-file reads; original Worker and SHA-256 loader':'HTTP',checks,layouts,errors,workerActions:actions,all24Layers:true,fourReusedModules:true,cacheOriginReturn:true,statePreserved:true},null,2)+'\n');
 console.log(`PASS: ${checks.length} real-record checks, ${layouts.length} screenshots, 24 layers, four reused lessons, all detail pages, cache replay, return/resume; one Prefill, zero append.`);
}catch(error){console.log('STATE',await page.locator('#model-message').textContent(),errors);await page.screenshot({path:`${output}/failure.png`});throw error;}finally{await browser.close();}
