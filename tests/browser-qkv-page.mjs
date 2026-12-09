import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir,writeFile} from 'node:fs/promises';
const {chromium}=createRequire(process.execPath)('playwright-core');
const browser=await chromium.launch({channel:'chrome',headless:true});
const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[];
const output='docs/attention-page1';await mkdir(output,{recursive:true});
page.on('pageerror',e=>errors.push(e.message));
await page.addInitScript(()=>{
 window.audit=[];const Original=Worker;
 window.Worker=class extends Original{
  constructor(...args){super(...args);this.addEventListener('message',e=>{if(e.data.rows?.length>1)window.realRows=e.data.rows;});}
  postMessage(m,...args){window.audit.push(m.action);return super.postMessage(m,...args);}
 };
});
const settle=step=>page.waitForFunction(n=>{const r=document.querySelector('#stage-content');return r.dataset.animationStatus==='settled'&&r.dataset.lessonStep===String(n);},step,{timeout:60000});
async function checkData(){
 const result=await page.evaluate(()=>{
  const q=+document.querySelector('[data-attention-token-choice]').value,h=+document.querySelector('[data-attention-head]').value,l=+document.querySelector('#layer').value,row=window.realRows[q].layers[l];
  const heads=document.querySelector('[data-attention-head]').options.length,d=row.qRaw.length/heads,kv=Math.floor(h/(row.qRaw.length/row.kRaw.length));
  return {q,h,l,d,width:row.rms1.out.length,selected:+document.querySelector('[data-attention-token][aria-pressed=true]').dataset.attentionToken,token:document.querySelector('[data-attention-token][aria-pressed=true]').textContent,source:document.querySelector('.qkv-source').textContent,cells:[...document.querySelectorAll('.qkv-vector [data-raw-value]')].map(e=>{
   const {role,dim,rawValue}=e.dataset,field={Q:'qRaw',K:'kRaw',V:'v'}[role];return {role,dim:+dim,value:+rawValue,expected:row[field][(role==='Q'?h:kv)*d+(+dim)],text:e.textContent};
  })};
 });
 assert.equal(result.q,result.selected);assert.ok(result.source.includes(result.token));assert.ok(result.source.includes(String(result.width)));
 assert.equal(result.d,64);assert.equal(result.cells.length,15);
 for(const role of ['Q','K','V'])assert.deepEqual(result.cells.filter(c=>c.role===role).map(c=>c.dim),[0,1,2,3,4]);
 for(const cell of result.cells){assert.equal(cell.value,cell.expected,JSON.stringify(cell));assert.equal(cell.text,String(Number(cell.expected.toPrecision(3))));}
 assert.equal(await page.locator('.qkv-branch').count(),3);assert.equal(await page.locator('.guide-formula math').count(),3);
 assert.equal(await page.locator('.matrix-view').count(),0);assert.doesNotMatch(await page.locator('.guide-result').innerText(),/局部真实分量/);
 assert.match(await page.locator('.qkv-dimension-note').innerText(),/完整向量维度为 64/);assert.match(await page.locator('.qkv-full-dimensions').innerText(),/896.*128/);
 assert.equal(await page.locator('.qkv-state').allTextContents().then(x=>x.filter(s=>s.includes('RoPE 前')).length),2);
 return result;
}
try{
 await page.goto(process.env.LAB_URL||'http://127.0.0.1:8880/');
 await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:240000});
 await page.locator('[data-stage="4"]').click();await settle(1);
 await checkData();
 const tokens=await page.locator('[data-attention-token]').evaluateAll(es=>es.map(e=>e.dataset.attentionToken));
 for(const token of tokens){await page.locator(`[data-attention-token="${token}"]`).click();await settle(1);for(const head of ['0','7','13']){await page.locator('[data-attention-head]').selectOption(head);await settle(1);await checkData();}}
 await page.locator('#layer').selectOption('1');await settle(1);await checkData();
 await page.locator('#layer').selectOption('0');await settle(1);
 await page.locator(`[data-attention-token="${tokens[0]}"]`).click();await settle(1);await page.locator('[data-attention-head]').selectOption('0');await settle(1);
 const staticHTML=await page.locator('.attention-guide').innerHTML();await page.waitForTimeout(1600);assert.equal(await page.locator('.attention-guide').innerHTML(),staticHTML);
 for(const selector of ['[data-playback-toggle]','[data-step-restart]','[data-stage-restart]','[data-attention-mode]','[data-attention-inspect]'])assert.equal(await page.locator(selector).isVisible(),false);
 const layouts=[];
 for(const [width,height]of [[1440,900],[1366,768],[1024,768],[390,844],[360,844]]){
  await page.setViewportSize({width,height});await page.evaluate(()=>document.fonts.ready);
  const g=await page.evaluate(()=>{
   const box=s=>{const r=document.querySelector(s).getBoundingClientRect();return {top:r.top,bottom:r.bottom,left:r.left,right:r.right};},v=document.querySelector('.visualization-scroll'),a=document.querySelector('.attention-native');
   return {viewport:box('.visualization-scroll'),title:box('.qkv-page-title'),formula:box('.guide-rule'),diagram:box('.qkv-flow'),result:box('.guide-result'),footer:box('.transport'),overflow:v.scrollHeight>v.clientHeight+2||a.scrollHeight>a.clientHeight+2,pageOverflow:document.documentElement.scrollWidth>innerWidth||document.documentElement.scrollHeight>innerHeight+1,formulaFont:parseFloat(getComputedStyle(document.querySelector('.guide-formula')).fontSize)};
  });
  await page.screenshot({path:`${output}/qkv-${width}x${height}.png`});layouts.push({width,height,...g});assert.equal(g.pageOverflow,false,JSON.stringify(layouts.at(-1)));assert.ok(g.formulaFont>=28);
  if(width>760){assert.equal(g.overflow,false,JSON.stringify(layouts.at(-1)));for(const key of ['title','formula','diagram','result']){assert.ok(g[key].bottom<=g.viewport.bottom+1,JSON.stringify(layouts.at(-1)));assert.ok(g[key].left>=g.viewport.left-1&&g[key].right<=g.viewport.right+1,JSON.stringify(layouts.at(-1)));}assert.ok(g.diagram.top>=g.formula.bottom-1);assert.ok(g.result.top>=g.diagram.bottom-1);}
  assert.ok(g.footer.bottom<=height+1);
 }
 await page.setViewportSize({width:1440,height:900});
 await page.locator('#next').click();await settle(2);assert.equal(await page.locator('.qkv-page-title').count(),0);assert.equal(await page.locator('.slide-operation').count(),1);
 await page.locator('#previous').click();await settle(1);await checkData();
 const audit=await page.evaluate(()=>window.audit);assert.equal(audit.filter(x=>x==='prefill').length,1);assert.equal(audit.filter(x=>x==='append').length,0);assert.deepEqual(errors,[]);
 await writeFile(`${output}/verification.json`,JSON.stringify({status:'PASS',tokens,layouts,errors,checks:['real Worker pre-RoPE Q/K and unrotated V','every question token × Query Heads 1/8/14, KV mapping','layer selection','15 exact tensor values and displayed rounding','single-screen desktop layouts','no automatic advance or inference','manual next to page 2 and back']},null,2)+'\n');
 console.log('PASS: first-page real tensors, Token × Head × Layer, manual navigation, no automatic advance, five viewports and screenshots.');
}finally{await browser.close();}
