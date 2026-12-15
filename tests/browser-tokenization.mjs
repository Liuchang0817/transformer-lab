import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir,readFile} from 'node:fs/promises';
import {Qwen2Tokenizer} from '../qwen2-tokenizer.js';
import {prepareQuestion} from '../lesson.js';
import {prepareTokenization,hexBytes} from '../tokenization-lesson.js';
import {QUESTION,SYSTEM_PROMPT} from '../engine.js';
const {chromium}=createRequire(process.execPath)('playwright-core');
const tokenizer=new Qwen2Tokenizer(JSON.parse(await readFile('qwen2.5/tokenizer.json','utf8'))),data=prepareTokenization(QUESTION,prepareQuestion(QUESTION,tokenizer,SYSTEM_PROMPT),tokenizer);
const browser=await chromium.launch({channel:'chrome',headless:true}),context=await browser.newContext({viewport:{width:1366,height:768},reducedMotion:'no-preference'}),page=await context.newPage(),errors=[];
page.on('pageerror',e=>errors.push(e.message));
await page.addInitScript(()=>{window.actions=[];const Original=Worker;window.Worker=class extends Original{postMessage(m,...args){window.actions.push(m.action);return super.postMessage(m,...args);}};});
const output=process.env.TOKENIZATION_SCREENSHOT_DIR||'docs/tokenization';await mkdir(output,{recursive:true});
async function step(n){await page.waitForFunction(n=>document.querySelector('.tokenization-course')?.dataset.tokenizationPage===String(n),n);}
async function checkGeometry(width,n){
 const g=await page.evaluate(()=>{
  const bounds=e=>{const r=e.getBoundingClientRect();return {top:r.top,bottom:r.bottom,left:r.left,right:r.right,height:r.height};},root=document.querySelector('.tokenization-course'),main=root.querySelector('.tk-main'),container=document.querySelector('.visualization-scroll');
  return {pageOverflow:document.documentElement.scrollWidth>innerWidth||document.documentElement.scrollHeight>innerHeight+1,scroll:container.scrollTop,containerOverflow:container.scrollHeight>container.clientHeight+1,mainScroll:main.scrollHeight>main.clientHeight+1,root:bounds(root),main:bounds(main),notes:bounds(root.querySelector('.tk-notes')),footer:bounds(document.querySelector('.transport')),heading:bounds(root.querySelector('h2')),font:parseFloat(getComputedStyle(root).fontSize)};
 });
 assert.equal(g.pageOverflow,false,JSON.stringify({width,n,g}));
 assert.ok(g.footer.bottom<=await page.evaluate(()=>innerHeight)+1);
 if(width>=1024){assert.equal(g.containerOverflow,false,JSON.stringify({width,n,g}));assert.equal(g.scroll,0);assert.equal(g.mainScroll,false,`desktop visual should fit ${JSON.stringify({width,n,g})}`);assert.ok(g.notes.bottom<=g.footer.top);assert.ok(g.main.bottom<=g.notes.top+1);assert.ok(g.font>=16);}
 if(width>=1024&&n===3){const b=await page.locator('.tk-bpe-sequences').boundingBox();for(const el of await page.locator('.tk-bpe-sequences>section,.tk-merge-operation').all()){const r=await el.boundingBox();assert.ok(r.y>=b.y-1&&r.y+r.height<=b.y+b.height+1,`both before and after must be visible ${JSON.stringify({width,r,b})}`);}}
 if(width>=1024&&n===5){const box=await page.locator('.tk-table-scroll').boundingBox(),last=await page.locator('.tk-id-table tbody tr:last-child').boundingBox();assert.ok(last.y+last.height<=box.y+box.height+1,'all four vocabulary mappings visible together');}
}
async function checkSymbols(expected,selector){const actual=await page.locator(selector+' .tk-symbol').evaluateAll(es=>es.map(e=>({start:+e.dataset.byteStart,end:+e.dataset.byteEnd,symbol:e.dataset.bpeSymbol})));assert.deepEqual(actual,expected);}
try{
 await page.goto(process.env.LAB_URL||'http://127.0.0.1:8880/');await page.waitForFunction(()=>!document.querySelector('#next').disabled,{},{timeout:60000});await step(1);
 const initial=await page.locator('.tokenization-course').innerHTML();await page.waitForTimeout(1600);assert.equal(await page.locator('.tokenization-course').innerHTML(),initial,'no startup animation or auto page advance');
 await page.locator('[data-playback-toggle]').dispatchEvent('click');await page.locator('#replay-play').dispatchEvent('click');await page.waitForTimeout(1000);await step(1);
 await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:240000});
 for(const [width,height]of [[1366,768],[1440,900],[1024,768],[390,844]]){
  await page.setViewportSize({width,height});await page.locator('[data-stage="1"]').click();await page.locator('[data-stage="0"]').click();await step(1);
  assert.equal(await page.locator('.tokenization-course').count(),1);
  for(let n=1;n<=6;n++){
   await step(n);assert.equal(await page.locator('.tokenization-course article').count(),0);
   for(const selector of ['[data-playback-toggle]','[data-step-restart]','[data-stage-restart]','.transport-caption','.transport-mode-label','.generation-dock'])assert.equal(await page.locator(selector).isVisible(),false);
   if(n===1){assert.ok(await page.locator('#previous').isDisabled());assert.equal(await page.locator('[data-token-id]').count(),0);}
   if(n===2){await page.locator('[data-tk-char="3"]').click();assert.equal(await page.locator('[data-selected-bytes]').innerText(),hexBytes(data.chars[3].bytes));}
   if(n===3){
    // A new run may retain the merge cursor. Rewind using only the public Previous button.
    while(+(await page.locator('.tokenization-course').getAttribute('data-merge-step'))>0){const m=+(await page.locator('.tokenization-course').getAttribute('data-merge-step'));await page.locator('#previous').click();assert.equal(await page.locator('.tokenization-course').getAttribute('data-merge-step'),String(m-1));await checkSymbols(data.snapshots[m-1],m>1?'.tk-bpe-sequences section:last-child':'.tk-bpe-sequences section:first-child');}
    await checkSymbols(data.snapshots[0],'.tk-bpe-sequences section:first-child');
    for(let m=1;m<=data.events.length;m++){
     await page.locator('#next').click();await step(3);
     assert.equal(await page.locator('.tokenization-course').getAttribute('data-merge-step'),String(m));
     await checkSymbols(data.events[m-1].before,'.tk-bpe-sequences section:first-child');await checkSymbols(data.events[m-1].after,'.tk-bpe-sequences section:last-child');
     assert.equal(await page.locator('.tk-chosen-rule').getAttribute('data-rule-rank'),String(data.events[m-1].rank));
     await checkGeometry(width,3);
     if(m===9&&width>=1024)await page.screenshot({path:`${output}/page-3-${width}x${height}.png`});
    }
    const settled=await page.locator('.tokenization-course').innerHTML();await page.waitForTimeout(700);assert.equal(await page.locator('.tokenization-course').innerHTML(),settled);
   }
   if(n===4){assert.equal(await page.locator('.tk-tokens button').count(),data.tokens.length);await page.locator('[data-tk-token="2"]').click();assert.equal(await page.locator('[data-selected-bytes]').innerText(),hexBytes(data.tokens[2].bytes));}
   if(n===5){await page.locator('[data-tk-id="1"]').click();assert.equal(await page.locator('[data-tk-token="1"]').getAttribute('aria-pressed'),'true');assert.equal(await page.locator('[data-tk-id="1"]').getAttribute('aria-pressed'),'true');for(const [i,t]of data.tokens.entries())assert.equal(await page.locator(`[data-tk-id="${i}"]`).getAttribute('data-token-id'),String(t.id));await page.locator('[data-tk-token="2"]').click();assert.equal(await page.locator('[data-tk-id="2"]').getAttribute('aria-pressed'),'true');}
   if(n===6){assert.deepEqual(await page.locator('.tk-aligned-tokens [data-token-id]').evaluateAll(es=>es.map(e=>+e.dataset.tokenId)),data.tokens.map(t=>t.id));assert.equal(await page.locator('[data-tk-token="2"]').getAttribute('aria-pressed'),'true');}
   await checkGeometry(width,n);
   if(width>=1024&&n!==3)await page.screenshot({path:`${output}/page-${n}-${width}x${height}.png`});
   if(n<6)await page.locator('#next').click();
  }
  await page.locator('#previous').click();await step(5);assert.equal(await page.locator('[data-tk-id="2"]').getAttribute('aria-pressed'),'true');await page.locator('#next').click();await step(6);
 }
 assert.equal(await page.evaluate(()=>window.actions.filter(a=>a==='append').length),0,'teaching never generates');
 await page.locator('#next').click();assert.equal(await page.locator('[data-stage="1"]').getAttribute('aria-current'),'step');assert.equal(await page.locator('#position').inputValue(),String(data.tokens[2].position));assert.equal(await page.locator('.tokenization-course').count(),0);assert.equal(await page.locator('[data-playback-toggle]').isVisible(),true);assert.equal(await page.locator('.generation-dock').isVisible(),true);
 // Existing Attention course remains isolated and manual.
 await page.waitForFunction(()=>!document.querySelector('#generate').disabled,{},{timeout:240000});await page.locator('[data-stage="4"]').click();await page.waitForSelector('.qkv-page-title');assert.equal(await page.locator('.attention-guide').getAttribute('data-guide-step'),'1');await page.locator('#next').click();await page.waitForSelector('.score-page-title');assert.equal(await page.locator('.attention-guide').getAttribute('data-guide-step'),'2');
 assert.deepEqual(errors,[]);console.log('PASS: six isolated pages, all 14 real BPE merges forward/back, aligned IDs/positions/bytes, selection persistence, no autoplay or generation, 1366×768 / 1440×900 / 1024×768 / 390×844, manual Embedding entry and unchanged Attention entry.');
}finally{await browser.close();}
