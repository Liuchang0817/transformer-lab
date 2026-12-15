// Run the accepted browser suite for the three unchanged calculation stages.
// Tokenization, Embedding, Attention RMSNorm and Attention have manual-page suites.
import {readFile,writeFile,unlink} from 'node:fs/promises';
import {spawn} from 'node:child_process';
const original=await readFile(new URL('./browser-teaching.mjs',import.meta.url),'utf8');
const needle='for(let s=0;s<12;s++){';
if(!original.includes(needle))throw new Error('Recheck the original browser suite before adapting its Attention range');
const path=new URL(`./.attention-regression-${process.pid}.mjs`,import.meta.url);
let scoped=original.replace(needle,needle+'\n  if(s===0||s===1||s===2||s===4||s===7||s===8||s===9||s===10||s===11)continue; // manual modules have their own browser coverage\n');
scoped=scoped.replaceAll("()=>!document.querySelector('#generate').disabled","()=>document.querySelector('[data-nav-main]')&&!document.querySelector('#generate').disabled");
// Embedding lookup steps 1–3 are one new manual page; original tail steps 4–6 stay intact.
scoped=scoped.replace('for(let n=1;n<=LESSONS[s].length;n++){','for(let n=1;n<=LESSONS[s].length;n++){ if(s===1&&n<4)continue;');
// The original cancellation probe enters Attention: it now settles immediately without a timeline.
const oldWait="await page.waitForFunction(()=>document.querySelector('#stage-content').dataset.animationStatus==='idle');";
if(!scoped.includes(oldWait))throw new Error('Original stage helper changed; recheck the manual Attention adapter');
scoped=scoped.replace(oldWait,"await page.waitForFunction(n=>document.querySelector('#stage-content').dataset.animationStatus===([0,1,2,4,7,8,9,10,11].includes(n)?'settled':'idle'),n);");
// Old internal calculation views are now optional children of Attention, not numbered lessons.
const helper=scoped.match(/const stage=async n=>\{[^\n]+/)[0];
scoped=scoped.replace(helper,`const stage=async n=>{
 await page.locator('[data-nav-main][data-stage="0"]').click();
 if([3,5,6].includes(n)){
  await page.locator('[data-nav-main][data-stage="4"]').click();
  if(page.viewportSize().width>760){if(!(await page.locator('.attention-compute-routes').evaluate(el=>el.open)))await page.locator('.attention-compute-routes summary').click();await page.locator('[data-nav-compute][data-stage="'+n+'"]').click();}
  else await page.locator('[data-nav-compute][data-stage="'+n+'"]').dispatchEvent('click');
 }else await page.locator('[data-nav-main][data-stage="'+n+'"]').click();
 await page.waitForFunction(n=>document.querySelector('#stage-content').dataset.animationStatus===([0,1,2,4,7,8,9,10,11].includes(n)?'settled':'idle'),n);
};`);
scoped=scoped.replace("assert.equal(await page.locator('[aria-current=step]').getAttribute('data-stage'),String(s+1));","assert.equal(await page.locator('[data-nav-main][aria-current=step]').getAttribute('data-stage'),String([2,3,5].includes(s)?4:s+1));");
// Set the unchanged animation speed on the optional Q/K/V view; all numbered lessons are now manual.
scoped=scoped.replace("await page.locator('[data-playback-speed]').selectOption('700');","await stage(3);await page.locator('[data-playback-speed]').selectOption('700');");
const oldProbe="await stage(4);await page.waitForTimeout(200);assert.equal(await page.locator('#stage-content').getAttribute('data-animation-status'),'idle');";
if(!scoped.includes(oldProbe))throw new Error('Original cancellation probe changed');
scoped=scoped.replace(oldProbe,oldProbe.replace("'idle'","'settled'"));
// The former Autoregressive microstep UI is now covered by browser-autoregressive.
const oldTailStart=scoped.indexOf(' // A real generation still works independently');
const oldTailEnd=scoped.indexOf(' assert.deepEqual(errors,[]);',oldTailStart);
if(oldTailStart<0||oldTailEnd<0)throw new Error('Recheck the old Autoregressive-tail adapter');
scoped=scoped.slice(0,oldTailStart)+scoped.slice(oldTailEnd);
scoped=scoped.replace('inference isolation, real generation and real K/V playback','inference isolation; real generation and K/V playback covered by browser-autoregressive');
await writeFile(path,scoped);
try{
 const status=await new Promise((resolve,reject)=>{const child=spawn(process.execPath,[path.pathname.replace(/^\/(\w:)/,'$1')],{stdio:'inherit',windowsHide:true,env:process.env});child.on('error',reject);child.on('exit',resolve);});
 if(status!==0)process.exitCode=status??1;
}finally{await unlink(path);}
