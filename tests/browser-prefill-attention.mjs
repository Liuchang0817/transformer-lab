import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdir,writeFile} from 'node:fs/promises';
const {chromium}=createRequire(process.execPath)('playwright-core');
const browser=await chromium.launch({channel:'chrome',headless:true}),page=await browser.newPage({viewport:{width:1366,height:768}}),errors=[],layouts=[];
const output=process.env.PREFILL_SCREENSHOTS||'docs/prefill-attention/light-theme';await mkdir(output,{recursive:true});
page.on('pageerror',e=>{errors.push(e.message);console.log('PAGE ERROR',e.message);});
await page.addInitScript(()=>{window.pfAudit={actions:[],caches:[],config:null};const W=Worker;window.Worker=class extends W{constructor(...a){super(...a);this.addEventListener('message',({data:d})=>{if(d.rows?.length>1)window.pfAudit.rows=d.rows;if(d.tensorConfig)window.pfAudit.config=d.tensorConfig;if(d.cache)window.pfAudit.caches.push(d.cache);});}postMessage(m,...a){window.pfAudit.actions.push(m.action);return super.postMessage(m,...a);}};});
const overview=async()=>{if(await page.locator('[data-pl-ready]').count())await page.locator('[data-pf-module="attention-summary"]').click();return page.waitForSelector('[data-pf-ready="true"]');};
const detail=n=>page.waitForSelector(`.attention-guide[data-guide-step="${n}"]`);
let detailSourceChecks=0;
const themeChecks=[];let shellBefore,matrixChecks;
async function lightTheme(name){
 const result=await page.evaluate(()=>{
  const css=getComputedStyle(document.documentElement),variables=Object.fromEntries(['ink','muted','line','paper','violet','violet-dark','violet-soft','success'].map(k=>[k,css.getPropertyValue('--'+k).trim()]));
  const shell=Object.fromEntries(['body','.app-header','.model-status','.stage-sidebar','.transport'].map(s=>{const c=getComputedStyle(document.querySelector(s));return [s,{background:c.backgroundColor,color:c.color,border:c.borderColor}];}));
  const rgb=s=>[...(s.match(/[\d.]+/g)||[])].map(Number),luma=c=>c.slice(0,3).map(v=>v/255).map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4).reduce((s,v,i)=>s+v*[.2126,.7152,.0722][i],0);
  const blend=(a,b)=>{const alpha=a[3]??1;return a.slice(0,3).map((v,i)=>v*alpha+b[i]*(1-alpha));};
  const backdrop=e=>{const stack=[];for(let p=e;p;p=p.parentElement)stack.push(rgb(getComputedStyle(p).backgroundColor));return stack.reverse().reduce((base,c)=>blend(c,base),[255,255,255]);};
  const contrast=[];
  for(const e of document.querySelectorAll('#stage-input-context *,#stage-content *,#next,#previous')){
   if(!e.getClientRects().length||!e.textContent.trim()||e.closest('style,select,svg,math')||!Array.from(e.childNodes).some(n=>n.nodeType===3&&n.textContent.trim()))continue;
   const c=getComputedStyle(e);if(c.visibility==='hidden'||Number(c.opacity)<1||e.disabled)continue;
   const bg=backdrop(e),fg=blend(rgb(c.color),bg),ratio=(Math.max(luma(fg),luma(bg))+.05)/(Math.min(luma(fg),luma(bg))+.05);
   const threshold=parseFloat(c.fontSize)>=24||(parseFloat(c.fontSize)>=18.66&&+c.fontWeight>=700)?3:4.5;
   if(ratio+.01<threshold)contrast.push({text:e.textContent.trim().slice(0,50),selector:e.className,fg:c.color,bg,ratio,threshold});
  }
  return {variables,shell,contrast,pilot:document.querySelector('#lab').dataset.prefillPilot==='true'};
 });
 assert.deepEqual(result.variables,{ink:'#252c3c',muted:'#637083',line:'#e5e8ef',paper:'#f7f8fa',violet:'#5a52bd','violet-dark':'#413b92','violet-soft':'#eeedf9',success:'#267867'});
 if(shellBefore)assert.deepEqual(result.shell,shellBefore,`original shell palette / ${name}`);else shellBefore=result.shell;
 themeChecks.push({name,...result});
}
async function matrixPalette(){
 const results=await page.evaluate(async()=>{
  const {MatrixView,matrixMarkup}=await import('./matrix-view.js'),{attentionMatrices}=await import('./tensor-data.js'),a=attentionMatrices(window.pfAudit.rows,0,0,window.pfAudit.config,window.pfAudit.rows.length),checks=[];
  for(const source of [a.Q,a.masked,a.actual]){
   const pair=[];
   for(const pilot of [false,true]){
    const host=document.createElement('div');host.style.cssText='position:fixed;left:-10000px;top:0;width:460px;background:white';if(pilot)host.dataset.prefillPilot='true';host.innerHTML=matrixMarkup('palette-check',source);document.body.append(host);
    const root=host.firstElementChild,state={row:1,col:1,zoom:1,mode:'cell'},view=new MatrixView(root,source,state,()=>{});
    await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
    const pixels=()=>[view.full,view.detail].map(c=>Array.from(c.getContext('2d').getImageData(0,0,c.width,c.height).data));
    const initial=pixels();await view.select(2,3,true);view.detail.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true,cancelable:true}));await Promise.resolve();
    const selected={row:state.row,col:state.col};root.querySelector('[data-zoom-selection]').click();const region={...state.region};root.querySelector('[data-matrix-zoom]').value='2';root.querySelector('[data-matrix-zoom]').dispatchEvent(new Event('change',{bubbles:true}));const cellWidth=view.cellWidth;
    const enlarged=pixels();view.scroll.scrollTo(30,10);root.querySelector('[data-reset-region]').click();const restored={...state.region};
    pair.push({initial,enlarged,selected,region,cellWidth,restored,corner:Array.from(view.detail.getContext('2d').getImageData(0,0,1,1).data)});view.dispose();host.remove();
   }
   checks.push({name:source.name,samePixels:JSON.stringify(pair[0])===JSON.stringify(pair[1]),selected:pair[1].selected,region:pair[1].region,cellWidth:pair[1].cellWidth,restored:pair[1].restored,shape:source.shape,corner:pair[1].corner});
  }return checks;
 });
 for(const c of results){assert.equal(c.samePixels,true,c.name);assert.deepEqual(c.corner,[255,255,255,255]);assert.deepEqual(c.selected,{row:2,col:4});assert.equal(c.cellWidth,144);assert.deepEqual(c.restored,{row:0,col:0,rows:c.shape[0],cols:c.shape[1]});assert.ok(c.region.rows<c.shape[0]||c.region.cols<c.shape[1]);}
 matrixChecks=results;
}
async function detailValues(){
 const cells=await page.evaluate(()=>{
  const q=+document.querySelector('[data-pf-position]').value,h=+document.querySelector('select[data-pf-head]').value,rows=window.pfAudit.rows,c=window.pfAudit.config,l=rows[q].layers[0],D=c.headDim,kv=Math.floor(h/(c.heads/c.kvHeads)),first=!!document.querySelector('.qkv-flow');
  const scores=rows.map((r,j)=>{let raw=0;for(let k=0;k<D;k++)raw+=l.q[h*D+k]*r.layers[0].k[kv*D+k];return {raw,scaled:Math.fround(raw/Math.sqrt(D))};}),masked=scores.map((s,j)=>j>q?-Infinity:s.scaled),max=Math.max(...masked);
  return [...document.querySelectorAll('.attention-guide [data-raw-value],.attention-guide [data-comparison-value]')].map(e=>{
   const {role,position,dim,head,feature,rawValue,comparisonValue}=e.dataset,j=+(position??q),d=+(dim??0);let expected;
   if(role==='Q')expected=l[first?'qRaw':'q'][h*D+d];
   if(role==='K'||role==='V')expected=rows[j].layers[0][role==='K'&&first?'kRaw':role.toLowerCase()][kv*D+d];
   if(role==='A')expected=l.weights[h][j]??0;
   if(role==='H'||role==='SelectedOutput')expected=l.mixed[h*D+d];
   if(role==='Contribution')expected=(l.weights[h][j]??0)*rows[j].layers[0].v[kv*D+d];
   if(role==='HeadOutput')expected=l.mixed[(+head)*D+d];if(role==='Concat')expected=l.mixed[+feature];
   if(role==='ResidualInput')expected=l.input[d];if(role==='ResidualOutput')expected=l.residual[d];if(role==='Projected')expected=l.projected[d];
   if(role==='RawScore')expected=scores[j].raw;if(role==='Score')expected=scores[j].scaled;if(role==='Masked')expected=masked[j];if(role==='Centered')expected=masked[j]-max;if(role==='Exp')expected=Math.exp(masked[j]-max);
   return {role,shown:+(rawValue??comparisonValue),expected};
  });
 });for(const x of cells)assert.equal(x.shown,x.expected===0?0:x.expected,JSON.stringify(x));detailSourceChecks+=cells.length;
}
async function actual(){
 const result=await page.evaluate(()=>{
  const root=document.querySelector('.pf-overview'),q=+root.dataset.pfRow,h=+root.dataset.pfHead,d=+root.dataset.pfDim,c=window.pfAudit.config,r=window.pfAudit.rows[q].layers[0],kv=Math.floor(h/(c.heads/c.kvHeads));
  return [...root.querySelectorAll('[data-pf-value]')].map(e=>{const role=e.dataset.pfRole,j=+e.dataset.pfPosition,k=+e.dataset.pfDim;let expected;
   if(role==='Input')expected=r.rms1.out[k];
   else if(['Output','SelectedOutput','RuntimeSum'].includes(role))expected=r.mixed[h*c.headDim+k];
   else if(['Weight','FactorA'].includes(role))expected=r.weights[h][j]??0;
   else if(['Value','FactorV'].includes(role))expected=window.pfAudit.rows[j].layers[0].v[kv*c.headDim+k];
   else if(['Product','SelectedProduct'].includes(role))expected=(r.weights[h][j]??0)*window.pfAudit.rows[j].layers[0].v[kv*c.headDim+k];
   else{expected=0;for(let i=0;i<window.pfAudit.rows.length;i++)expected+=(r.weights[h][i]??0)*window.pfAudit.rows[i].layers[0].v[kv*c.headDim+d];}
   return {role,shown:+e.dataset.pfValue,expected};
  });
 });for(const x of result)assert.equal(x.shown,x.expected===0?0:x.expected,JSON.stringify(x));return result.length;
}
async function layout(name){
 await lightTheme(name+'-'+page.viewportSize().width);
 const g=await page.evaluate(()=>{
  const rect=e=>{const b=e.getBoundingClientRect();return {left:b.left,right:b.right,top:b.top,bottom:b.bottom,width:b.width,height:b.height};},visible=e=>e.getClientRects().length&&getComputedStyle(e).display!=='none';
  const root=document.querySelector('#stage-content'),scroll=document.querySelector('.visualization-scroll'),footer=document.querySelector('.transport'),clips=[],text=[],bars=[];
  for(const e of [document.querySelector('#stage-input-context'),root,...root.querySelectorAll('*')]){if(!visible(e)||e.closest('style,select,svg,math'))continue;const c=getComputedStyle(e);if(e.matches('.av-table-scroll,.matrix-scroll'))continue;if(e.clientHeight&&e.scrollHeight>e.clientHeight+2&&['auto','scroll'].includes(c.overflowY))bars.push({tag:e.className,range:e.scrollHeight-e.clientHeight});}
  for(const box of [document.querySelector('#stage-input-context'),root]){const w=document.createTreeWalker(box,NodeFilter.SHOW_TEXT);for(let n;n=w.nextNode();){const p=n.parentElement;if(!n.textContent.trim()||!visible(p)||p.closest('style,select,svg,math'))continue;if(p.closest('.pf-weight-row,.score-row,.av-weight-row,.av-table-scroll,.matrix-scroll,.softmax-row-scroll'))continue;const r=document.createRange();r.selectNodeContents(n);for(const b of r.getClientRects()){if(!b.width||!b.height)continue;const v={source:n.textContent.trim().slice(0,65),top:b.top,bottom:b.bottom,left:b.left,right:b.right};text.push(v);for(let a=p;a&&a!==scroll;a=a.parentElement){const c=getComputedStyle(a),r=rect(a);if(['hidden','clip'].includes(c.overflowY)&&(b.top<r.top-2||b.bottom>r.bottom+2))clips.push({text:v.source,ancestor:a.className});}}}}
  const mathIssues=[],overlaps=[];
  for(const m of root.querySelectorAll('math')){if(m.closest('.softmax-row-scroll,.matrix-scroll')||!visible(m))continue;const box=m.closest('.guide-rule,.score-example,.av-calculation,.softmax-key-example,.pf-sum')??root,b=rect(box);for(const e of m.querySelectorAll('mi,mn,mo')){const r=rect(e);if(r.left<b.left-2||r.right>b.right+2||r.top<b.top-2||r.bottom>b.bottom+2)mathIssues.push({text:e.textContent,rect:r,owner:box.className,box:b});}}
  const regions=[...root.querySelectorAll('.attention-guide>h2,.guide-rule,.guide-visual,.guide-result')].filter(visible).map(rect);for(let i=1;i<regions.length;i++)if(regions[i-1].bottom>regions[i].top+1)overlaps.push([regions[i-1],regions[i]]);
  return {width:innerWidth,height:innerHeight,page:document.querySelector('.attention-guide')?.dataset.guideStep??'overview',scrollRange:scroll.scrollHeight-scroll.clientHeight,clips,text,bars,mathIssues,overlaps,footer:rect(footer),documentOverflow:document.documentElement.scrollWidth>innerWidth||document.documentElement.scrollHeight>innerHeight+1,background:getComputedStyle(document.body).backgroundColor};
 });
 layouts.push({...g,name});if(g.width>=1200)await page.screenshot({path:`${output}/${name}-${g.width}x${g.height}.png`});
 assert.deepEqual(g.overlaps,[]);if(g.width>=1200)assert.deepEqual(g.mathIssues,[],JSON.stringify(g.mathIssues.slice(0,2)));
 assert.deepEqual(g.clips,[],JSON.stringify(g.clips.slice(0,4)));assert.deepEqual(g.bars,[],JSON.stringify(g.bars));assert.equal(g.documentOverflow,false);if(g.width>=1200){assert.ok(g.scrollRange<=2,`scroll ${g.scrollRange} / ${name}`);for(const r of g.text)assert.ok(r.bottom<=g.footer.top+1&&r.left>=-1&&r.right<=g.width+1,JSON.stringify(r));}else{await page.locator('.visualization-scroll').evaluate(e=>e.scrollTop=e.scrollHeight);assert.ok(await page.locator('#next').isVisible());await page.locator('.visualization-scroll').evaluate(e=>e.scrollTop=0);}
}
try{
 await page.goto(process.env.LAB_URL||'http://127.0.0.1:8880/');await page.waitForFunction(()=>document.querySelector('[data-nav-main]')&&!document.querySelector('#generate').disabled,{},{timeout:240000});
 await lightTheme('ordinary-before');await page.screenshot({path:`${output}/ordinary-before-1366x768.png`});await matrixPalette();
 await page.locator('[data-prefill-entry]').click();await overview();await actual();await layout('overview');
 const second=await page.locator('[data-pf-token]').nth(1).getAttribute('data-pf-token');await page.locator(`[data-pf-token="${second}"]`).click();await overview();await actual();assert.equal(await page.locator('.pf-tracking button[aria-pressed="true"]').getAttribute('data-pf-token'),second);
 await page.locator('select[data-pf-head]').selectOption({value:'7'});await page.locator('[data-pf-dimension]').fill('9');await page.locator('[data-pf-dimension]').dispatchEvent('change');await actual();
 await page.locator('[data-pf-expand]').click();await detail(1);await detailValues();await layout('step-1');
 for(const n of [2,3,4,5,6]){await page.locator('#next').click();await detail(n);await detailValues();await layout('step-'+n);}
 await page.locator('#next').click();await overview();assert.equal(await page.locator('select[data-pf-head]').inputValue(),'7');assert.equal(await page.locator('.pf-overview').getAttribute('data-pf-row'),second);await actual();
 await page.locator('[data-pf-expand]').click();await detail(6);await page.locator('#previous').click();await detail(5);await page.locator('[data-pf-collapse]').click();await overview();await page.locator('[data-pf-expand]').click();await detail(5);
 await page.locator('[data-pf-collapse]').click();await overview();
 for(const [width,height] of [[1440,900],[1024,768]]){await page.setViewportSize({width,height});await layout('overview');const saved=+(await page.locator('#stage-content').getAttribute('data-lesson-step'));await page.locator('[data-pf-expand]').click();await detail(saved);for(let n=saved-1;n>=1;n--){await page.locator('#previous').click();await detail(n);}for(const n of [1,2,3,4,5,6]){if(n>1){await page.locator('#next').click();await detail(n);}await layout('step-'+n);}await page.locator('[data-pf-collapse]').click();await overview();}
 const audit=await page.evaluate(()=>({actions:window.pfAudit.actions,config:window.pfAudit.config,cache:window.pfAudit.caches.at(-1)}));assert.equal(audit.actions.filter(a=>a==='prefill').length,1);assert.equal(audit.actions.filter(a=>a==='append').length,0);assert.deepEqual(errors,[]);
 await page.locator('[data-nav-main][data-stage="0"]').click();assert.equal(await page.locator('#lab').getAttribute('data-prefill-pilot'),'false');await lightTheme('ordinary-after');await page.screenshot({path:`${output}/ordinary-after-1024x768.png`});await page.locator('[data-prefill-entry]').click();await overview();await page.locator('[data-pf-expand]').click();await detail(6);await page.locator('[data-pf-collapse]').click();await overview();await lightTheme('return-to-overview');
 await page.setViewportSize({width:1366,height:768});
 await page.locator('select[data-pf-position]').selectOption({value:'0'});await actual();await page.locator('select[data-pf-head]').selectOption({value:String(audit.config.heads-1)});await actual();await page.locator('[data-pf-dimension]').fill(String(audit.config.headDim-1));await page.locator('[data-pf-dimension]').dispatchEvent('change');await actual();await page.locator('[data-pf-expand]').click();await detail(6);await detailValues();await page.locator('[data-pf-collapse]').click();await overview();
 for(const sel of ['[data-playback-toggle]','#replay-play','#generate','#run'])await page.locator(sel).dispatchEvent('click');await page.waitForTimeout(500);assert.equal(await page.evaluate(()=>window.pfAudit.actions.filter(a=>a==='append').length),0);
 await page.locator('[data-nav-main][data-stage="11"]').click();await page.locator('[data-ar-advance]').click();await page.waitForSelector('.autoregressive-lesson[data-ar-cursor="1"][data-ar-ready="true"]',{timeout:120000});await page.locator('[data-prefill-entry]').click();await overview();assert.equal(await page.locator('.pf-context').getAttribute('data-pf-record'),'1');assert.match(await page.locator('.pf-status').innerText(),/Prompt Tokens\s*33/);await actual();await page.locator('#previous').click();if(await page.locator('[data-pl-ready]').count())await page.locator('[data-nav-main][data-stage="11"]').click();await page.waitForSelector('.autoregressive-lesson[data-ar-cursor="1"]');
 const finalActions=await page.evaluate(()=>window.pfAudit.actions);assert.equal(finalActions.filter(a=>a==='prefill').length,1);assert.equal(finalActions.filter(a=>a==='append').length,1);
 await page.locator('#reset').dispatchEvent('click');await page.waitForFunction(()=>window.pfAudit.actions.filter(a=>a==='prefill').length===2&&!document.querySelector('#generate').disabled,{},{timeout:120000});await page.locator('[data-prefill-entry]').click();await overview();assert.equal(await page.locator('.pf-context').getAttribute('data-pf-record'),'2');await page.locator('[data-pf-expand]').click();await detail(1);
 await page.locator('[data-nav-main][data-stage="4"]').click();await page.waitForSelector('.attention-guide');for(let n=2;n<=5;n++){await page.locator('#next').click();await detail(n);}await page.locator(`[data-attention-token="${+second+1}"]`).click();await page.locator('[data-attention-head]').selectOption({value:'7'});await page.locator('#layer').selectOption({value:'3'});await page.locator('[data-attention-mode]').click();await page.waitForSelector('.attention-lesson[data-mode="explore"]');
 const legacy=await page.locator('.attention-lesson').evaluate(e=>({row:e.dataset.attentionQuery,head:e.dataset.attentionSelectedHead}));await page.locator('[data-prefill-entry]').click();await overview();await actual();await page.locator('[data-pf-expand]').click();await detail(1);assert.equal(await page.locator('.attention-lesson').getAttribute('data-mode'),'guided');await detailValues();await page.locator('[data-pf-collapse]').click();await overview();await page.locator('#previous').click();if(await page.locator('[data-pl-ready]').count())await page.locator('[data-nav-main][data-stage="4"]').click();await page.waitForSelector('.attention-lesson[data-mode="explore"]');assert.equal(await page.locator('#layer').inputValue(),'3');assert.deepEqual(await page.locator('.attention-lesson').evaluate(e=>({row:e.dataset.attentionQuery,head:e.dataset.attentionSelectedHead})),legacy);
 assert.deepEqual(errors,[]);
 await writeFile(`${output}/layout-checks.json`,JSON.stringify({layouts,errors,audit,detailSourceChecks,themeChecks,matrixChecks,restoredToken:second,restoredHead:7,manual:true,courseReused:true,decodeDoesNotReplacePrefill:true,actualResetStartsNewRecord:true,noHiddenPlayback:true,legacyLayerTokenHeadAndExplorationRestored:true},null,2)+'\n');
 assert.deepEqual(themeChecks.filter(c=>c.pilot&&c.contrast.length).map(c=>({name:c.name,contrast:c.contrast})),[],'pilot text contrast');
 console.log(`PASS: ${layouts.length} layouts, ${detailSourceChecks} native detail values, same Token/head/page on return; viewing performs no inference, explicit external Decode preserves Prefill, explicit reset starts new record.`);
}catch(e){await page.screenshot({path:`${output}/failure.png`,fullPage:true});console.log('STATE',await page.locator('#model-message').textContent(),errors);throw e;}finally{await browser.close();}
