import assert from 'node:assert/strict';
import {denseMatrix,dotTrace,transpose} from '../tensor-data.js';
import {maskRowMarkup,softmaxProcessMarkup} from '../attention-comparison.js';
import {slideFormula,slideSlice,slideDiagram,slideExample} from '../attention-slides.js';
const T=7,D=4,q=2;
const values=Float32Array.from({length:T*D},(_,i)=>(i-10)/7),keys=Float32Array.from({length:T*D},(_,i)=>(i%9-4)/5),v=Float32Array.from(values,x=>x/2),weights=Float32Array.from({length:T*T},(_,p)=>p%T<=Math.floor(p/T)?1/(Math.floor(p/T)+1):0);
const a={Q:denseMatrix('Q',values,[T,D]),K:denseMatrix('K',keys,[T,D]),V:denseMatrix('V',v,[T,D]),actual:denseMatrix('A',weights,[T,T]),H:denseMatrix('H',values,[T,D]),kv:1};a.KT=transpose(a.K);
a.raw={get:(i,j)=>dotTrace(a.Q,a.KT,i,j).result};
a.row=i=>{const raw=Array.from({length:T},(_,j)=>a.raw.get(i,j)),scaled=raw.map(x=>x/Math.sqrt(D)),masked=scaled.map((x,j)=>j>i?-Infinity:x),max=Math.max(...masked),exp=masked.map(x=>Math.exp(x-max)),denominator=exp.reduce((s,x)=>s+x,0);return {raw,scaled,masked,max,exp,denominator,actual:Array.from({length:T},(_,j)=>a.actual.get(i,j))};};
const model={a,query:q,c:{headDim:D,heads:8,kvHeads:2,tensors:{q_proj:[32,32],k_proj:[8,32],v_proj:[8,32]}},lesson:{tokens:[0,1,2,3].map(position=>({position,label:`真实 Token ${position}`}))},plan:{lesson:2}};
const projectionFor=m=>({input:new Float32Array(32),...Object.fromEntries(['Q','K','V'].map(name=>[name,Float32Array.from({length:m.c.headDim},(_,d)=>m.a[name].get(m.query,d))]))});
model.projection=projectionFor(model);
const original=[...values,...keys,...weights,...v];
assert.deepEqual(slideSlice(model,6,3),{rows:[0,1,6],cols:[1,2,3]});
const state={selectedKey:6,term:3,dimension:1,kind:'Q',scaled:true};
for(const step of [1,2,5]){
 model.plan.lesson=step;const html=slideDiagram(model,state);assert.ok(html.includes('data-raw-value'));assert.ok((html.match(/class="slide-value"/g)||[]).length<=24);
 for(const match of html.matchAll(/<span class="slide-value"[^>]+>/g)){
  const attrs=Object.fromEntries([...match[0].matchAll(/([\w-]+)="([^"]*)"/g)].map(m=>[m[1],m[2]]));
  const role=attrs['data-role'],pos=Number(attrs['data-position']??q),dim=Number(attrs['data-dim']??0),value=Number(attrs['data-raw-value']);
  const expected=role==='Score'?a.row(q).scaled[pos]:role==='A'?a.actual.get(q,pos):role==='H'?a.H.get(q,dim):a[role].get(role==='Q'?q:pos,dim);
  assert.equal(value,expected,`${role}[${pos},${dim}] must be original data`);
 }
}
model.plan.lesson=2;const trace=()=>dotTrace(a.Q,a.KT,q,6,{actual:a.raw.get(q,6)}),example=slideExample(model,{...state,trace});
assert.ok(example.includes('未缩放'));assert.ok(example.includes('完整 4 项参与'));assert.ok(example.includes('data-role="RawScore"'));assert.ok(example.includes('data-role="Score"'));assert.ok(example.includes('⋯'));assert.ok(example.includes('<mn>4</mn>'));assert.ok(example.includes('≈'),'rounded cutouts must not assert exact rounded arithmetic');
assert.ok(slideFormula(1).includes('<msup>'));assert.ok(slideFormula(1).includes('<mi>b</mi>'),'actual biases retained');assert.ok(slideFormula(2).includes('<mfrac>'));assert.ok(!slideFormula(2,false).includes('<mfrac>'));
for(let step=1;step<=6;step++)assert.ok(slideFormula(step).includes('<math'));
assert.deepEqual([...values,...keys,...weights,...v],original);
console.log('PASS: bounded actual Q/K/Score and Weight/Value/Output cutouts, exact source indices, dynamic dimensions, projection transpose/bias, scaled/unscaled formula, honest omitted terms and read-only data.');

// Prefixes remain fixed: page 1 shows five dimensions, page 2 shows six.
const wide={...model,c:{...model.c,headDim:7},a:{...a,Q:denseMatrix('Q',Float32Array.from({length:T*7},(_,i)=>i/11),[T,7]),K:denseMatrix('K',Float32Array.from({length:T*7},(_,i)=>i/13),[T,7]),V:denseMatrix('V',Float32Array.from({length:T*7},(_,i)=>i/17),[T,7])}};
wide.projection=projectionFor(wide);
for(const step of [1,2]){wide.plan={lesson:step};const html=slideDiagram(wide,state),dims=[...html.matchAll(/data-role="Q"[^>]*data-dim="(\d+)"/g)].map(m=>+m[1]);assert.deepEqual(dims,step===1?[0,1,2,3,4]:[0,1,2,3,4,5]);if(step===1)for(const name of ['K','V'])assert.equal((html.match(new RegExp(`data-role="${name}"`,'g'))||[]).length,5);}
model.plan={lesson:3};const row=maskRowMarkup(model,6);assert.ok(row.includes('data-position="6"'));assert.ok(row.includes('data-comparison-value="-Infinity"'));assert.ok(row.includes(`Query ${q}`));
for(const j of [0,q,q+1,T-1]){
 const html=softmaxProcessMarkup(model,j),r=a.row(q),expected={Masked:r.masked[j],Centered:r.masked[j]-r.max,Exp:r.exp[j],A:r.actual[j]??0};
 for(const m of html.matchAll(/data-comparison-value="([^"]+)" data-role="([^"]+)" data-position="(\d+)"/g)){assert.equal(+m[3],j);assert.equal(+m[1],expected[m[2]]);}
 assert.ok(html.includes('减最大值')&&html.includes('指数运算')&&html.includes('本行指数和'));
 if(j>q)assert.ok(html.includes('data-comparison-value="0" data-role="A"'));
}
assert.deepEqual([...values,...keys,...weights,...v],original);
console.log('PASS: exact first-five dimensions, arbitrary-position Mask comparisons, stable Softmax selected arithmetic, future -Infinity/exponent zero/weight zero; no source mutation.');

// Every Score item is present; the compact Key excerpt follows the selected item.
wide.plan={lesson:2};
for(const selectedKey of [0,3,T-1]){
 const html=slideDiagram(wide,{...state,selectedKey}),r=wide.a.row(q);
 assert.equal((html.match(/data-role="Score"/g)||[]).length,T);
 assert.ok(html.includes(`data-slide-key="${selectedKey}" aria-pressed="true"`));
 for(const m of html.matchAll(/data-raw-value="([^"]+)" data-role="([^"]+)" data-position="(\d+)" data-dim="(\d+)"/g)){
  const [,actual,role,j,d]=m;
  assert.equal(+actual,role==='Score'?r.scaled[+j]:wide.a[role].get(+j,+d));
 }
 const example=slideExample(wide,{...state,selectedKey});
 assert.ok(example.includes(`data-raw-value="${r.raw[selectedKey]}" data-role="RawScore"`));
 assert.ok(example.includes(`data-raw-value="${r.scaled[selectedKey]}" data-role="Score"`));
}
console.log('PASS: six Query/Key dimensions, all Score positions, linked selection, raw and scaled values shown together.');
