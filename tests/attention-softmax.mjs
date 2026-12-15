import assert from 'node:assert/strict';
import {softmaxRow} from '../tensor-data.js';
import {softmaxRowsMarkup,softmaxKeyMarkup,softmaxFormula,softmaxNotes} from '../attention-softmax.js';

// Deliberately place the maximum outside the initial visible window. Test fixtures only.
for(const [T,q] of [[33,24],[33,0],[33,32],[5,2]]){
 const masked=Array.from({length:T},(_,j)=>j>q?-Infinity:j===0?12:Math.sin(j)*3);
 const original=[...masked],r={masked,...softmaxRow(masked,true)};r.actual=r.probability;
 const model={query:q,a:{K:{shape:[T,64]},row:i=>{assert.equal(i,q);return r;}},lesson:{tokens:[{position:q,label:'测试 Token'}]}};
 const expected={Masked:r.masked,Centered:r.masked.map(x=>x-r.max),Exp:r.exp,A:r.actual};
 for(const key of [0,q,T-1]){
  const table=softmaxRowsMarkup(model,key),rows=[...table.matchAll(/<tr data-softmax-stage="([^"]+)">([\s\S]*?)<\/tr>/g)];
  assert.deepEqual(rows.map(m=>m[1]),['Masked','Centered','Exp','A']);
  for(const [,role,html] of rows){
   const cells=[...html.matchAll(/data-comparison-value="([^"]+)" data-role="([^"]+)" data-position="(\d+)"/g)];
   assert.deepEqual(cells.map(m=>+m[3]),Array.from({length:T},(_,j)=>j),'every stage uses exactly the same ordered Keys');
   for(const [,actual,name,j] of cells){assert.equal(name,role);assert.equal(+actual,expected[role][+j]);}
   assert.equal((html.match(/aria-pressed="true"/g)||[]).length,1);
  }
  const detail=softmaxKeyMarkup(model,key);
  assert.ok(detail.includes(`data-softmax-denominator="${r.denominator}"`));
  assert.equal((detail.match(/<li(?: |>)/g)||[]).length,4);
  for(const [,actual,role,j] of detail.matchAll(/data-comparison-value="([^"]+)" data-role="([^"]+)" data-position="(\d+)"/g)){
   assert.equal(+j,key);assert.equal(+actual,expected[role][key]);
  }
  if(key>q){assert.ok(detail.includes('−∞'));assert.ok(detail.includes('data-comparison-value="0" data-role="Exp"'));assert.ok(detail.includes('data-comparison-value="0" data-role="A"'));}
 }
 assert.equal(r.denominator,Array.from(r.exp).reduce((s,x)=>s+x,0));
 assert.ok(Math.abs(Array.from(r.actual).reduce((s,x)=>s+x,0)-1)<1e-6);
 for(let j=q+1;j<T;j++){assert.equal(r.exp[j],0);assert.equal(r.actual[j],0);}
 if(q===24)assert.ok(Array.from(r.actual).slice(19,28).reduce((s,x)=>s+x,0)<.01,'local window must retain its small mass, never be renormalized');
 assert.deepEqual(masked,original,'presentation never changes the score record');
}
assert.ok(softmaxFormula().includes('<mi>A</mi>')&&softmaxFormula().includes('<mi>S</mi>'));
assert.match(softmaxNotes(),/数值溢出/);assert.match(softmaxNotes(),/贡献比例/);assert.match(softmaxNotes(),/不代表/);
console.log('PASS: four aligned full-row stages; complete denominator with maximum outside window; future −∞→−∞→0→0; sum≈1; linked detail values; no source mutation.');
