import assert from 'node:assert/strict';
import { distribution, choose, TOKEN_VOCAB } from '../engine.js';
import { tensorStats, tensorDifference, attentionRow, attentionContribution, samplingReason, renderInferenceExplorer } from '../inference-explorer.js';
const near=(a,b,eps=1e-7)=>assert.ok(Math.abs(a-b)<=eps,`${a} != ${b}`);
const config={temperature:1,method:'sample',k:2,p:.6,seed:42};
const logits=Float32Array.from([Math.log(5),Math.log(3),Math.log(2)]);
const base=distribution(logits,config);
base.forEach((r,i)=>near(r.prob,[.5,.3,.2][i]));
const cold=distribution(logits,{...config,temperature:.5});
assert.deepEqual(cold.map(r=>r.id),base.map(r=>r.id));
assert.ok(cold[0].prob>base[0].prob);
for(const method of ['sample','greedy','top-k','top-p','top-k-p']){
  const rows=distribution(logits,{...config,method});
  near(rows.reduce((s,r)=>s+r.filtered,0),1);
  assert.ok(rows[0].keep);
  assert.ok(rows.every(r=>r.filtered>=0));
  assert.ok(rows.filter(r=>r.keep).every((r,i)=>r.id===rows[i].id),'candidate set is a prefix');
  assert.ok(rows.slice(0,3).every((r,i)=>samplingReason(r,i,rows,{...config,method}).length));
  for(const u of [0,.49999,.5,.999999])assert.ok(rows.find(r=>r.id===choose(rows,u)).keep);
}
assert.equal(distribution(logits,{...config,method:'top-p'}).filter(r=>r.keep).length,2,'include threshold crossing item');
assert.equal(distribution(logits,{...config,method:'top-k-p'}).filter(r=>r.keep).length,1,'Top-p uses renormalized Top-k mass');
assert.equal(distribution(logits,{...config,method:'top-k',k:1}).filter(r=>r.keep).length,1);
assert.equal(distribution(logits,{...config,method:'top-p',p:1}).filter(r=>r.keep).length,3);
const padded=new Float32Array(TOKEN_VOCAB+1);padded[TOKEN_VOCAB]=10000;
const valid=distribution(padded,{...config,method:'top-p',p:1});
assert.equal(valid.length,TOKEN_VOCAB);assert.ok(valid.every(r=>r.id<TOKEN_VOCAB));
for(const temperature of [0,-1,NaN,Infinity])assert.throws(()=>distribution(logits,{...config,temperature}));
assert.throws(()=>distribution(logits,{...config,method:'top-k',k:1.5}));
assert.throws(()=>distribution(logits,{...config,method:'top-p',p:0}));
const stats=tensorStats([-2,0,2,-Infinity]);
assert.equal(stats.min,-2);assert.equal(stats.max,2);assert.equal(stats.mean,0);assert.equal(stats.masked,1);
assert.equal(stats.histogram.reduce((a,b)=>a+b),3);near(stats.rms,Math.sqrt(8/3));
assert.equal(tensorStats([]).min,null);
const diff=tensorDifference([1,5,-Infinity],[0,3,-Infinity]);
assert.equal(diff.max,2);near(diff.rms,Math.sqrt(2.5));assert.equal(diff.changedMask,0);
assert.equal(tensorDifference([0],[]),null);assert.equal(tensorDifference([0],[-Infinity]).changedMask,1);

// Explicit synthetic fixture for unit tests only. UI renderers always receive
// actual model records; this verifies FP32 reconstruction and GQA boundaries.
const rows=Array.from({length:3},(_,i)=>({layers:[{
  q:Float32Array.from({length:896},(_,d)=>(d%7-3)*.1),
  k:Float32Array.from({length:128},(_,d)=>(d%5-2)*.2*(i+1)),
  v:Float32Array.from({length:128},(_,d)=>d+i),weights:[],mixed:new Float32Array(896),
}]}));
for(let i=0;i<3;i++)for(let h=0;h<14;h++){
  const a=rows[i].layers[0],scores=rows.slice(0,i+1).map(r=>{
    let dot=0;for(let d=0;d<64;d++)dot+=a.q[h*64+d]*r.layers[0].k[Math.floor(h/7)*64+d];return Math.fround(dot/8);
  });
  const max=Math.max(...scores),exps=scores.map(x=>Math.exp(x-max)),sum=exps.reduce((a,b)=>a+b);
  a.weights[h]=Float32Array.from(exps,x=>Math.fround(x)/sum);
  for(let d=0;d<64;d++)a.mixed[h*64+d]=a.weights[h].reduce((s,w,j)=>s+w*rows[j].layers[0].v[Math.floor(h/7)*64+d],0);
}
for(const h of [0,6,7,13]){
  const data=attentionRow(rows,0,1,h);
  assert.equal(data.kv,Math.floor(h/7));assert.equal(data.masked[2],-Infinity);assert.equal(data.actual[2],0);assert.equal(data.exp[2],0);
  data.reconstructed.forEach((x,j)=>near(x,data.actual[j],0));
  near(data.actual.reduce((a,b)=>a+b),1);
  for(const d of [0,17,63]){const c=attentionContribution(rows,0,1,h,d);near(c.sum,c.actual,1e-5);assert.equal(c.terms[2].contribution,0);}
}
for(let stage=0;stage<12;stage++){
  const html=renderInferenceExplorer({stage,rows:[],trace:{ids:[]}});
  assert.ok(!html.includes('undefined')&&!html.includes('NaN'));
}
console.log('PASS: sampling pipeline/boundaries/padding, tensor statistics/differences, GQA attention FP32 reconstruction, causal zeros and weighted provenance.');
