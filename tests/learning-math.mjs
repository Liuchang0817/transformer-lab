import assert from 'node:assert/strict';
import { stableSoftmax, dot, variance, entropy, shiftExperiment, scalingExperiment, ropeExperiment, rmsExperiment, residualExperiment, silu, siluDerivative, temperatureExperiment } from '../learning-math.js';
import { renderLearningPanel } from '../learning-lab.js';
const near=(a,b,tolerance=1e-10)=>assert.ok(Math.abs(a-b)<=tolerance,`${a} != ${b}`);
const expected=[.2,.3,.5],scores=[Math.log(2),Math.log(3),Math.log(5)];
stableSoftmax(scores).forEach((p,i)=>near(p,expected[i]));
for(const shift of [-10000,-100,0,100,10000])near(shiftExperiment(scores,shift).error,0,1e-12);
assert.deepEqual(stableSoftmax([-Infinity,-Infinity]),[0,0]);
const masked=stableSoftmax([0,-Infinity,0]);near(masked[0],.5);assert.equal(masked[1],0);
for(let k=0;k<3;k++){
  const changed=scores.slice(),delta=1e-5;changed[k]+=delta;
  const p=stableSoftmax(scores),next=stableSoftmax(changed);
  for(let j=0;j<3;j++)near((next[j]-p[j])/delta,p[j]*((j===k?1:0)-p[k]),1e-6);
}
for(const dimension of [4,16,64,256]){
  const sample=scalingExperiment(dimension);
  near(variance(sample.scaled),variance(sample.raw)/dimension);
  assert.ok(sample.rawVariance/dimension>.6&&sample.rawVariance/dimension<1.4);
}
for(const pair of [0,1,17,31])for(const shift of [-12,0,20]){
  const q=[1.25,-.7],k=[-.2,2],a=ropeExperiment(q,k,13,4,pair),b=ropeExperiment(q,k,13+shift,4+shift,pair);
  near(a.dot,b.dot);near(b.dot,b.relativeDot);near(dot(q,q),dot(b.q,b.q));
}
const input=[2,-4,.5,1],gamma=[1,.5,-2,3];
for(const scale of [.2,1,3])near(rmsExperiment(input,gamma,scale,0).error,0);
assert.deepEqual(residualExperiment(input,[1,2,3,4],0),input);
assert.deepEqual(residualExperiment(input,[1,2,3,4],1),[3,-2,3.5,5]);
for(const g of [-6,-2,0,1,6])near((silu(g+1e-5)-silu(g-1e-5))/2e-5,siluDerivative(g),1e-9);
const logits=new Float32Array([1,2,3,-7,0]);
const cold=temperatureExperiment(logits,.4,5),warm=temperatureExperiment(logits,1.8,5);
assert.ok(cold.entropy<warm.entropy);assert.equal(cold.top[0].id,warm.top[0].id);
near(cold.top.reduce((s,r)=>s+r.probability,0)+cold.other,1);
const tau=.8,eps=1e-5,mid=temperatureExperiment(logits,tau,5);
const numerical=(temperatureExperiment(logits,tau+eps,5).entropy-temperatureExperiment(logits,tau-eps,5).entropy)/(2*eps);
const mean=mid.probabilities.reduce((s,p,i)=>s+p*logits[i],0),weightedVariance=mid.probabilities.reduce((s,p,i)=>s+p*(logits[i]-mean)**2,0);
near(numerical,weightedVariance/(tau**3*Math.LN2),1e-8);
near(entropy([.5,.5]),1);
for(let stage=0;stage<12;stage++)for(const depth of ['intuition','calculation','derivation']){
  const view=renderLearningPanel({stage,depth,layerIndex:0,row:0,head:0,rows:[],trace:{ids:[]},round:{config:{temperature:.7}},roundIndex:0,tokenById:id=>String(id)});
  assert.ok(!view.panel.includes('undefined')&&!view.panel.includes('NaN'),`cold start ${stage}/${depth}`);
}
console.log('PASS: Softmax invariance/Jacobian, masked zeros, scaling variance, RoPE relative rotations, RMS scaling conditions, residual identity, SiLU derivative and full-distribution temperature entropy.');
