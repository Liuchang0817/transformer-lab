import assert from 'node:assert/strict';
import {matrix} from '../tensor-data.js';
import {paintMatrixLesson} from '../matrix-lesson.js';

const source=(values,name='test')=>matrix({name,shape:[1,values.length],get:(i,j)=>values[j]});
function workbench(scene){
  const readout={textContent:''},root={dataset:{}};
  return {active:true,scene,ui:{row:0,col:1,k:0},lessonAnchor:{k:0},config:{headDim:4},
    root:{querySelector:s=>s==='.matrix-lesson-readout'?readout:root},
    views:new Map(['A','B','C'].map(key=>[key,{state:{row:0,col:1},root:{dataset:{}},draw(){}}])),
    readout};
}
const input=[-2,1,3,-4],gamma=[1,.5,-1,2],meanSquare=input.reduce((s,x)=>s+x*x,0)/4,divisor=Math.sqrt(meanSquare+1e-6),normalized=input.map(x=>x/divisor),actual=normalized.map((x,i)=>x*gamma[i]);
const norm=workbench({kind:'norm',name:'RMSNorm',A:source(input),C:source(actual),gamma,record:{meanSquare,divisor,rms:Math.sqrt(meanSquare)}});
norm.lessonNormPrefix=Float64Array.from([0,4,5,14,30]);
function paint(w,effect,progress){const plan={effect,action:effect};w.lessonPlan=plan;paintMatrixLesson.call(w,plan,progress);}
paint(norm,'square',.5);assert.equal(norm.views.get('A').teaching.valueAt(0,0,-2),4);assert.equal(norm.views.get('A').teaching.valueAt(0,2,3),3);
paint(norm,'mean',1);assert.match(norm.readout.textContent,/30/);assert.equal(norm.scene.A.get(0,0),-2);
paint(norm,'normalize',1);for(let d=0;d<4;d++)assert.equal(norm.views.get('C').teaching.valueAt(0,d,actual[d]),normalized[d]);
paint(norm,'gamma',0);assert.equal(norm.views.get('C').teaching.valueAt(0,1,actual[1]),normalized[1]);
paint(norm,'gamma',1);for(let d=0;d<4;d++)assert.equal(norm.views.get('C').teaching.valueAt(0,d,actual[d]),actual[d]);

const masked=[1,2,-Infinity,-Infinity],max=2,exp=masked.map(x=>Math.exp(x-max)),denominator=exp.reduce((a,b)=>a+b,0),prob=exp.map(x=>Math.fround(x/denominator));
const softmax=workbench({name:'Softmax',A:source(masked),C:source(prob),attention:{row:()=>({masked,max,exp,denominator,actual:prob})}});
paint(softmax,'center',1);for(let j=0;j<4;j++)assert.equal(softmax.views.get('C').teaching.valueAt(0,j,prob[j]),masked[j]-max);
paint(softmax,'exponent',1);for(let j=0;j<4;j++)assert.equal(softmax.views.get('C').teaching.valueAt(0,j,prob[j]),exp[j]);
paint(softmax,'denominator',1);assert.match(softmax.readout.textContent,/当前指数和=/);
paint(softmax,'probability',0);assert.equal(softmax.views.get('C').teaching.valueAt(0,0,prob[0]),exp[0]);
paint(softmax,'probability',1);for(let j=0;j<4;j++)assert.equal(softmax.views.get('C').teaching.valueAt(0,j,prob[j]),prob[j]);
assert.equal(softmax.scene.A.get(0,2),-Infinity);assert.equal(softmax.scene.C.get(0,2),0);

const left=[2,-1,3],right=[4,5,-2],products=left.map((x,i)=>x*right[i]),prefix=[0,8,3,-3];
const multiply=workbench({name:'A×B',A:source(left),B:source(right),C:source([-3])});
multiply.trace={n:3,left,right,products,prefix};multiply.paintTrace=()=>{};
paint(multiply,'products',0);assert.equal(multiply.views.get('C').teaching.valueAt(0,1,-3),8);
paint(multiply,'accumulate',1);assert.equal(multiply.views.get('C').teaching.valueAt(0,1,-3),-3);
assert.equal(multiply.scene.C.get(0,0),-3);
console.log('PASS: numerical teaching overlays: progressive squares, full-vector mean, normalization/Gamma, stable Softmax/exponents/denominator/causal zeros, product/prefix sum; source tensors unchanged.');
