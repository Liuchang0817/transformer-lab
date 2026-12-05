import assert from 'node:assert/strict';
import {matrix,denseMatrix,at,sliceMatrix,transpose,addMatrix,multiplyElements,scaleMatrix,causalMask,softmaxMatrix,softmaxRow,dotTrace,overview,gqaHead,attentionMatrices} from '../tensor-data.js';
import {createTensorInspection,describeModel} from '../tensor-inspection.js';
import {matrixMarkup,RemoteMatrix} from '../matrix-view.js';
import {buildMatrixScene,MatrixMultiplication} from '../matrix-workbench.js';
const near=(a,b,e=1e-6)=>assert.ok(Math.abs(a-b)<=e,`${a} != ${b}`);
const A=denseMatrix('A',new Float32Array([1,2,3,4,5,6]),[2,3]);
assert.equal(at(A,1,2),6);assert.throws(()=>at(A,2,0),RangeError);
assert.throws(()=>denseMatrix('bad',[1],[2,3]),RangeError);
const columnMajor=denseMatrix('column',[1,4,2,5,3,6],[2,3],{layout:'column-major'});
for(let i=0;i<2;i++)for(let j=0;j<3;j++)assert.equal(at(columnMajor,i,j),at(A,i,j));
const strided=denseMatrix('strided',[99,1,2,3,99,4,5,6],[2,3],{offset:1,strides:[4,1]});
assert.equal(at(strided,1,2),6);
assert.deepEqual(Array.from(sliceMatrix(A,{row:1,col:1,rows:1,cols:2}).values),[5,6]);
const AT=transpose(A);assert.deepEqual(AT.shape,[3,2]);assert.equal(at(AT,2,1),6);assert.equal(at(transpose(AT),1,2),6);
const B=denseMatrix('B',[2,1,0,3,4,5],[3,2]),trace=dotTrace(A,B,1,1,{bias:.5,actual:49.5});
assert.equal(trace.result,49.5);assert.deepEqual(Array.from(trace.products),[4,15,30]);assert.deepEqual(Array.from(trace.prefix),[0,4,19,49]);
assert.equal(at(addMatrix(A,A),1,2),12);assert.equal(at(multiplyElements(A,A),1,2),36);assert.equal(at(scaleMatrix(A,.5),1,2),3);
assert.throws(()=>addMatrix(A,B),RangeError);assert.throws(()=>dotTrace(A,A,0,0),RangeError);
const scores=denseMatrix('scores',[1000,1001,1002,-1,2,3,0,0,0],[3,3]),masked=causalMask(scores),prob=softmaxMatrix(masked);
assert.equal(at(masked,0,1),-Infinity);assert.equal(at(prob,0,1),0);assert.equal(at(prob,0,0),1);
for(let i=0;i<3;i++)near(Array.from({length:3},(_,j)=>prob.get(i,j)).reduce((a,b)=>a+b,0),1);
assert.deepEqual(Array.from(softmaxRow([-Infinity,-Infinity]).probability),[0,0]);
const big=matrix({id:'large',shape:[513,897],get:(i,j)=>i===512&&j===896?461:0}),ov=overview(big,32,64);
assert.equal(ov.values.length,32*64);assert.ok(ov.values.at(-1)>0,'all elements, including the last element, contribute to full overview');
assert.equal(ov.counts.reduce((a,b)=>a+b,0),513*897);
const html=matrixMarkup('A',big);assert.equal((html.match(/<canvas/g)||[]).length,2);assert.ok(html.includes('[513, 897]'));assert.equal((html.match(/<td/g)||[]).length,0,'no DOM cell per matrix element');
const config={heads:6,kvHeads:2,headDim:2,width:12,intermediate:8};
assert.equal(gqaHead(2,config),0);assert.equal(gqaHead(3,config),1);assert.equal(gqaHead(5,config),1);assert.throws(()=>gqaHead(6,config),RangeError);
const rows=Array.from({length:3},(_,i)=>({layers:[{q:Float32Array.from({length:12},(_,d)=>(i+1)*(d+1)/10),k:Float32Array.from([i+1,.5,i+2,-.25]),v:Float32Array.from([i,1,i+2,-1]),weights:[],mixed:new Float32Array(12)}]}));
for(let i=0;i<3;i++)for(let h=0;h<6;h++){
  const a=rows[i].layers[0],kv=gqaHead(h,config),s=Float32Array.from({length:i+1},(_,j)=>{let sum=0;for(let d=0;d<2;d++)sum+=a.q[h*2+d]*rows[j].layers[0].k[kv*2+d];return sum/Math.sqrt(2);});
  const r=softmaxRow(s,true);a.weights.push(Float32Array.from(r.probability));
  for(let d=0;d<2;d++){let sum=0;for(let j=0;j<=i;j++)sum+=a.weights[h][j]*rows[j].layers[0].v[kv*2+d];a.mixed[h*2+d]=sum;}
}
for(let h=0;h<6;h++){
  const att=attentionMatrices(rows,0,h,config);assert.deepEqual(att.KT.shape,[2,3]);
  for(let i=0;i<3;i++){
    for(let j=0;j<3;j++){assert.equal(att.actual.get(i,j),att.row(i).probability[j]);if(j>i){assert.equal(att.actual.get(i,j),0);assert.equal(att.masked.get(i,j),-Infinity);}}
    for(let d=0;d<2;d++)near(dotTrace(att.actual,att.V,i,d).result,att.H.get(i,d));
  }
}
const w={rows:2,columns:3,weight:Int8Array.from([1,-2,3,4,5,-6]),scale:Float32Array.from([.5,.25])};
const fake={embedding:w,blocks:[Object.fromEntries(['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'].map(n=>[n,[w,Float32Array.from([.1,.2])]]))],rope:[{cos:new Float32Array(1)}]};
const inspect=createTensorInspection(fake),before=Array.from(w.weight),tile=inspect({name:'q_proj',transposed:true,row:0,col:1,rows:3,cols:1});
assert.deepEqual(tile.shape,[3,2]);assert.deepEqual(Array.from(tile.quantized),[4,5,-6]);assert.deepEqual(Array.from(tile.values),[1,1.25,-1.5]);assert.equal(tile.scales[0],.25);
assert.throws(()=>inspect({name:'q_proj',row:-1}),RangeError);assert.throws(()=>inspect({name:'q_proj',rows:100000}),RangeError);assert.throws(()=>inspect({name:'bad'}),RangeError);
const overviewReply=inspect({name:'q_proj',mode:'overview',transposed:true});assert.equal(overviewReply.values.length,6);assert.deepEqual(Array.from(w.weight),before);
const remote=new RemoteMatrix({id:'W',name:'Wᵀ',shape:[3,2],storedShape:[2,3],tensor:'q_proj',layer:0,transposed:true,request:async query=>inspect(query)});
await remote.ensure({row:0,col:0,rows:3,cols:2});assert.equal(remote.get(2,1),-1.5);assert.equal(remote.metadata(2,1).storedRow,1);
const multiplication=new MatrixMultiplication({A,B:remote,C:matrix({id:'C',shape:[2,2],get:()=>0}),bias:true});
const rt=await multiplication.trace(1,1);near(rt.result,4*1+5*1.25-6*1.5+Math.fround(.2));
assert.deepEqual(describeModel(fake).tensors.q_proj,[2,3]);
console.log('PASS: matrix shape, row/column-major/strided slices, transpose, dot products/prefix sums/bias, addition/Hadamard/scaling, stable row Softmax, causal zeros, complete overview aggregation, bounded DOM, configurable GQA, runtime probabilities/aggregation, INT8 vs dequantization and read-only bounded remote slices.');
