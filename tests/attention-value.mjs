// Real-weight acceptance for guided page 5. No substitute model or sample output.
import assert from 'node:assert/strict';
import {readFile,mkdir,writeFile} from 'node:fs/promises';
import {dirname} from 'node:path';
import {Qwen2} from '../qwen2-runtime.js';
import {Qwen2Tokenizer} from '../qwen2-tokenizer.js';
import {prepareQuestion} from '../lesson.js';
import {QUESTION,SYSTEM_PROMPT} from '../engine.js';
import {describeModel} from '../tensor-inspection.js';
import {attentionMatrices} from '../tensor-data.js';
import {valueTrace,valueDiagram,valueCalculation,valueFormula} from '../attention-value.js';

const json=async p=>JSON.parse(await readFile(new URL('../'+p,import.meta.url),'utf8'));
const manifest=await json('qwen2.5/q8-v1/weights.json'),weights={};
for(const shard of manifest.shards){
 const bytes=new Uint8Array(await readFile(new URL('../qwen2.5/q8-v1/'+shard.file,import.meta.url)));
 for(const [name,tensor] of Object.entries(shard.tensors)){
  const {kind,shape,offset,scaleOffset}=tensor,size=shape.reduce((a,b)=>a*b,1);
  weights[name]=kind==='float'?new Float32Array(bytes.buffer,offset,size):{weight:new Int8Array(bytes.buffer,offset,size),scale:new Float32Array(bytes.buffer,scaleOffset,shape[0]),rows:shape[0],columns:shape[1]};
 }
}
const tokenizer=new Qwen2Tokenizer(await json('qwen2.5/tokenizer.json'));
const lesson=prepareQuestion(QUESTION,tokenizer,SYSTEM_PROMPT),runtime=new Qwen2(weights),rows=lesson.promptIds.map(id=>runtime.forward(id)),c=describeModel(runtime),T=rows.length;
const before={length:runtime.length,v:rows.flatMap(r=>Array.from(r.layers[0].v)),mixed:rows.flatMap(r=>Array.from(r.layers[0].mixed)),cache:runtime.cache[0].map(e=>Array.from(e.v))};
let checks=0,exact=0,maxError=0,example;
const heads=[...new Set([0,c.heads/c.kvHeads,c.heads-1])],layers=[0,c.layers-1];
for(const layer of layers)for(const head of heads){
 const a=attentionMatrices(rows,layer,head,c,T);
 for(const token of lesson.tokens){
  const model={a,c,head,query:token.position,lesson};
  for(let dimension=0;dimension<c.headDim;dimension++){
   const t=valueTrace(model,dimension);assert.equal(t.n,T);
   for(let k=0;k<T;k++){
    assert.equal(t.left[k],rows[token.position].layers[layer].weights[head][k]??0);
    assert.equal(t.right[k],rows[k].layers[layer].v[a.kv*c.headDim+dimension]);
    assert.equal(t.products[k],t.left[k]*t.right[k]);
    if(k>token.position){assert.ok(t.left[k]===0);assert.ok(t.products[k]===0);}
   }
   assert.equal(Math.fround(t.result),t.actual,'complete weighted sum rounds to the exact stored runtime head output');
   checks++;exact++;maxError=Math.max(maxError,Math.abs(t.difference));
   if(layer===0&&head===0&&token===lesson.tokens[0]&&dimension===0)example={layer,query:token.position,token:token.label,queryHead:head,kvHead:a.kv,dimension,positions:T,effectivePositions:token.position+1,completeSum:t.result,runtimeOutput:t.actual,difference:t.difference,firstFive:Array.from({length:5},(_,d)=>a.H.get(token.position,d))};
   if(dimension===0||dimension===c.headDim-1){
    const html=valueDiagram(model,token.position,dimension),detail=valueCalculation(model,token.position,dimension);
    assert.equal((html.match(/data-role="H"/g)||[]).length,5);assert.equal((html.match(/data-value-row="/g)||[]).length,T);
    for(const [,raw,role,k,d] of html.matchAll(/data-raw-value="([^"]+)" data-role="([^"]+)" data-position="(\d+)" data-dim="(\d+)"/g)){
     const expected=role==='A'?t.left[+k]:role==='V'?a.V.get(+k,+d):role==='Contribution'?t.products[+k]:a.H.get(+k,+d);
     assert.ok(+raw===expected);
    }
    assert.ok(detail.includes(`data-value-sum="${t.result}"`));assert.ok(detail.includes(`data-value-output="${t.actual}"`));
   }
  }
 }
}
assert.equal(runtime.length,before.length);assert.deepEqual(rows.flatMap(r=>Array.from(r.layers[0].v)),before.v);assert.deepEqual(rows.flatMap(r=>Array.from(r.layers[0].mixed)),before.mixed);assert.deepEqual(runtime.cache[0].map(e=>Array.from(e.v)),before.cache);
assert.ok(valueFormula().includes('<mi>O</mi>')&&valueFormula().includes('<mi>V</mi>'));
const report={model:'Qwen2.5-0.5B-Instruct / shipped INT8 weights',input:QUESTION,contextLength:T,headDimension:c.headDim,queryHeads:c.heads,kvHeads:c.kvHeads,testedLayers:layers,testedHeads:heads,testedTokens:lesson.tokens.map(t=>({label:t.label,position:t.position})),dimensionsChecked:checks,exactAfterFloat32Rounding:exact,maxAbsoluteDifferenceBeforeFloat32Rounding:maxError,example,readOnly:true};
if(process.env.VALUE_VERIFY_REPORT){await mkdir(dirname(process.env.VALUE_VERIFY_REPORT),{recursive:true});await writeFile(process.env.VALUE_VERIFY_REPORT,JSON.stringify(report,null,2)+'\n');}
console.log(`PASS: ${checks} real A×V output dimensions, complete ${T}-position sums, GQA, future zero contributions, exact runtime match after Float32 rounding, five-prefix output and read-only data. Max unrounded difference: ${maxError}`);
console.log('DEFAULT',JSON.stringify(example));
