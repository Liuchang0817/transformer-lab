// Verify page 6 against shipped model parameters and recorded forward activations.
import assert from 'node:assert/strict';
import {readFile,mkdir,writeFile} from 'node:fs/promises';
import {dirname} from 'node:path';
import {Qwen2} from '../qwen2-runtime.js';
import {Qwen2Tokenizer} from '../qwen2-tokenizer.js';
import {prepareQuestion} from '../lesson.js';
import {QUESTION,SYSTEM_PROMPT} from '../engine.js';
import {describeModel} from '../tensor-inspection.js';
import {headsRecord,headsDiagram,headsFormula} from '../attention-heads.js';

const json=async p=>JSON.parse(await readFile(new URL('../'+p,import.meta.url),'utf8'));
const manifest=await json('qwen2.5/q8-v1/weights.json'),weights={};
for(const shard of manifest.shards){
 const bytes=new Uint8Array(await readFile(new URL('../qwen2.5/q8-v1/'+shard.file,import.meta.url)));
 for(const [name,{kind,shape,offset,scaleOffset}] of Object.entries(shard.tensors)){
  const size=shape.reduce((a,b)=>a*b,1);
  weights[name]=kind==='float'?new Float32Array(bytes.buffer,offset,size):{weight:new Int8Array(bytes.buffer,offset,size),scale:new Float32Array(bytes.buffer,scaleOffset,shape[0]),rows:shape[0],columns:shape[1]};
 }
}
const tokenizer=new Qwen2Tokenizer(await json('qwen2.5/tokenizer.json')),lesson=prepareQuestion(QUESTION,tokenizer,SYSTEM_PROMPT),runtime=new Qwen2(weights),rows=lesson.promptIds.map(id=>runtime.forward(id)),c=describeModel(runtime),T=rows.length;
const layers=[0,c.layers-1],before={length:runtime.length,weights:layers.map(l=>runtime.blocks[l].o_proj[0].weight.slice()),records:layers.map(l=>lesson.tokens.map(t=>{const r=rows[t.position].layers[l];return [r.input.slice(),r.mixed.slice(),r.projected.slice(),r.residual.slice()];}))};
let headComponents=0,concatComponents=0,projectionComponents=0,residualComponents=0,projectionExactFloat32=0,maxProjectionError=0,maxResidualError=0,example;
for(const layer of layers)for(const token of lesson.tokens){
 const q=token.position,record=rows[q].layers[layer],model={record,c,head:0,query:q,lesson},data=headsRecord(model),[matrix,bias]=runtime.blocks[layer].o_proj;
 assert.ok(data);assert.equal(data.concatWidth,c.heads*c.headDim);assert.equal(data.inWidth,matrix.columns);assert.equal(data.outWidth,matrix.rows);
 assert.strictEqual(data.input,layer===0?rows[q].token:rows[q].layers[layer-1].output,'residual uses the Attention input before normalization');
 for(let h=0;h<c.heads;h++)for(let d=0;d<c.headDim;d++){
  let sum=0;const kv=Math.floor(h/(c.heads/c.kvHeads));
  for(let k=0;k<T;k++)sum+=(record.weights[h][k]??0)*rows[k].layers[layer].v[kv*c.headDim+d];
  assert.equal(data.outputs[h][d],Math.fround(sum));assert.equal(data.concat[h*c.headDim+d],data.outputs[h][d]);headComponents++;concatComponents++;
 }
 for(let d=0;d<matrix.rows;d++){
  let projected=0;for(let k=0;k<matrix.columns;k++)projected+=data.concat[k]*(matrix.weight[d*matrix.columns+k]*matrix.scale[d]);
  projected+=bias?.[d]??0;
  const error=Math.abs(projected-data.projected[d]);maxProjectionError=Math.max(maxProjectionError,error);assert.ok(error<=2e-6*Math.max(1,Math.abs(data.projected[d])));
  if(Math.fround(projected)===data.projected[d])projectionExactFloat32++;
  const residual=Math.fround(data.input[d]+data.projected[d]);assert.equal(residual,data.residual[d]);maxResidualError=Math.max(maxResidualError,Math.abs(residual-data.residual[d]));projectionComponents++;residualComponents++;
 }
 for(const head of [0,c.heads/c.kvHeads,c.heads-1]){
  const html=headsDiagram({...model,head});assert.equal((html.match(/data-role="HeadOutput"/g)||[]).length,data.concatWidth);assert.equal((html.match(/data-role="Concat"/g)||[]).length,data.concatWidth);assert.equal((html.match(/aria-pressed="true"/g)||[]).length,3);
  for(const [,raw,role,h,d,feature] of html.matchAll(/data-raw-value="([^"]+)" data-role="(HeadOutput|Concat)" data-head="(\d+)" data-dim="(\d+)" data-feature="(\d+)"/g)){
   assert.equal(+feature,(+h)*c.headDim+(+d));assert.ok(+raw===data.concat[+feature]);
  }
  for(const [,raw,role,d] of html.matchAll(/data-raw-value="([^"]+)" data-role="(ResidualInput|ResidualOutput|Projected)" data-dim="(\d+)"/g))assert.ok(+raw===({ResidualInput:data.input,ResidualOutput:data.residual,Projected:data.projected}[role][+d]));
 }
 if(layer===0&&token===lesson.tokens[0])example={layer,query:q,token:token.label,concatWidth:data.concatWidth,projectionInput:data.inWidth,projectionOutput:data.outWidth,inputFirstFive:Array.from(data.input.subarray(0,5)),projectedFirstFive:Array.from(data.projected.subarray(0,5)),outputFirstFive:Array.from(data.residual.subarray(0,5)),residualDimensionZero:{input:data.input[0],projected:data.projected[0],unroundedSum:data.input[0]+data.projected[0],runtime:data.residual[0]}};
}
assert.equal(runtime.length,before.length);
for(let i=0;i<layers.length;i++){
 const layer=layers[i];assert.deepEqual(runtime.blocks[layer].o_proj[0].weight,before.weights[i]);
 for(let j=0;j<lesson.tokens.length;j++){const r=rows[lesson.tokens[j].position].layers[layer];assert.deepEqual([r.input,r.mixed,r.projected,r.residual],before.records[i][j]);}
}
assert.equal(headsRecord({c,record:{mixed:new Float32Array(c.headDim)}}),null,'partial head data never gets padded with invented outputs');assert.match(headsDiagram({c,record:null}),/不使用示例数值/);assert.ok(headsFormula().includes('Concat'));
const report={model:'Qwen2.5-0.5B-Instruct / shipped INT8 parameters',input:QUESTION,contextLength:T,queryHeads:c.heads,kvHeads:c.kvHeads,headDimension:c.headDim,hiddenDimension:c.width,concatDimension:c.heads*c.headDim,projectionStoredShape:c.tensors.o_proj,projectionLogicalShape:[c.tensors.o_proj[1],c.tensors.o_proj[0]],testedLayers:layers,testedTokens:lesson.tokens.map(t=>({label:t.label,position:t.position})),headComponentsChecked:headComponents,concatComponentsChecked:concatComponents,projectionComponentsChecked:projectionComponents,projectionExactAfterFloat32Rounding:projectionExactFloat32,maxProjectionErrorBeforeFloat32Rounding:maxProjectionError,residualComponentsChecked:residualComponents,maxResidualErrorAfterFloat32Rounding:maxResidualError,example,readOnly:true};
if(process.env.HEADS_VERIFY_REPORT){await mkdir(dirname(process.env.HEADS_VERIFY_REPORT),{recursive:true});await writeFile(process.env.HEADS_VERIFY_REPORT,JSON.stringify(report,null,2)+'\n');}
console.log(`PASS: ${headComponents} true Query-head components and concat indices; ${projectionComponents} independent real-weight projection checks; ${residualComponents} exact Float32 residual additions; correct pre-normalization input; read-only records/parameters.`);
console.log('RESULT',JSON.stringify(report));
