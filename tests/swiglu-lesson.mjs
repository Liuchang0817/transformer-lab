import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {Qwen2} from '../qwen2-runtime.js';
import {Qwen2Tokenizer} from '../qwen2-tokenizer.js';
import {QUESTION,SYSTEM_PROMPT} from '../engine.js';
import {prepareQuestion} from '../lesson.js';
import {describeModel,createTensorInspection} from '../tensor-inspection.js';
import {RemoteMatrix} from '../matrix-view.js';
import {swigluRecord,renderSwiGLU,siluPlot,createSwiGLULesson} from '../swiglu-lesson.js';
const json=async p=>JSON.parse(await readFile(p,'utf8')),manifest=await json('qwen2.5/q8-v1/weights.json'),weights={};
for(const shard of manifest.shards){const bytes=new Uint8Array(await readFile('qwen2.5/q8-v1/'+shard.file));for(const [name,{kind,shape,offset,scaleOffset}]of Object.entries(shard.tensors)){const n=shape.reduce((a,b)=>a*b,1);weights[name]=kind==='float'?new Float32Array(bytes.buffer,offset,n):{weight:new Int8Array(bytes.buffer,offset,n),scale:new Float32Array(bytes.buffer,scaleOffset,shape[0]),rows:shape[0],columns:shape[1]};}}

const model=new Qwen2(weights),tokenizer=new Qwen2Tokenizer(await json('qwen2.5/tokenizer.json')),lesson=prepareQuestion(QUESTION,tokenizer,SYSTEM_PROMPT),ids=lesson.promptIds,rows=ids.map(id=>model.forward(id)),config=describeModel(model),inspect=createTensorInspection(model),o={lesson,ids,rows,config,selected:0,layer:0,page:1,feature:0,output:0,question:QUESTION};
const snapshot=lesson.tokens.map(t=>rows[t.position].layers.map(r=>[r.rms2.out.slice(),r.gate.slice(),r.up.slice(),r.activated.slice(),r.compressed.slice(),r.output.slice()]));
let products=0,residuals=0,projectionChecks=0,htmlChecks=0,maxProjectionDifference=0;const examples=[],projectionExamples={};
for(let selected=0;selected<lesson.tokens.length;selected++)for(let layer=0;layer<config.layers;layer++){
 const d=swigluRecord({...o,selected,layer}),r=rows[lesson.tokens[selected].position].layers[layer];assert.ok(d);assert.equal(d.x,r.rms2.out);assert.equal(d.g,r.gate);assert.equal(d.u,r.up);assert.equal(d.h,r.activated);assert.equal(d.y,r.compressed);assert.equal(d.residual,r.residual);
 for(let j=0;j<config.intermediate;j++){const a=r.gate[j]/(1+Math.exp(-r.gate[j]));assert.equal(d.a(j),a);assert.equal(d.h[j],Math.fround(a*d.u[j]));products++;}
 for(let j=0;j<config.width;j++){assert.equal(d.z[j],Math.fround(d.residual[j]+d.y[j]));residuals++;}
 for(const [name,input,actual]of [['gate_proj',d.x,d.g],['up_proj',d.x,d.u],['down_proj',d.h,d.y]]){const w=model.blocks[layer][name][0];assert.deepEqual([w.rows,w.columns],config.tensors[name]);for(const j of [0,17,w.rows-1]){let sum=0;for(let i=0;i<w.columns;i++)sum+=input[i]*w.weight[j*w.columns+i];const expected=Math.fround(sum*w.scale[j]),diff=Math.abs(expected-actual[j]);assert.ok(diff<=Math.max(1e-6,2e-7*Math.abs(expected)),`${name} layer${layer} dim${j}`);maxProjectionDifference=Math.max(maxProjectionDifference,diff);projectionChecks++;if(selected===0&&layer===0&&j===0)projectionExamples[name]={storedShape:[w.rows,w.columns],logicalTransposedShape:[w.columns,w.rows],fullInputComponents:w.columns,outputDimension:j,inputPrefix:Array.from(input.slice(0,5)),weightColumnPrefix:Array.from({length:5},(_,i)=>Math.fround(w.weight[j*w.columns+i]*w.scale[j])),localProducts:Array.from({length:5},(_,i)=>input[i]*Math.fround(w.weight[j*w.columns+i]*w.scale[j])),completeRuntimeOutput:actual[j]};}}
 if(layer===0)examples.push({token:d.token.label,id:d.token.id,position:d.token.position,input:Array.from(d.x.slice(0,5)),gate:Array.from(d.g.slice(0,8)),up:Array.from(d.u.slice(0,8)),silu:Array.from({length:8},(_,i)=>d.a(i)),product:Array.from(d.h.slice(0,8)),output:Array.from(d.y.slice(0,5)),residual:Array.from(d.residual.slice(0,5)),layerOutput:Array.from(d.z.slice(0,5))});
}
for(const layer of [0,config.layers-1]){
 const viewWeights=Object.fromEntries(['gate_proj','up_proj','down_proj'].map(name=>{const shape=config.tensors[name];return [name,new RemoteMatrix({id:name,name,tensor:name,layer,shape:[shape[1],shape[0]],storedShape:shape,transposed:true,request:async q=>inspect(q)})];}));
 for(const selected of [0,1,2,3])for(const feature of [0,config.intermediate-1])for(const output of [0,config.width-1]){
  const d=swigluRecord({...o,selected,layer});for(const [name,w]of Object.entries(viewWeights)){const j=name==='down_proj'?output:feature,start=Math.max(0,Math.min(w.shape[1]-3,j-1));await w.ensure({row:0,col:start,rows:5,cols:3});}
  for(const page of [1,2,3,4]){const html=renderSwiGLU({...o,selected,layer,feature,output,page,weights:viewWeights});assert.ok(!/NaN|undefined/.test(html));
   for(const match of html.matchAll(/data-sg-value="([^"]+)" data-sg-role="([^"]+)" data-sg-dim="(\d+)"[^>]*>/g)){
    const [,v,role,n]=match,j=+n,name=match[0].match(/data-sg-weight="([^"]+)"/)?.[1],row=+match[0].match(/data-sg-row="(\d+)"/)?.[1];
    const expected=role==='weight'?viewWeights[name].get(row,j):role==='localProduct'?d.h[j]*viewWeights.down_proj.get(j,output):role==='a'?d.a(j):role==='sigmoid'?1/(1+Math.exp(-d.g[j])):d[role][j];assert.equal(+v,expected,`${role} ${j}`);htmlChecks++;
   }
   if(page===1)for(const role of ['x','g','u','y'])assert.equal((html.match(new RegExp(`data-sg-role="${role}"`,'g'))||[]).length,5);
   if(page===2)for(const role of ['g','u'])assert.equal((html.match(new RegExp(`data-sg-role="${role}"`,'g'))||[]).length,8);
  }
 }
}
// Real inspection replies are delayed deliberately to verify stale contexts and failures.
const jobs=[];let updates=0;const controller=createSwiGLULesson({request:q=>new Promise((resolve,reject)=>jobs.push({q,resolve,reject})),onUpdate(){updates++;}}),flush=async()=>{for(let i=0;i<8;i++)await Promise.resolve();};
controller.update({...o,page:2,layer:0});assert.equal(controller.ready,false);controller.update({...o,page:2,layer:config.layers-1});
for(const job of jobs.filter(j=>j.q.layer===0))job.resolve(inspect(job.q));await flush();assert.equal(updates,0,'stale weight reply cannot repaint the current layer');assert.equal(controller.ready,false);
for(const job of jobs.filter(j=>j.q.layer===config.layers-1))job.resolve(inspect(job.q));await flush();assert.equal(updates,1);assert.equal(controller.ready,true);assert.ok(controller.render().includes(`data-sg-layer="${config.layers-1}"`));
const crossTileJobs=jobs.length;controller.update({...o,page:2,layer:config.layers-1,feature:31});assert.equal(controller.ready,false);assert.ok(!controller.render().includes('data-sg-value="NaN"'),'partial neighboring tiles show an honest loading state');for(const job of jobs.slice(crossTileJobs))job.resolve(inspect(job.q));await flush();assert.equal(controller.ready,true);
const oldJobs=jobs.length;controller.update({...o,page:4,layer:config.layers-1});for(const job of jobs.slice(oldJobs))job.reject(new Error('test weight read failure'));await flush();assert.equal(controller.ready,false);assert.ok(controller.render().includes('role="alert"'));
controller.update({...o,page:3,layer:config.layers-1});assert.equal(controller.ready,true);assert.ok(!controller.render().includes('role="alert"'));controller.dispose();
for(let t=0;t<lesson.tokens.length;t++)for(let l=0;l<config.layers;l++){const r=rows[lesson.tokens[t].position].layers[l];assert.deepEqual([r.rms2.out,r.gate,r.up,r.activated,r.compressed,r.output],snapshot[t][l]);}
assert.equal(model.length,ids.length);assert.equal(swigluRecord({...o,rows:[]}),null);
const report={model:'Qwen2.5-0.5B-Instruct / shipped INT8 weights',input:QUESTION,hiddenDimension:config.width,intermediateDimension:config.intermediate,layers:config.layers,contextTokens:ids.length,storedWeights:Object.fromEntries(['gate_proj','up_proj','down_proj'].map(name=>[name,config.tensors[name]])),projectionConvention:'row vector x times stored W transpose; no bias in gate/up/down',projectionChecks,maxProjectionDifference,exactSiluAndFloat32ProductComponents:products,exactResidualComponents:residuals,htmlSourceValueChecks:htmlChecks,readOnly:true,staleRepliesAndFailures:true,projectionExamples,examples};
if(process.env.SWIGLU_REPORT){await mkdir('docs/swiglu',{recursive:true});await writeFile(process.env.SWIGLU_REPORT,JSON.stringify(report,null,2)+'\n');}
console.log(`PASS: ${projectionChecks} full Gate/Up/Down real-weight dots, ${products} exact SiLU/Float32 products, ${residuals} correct Pre-Norm residual components, ${htmlChecks} displayed source values and true transposed weight slices; no tensor/cache mutation.`);
