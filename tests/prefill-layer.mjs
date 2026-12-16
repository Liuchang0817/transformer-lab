import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {Qwen2} from '../qwen2-runtime.js';
import {Qwen2Tokenizer} from '../qwen2-tokenizer.js';
import {QUESTION,SYSTEM_PROMPT} from '../engine.js';
import {prepareQuestion} from '../lesson.js';
import {describeModel} from '../tensor-inspection.js';
import {prefillAttentionRecord} from '../prefill-attention.js';
import {getPrefillLayerContext,getTransformerLayerContext,renderPrefillLayer} from '../prefill-layer.js';
const json=async p=>JSON.parse(await readFile(p,'utf8')),manifest=await json('qwen2.5/q8-v1/weights.json'),weights={};
for(const shard of manifest.shards){const bytes=new Uint8Array(await readFile('qwen2.5/q8-v1/'+shard.file));for(const [name,{kind,shape,offset,scaleOffset}]of Object.entries(shard.tensors)){const n=shape.reduce((a,b)=>a*b,1);weights[name]=kind==='float'?new Float32Array(bytes.buffer,offset,n):{weight:new Int8Array(bytes.buffer,offset,n),scale:new Float32Array(bytes.buffer,scaleOffset,shape[0]),rows:shape[0],columns:shape[1]};}}
const tokenizer=new Qwen2Tokenizer(await json('qwen2.5/tokenizer.json')),lesson=prepareQuestion(QUESTION,tokenizer,SYSTEM_PROMPT),model=new Qwen2(weights),config=describeModel(model),rows=lesson.promptIds.map(id=>model.forward(id));
const record={id:1,ids:[...lesson.promptIds],rows:rows.slice(),logits:model.logits(rows.at(-1)),cache:{...model.cacheSummary(),phase:'Prefill',processed:rows.length,previousLength:0}};

const hash=()=>{const h=createHash('sha256');for(const row of record.rows)for(const l of row.layers)for(const v of [l.input,l.rms1.out,l.qRaw,l.kRaw,l.q,l.k,l.v,l.mixed,l.projected,l.residual,l.rms2.out,l.gate,l.up,l.activated,l.compressed,l.output,...l.weights])h.update(new Uint8Array(v.buffer,v.byteOffset,v.byteLength));return h.digest('hex');};
const before=hash(),cases=[],links=[],samples=[];let scalarChecks=0;
for(let layerIndex=0;layerIndex<config.layers;layerIndex++)for(const position of [0,...lesson.tokens.map(t=>t.position),record.ids.length-1]){
 const o={record,config,norms:model.norms,position,layerIndex,tokenById:id=>tokenizer.labels[id]},c=getPrefillLayerContext(o),r=record.rows[position].layers[layerIndex];assert.ok(c);
 assert.equal(c.input,r.input);assert.equal(c.rms.output,r.rms1.out);assert.equal(c.rms.gamma,model.norms.blocks[layerIndex].rms1);assert.equal(c.ffnRms.input,r.residual);assert.equal(c.ffnRms.gamma,model.norms.blocks[layerIndex].rms2);assert.equal(c.swiglu.x,c.ffnRms.output);assert.equal(c.output,r.output);
 for(let d=0;d<config.width;d++){
  assert.equal(r.residual[d],Math.fround(r.input[d]+r.projected[d]));assert.equal(r.output[d],Math.fround(r.residual[d]+r.compressed[d]));assert.equal(c.rms.output[d],Math.fround(c.rms.normalized[d]*c.rms.gamma[d]));assert.equal(c.ffnRms.output[d],Math.fround(c.ffnRms.normalized[d]*c.ffnRms.gamma[d]));scalarChecks+=4;
 }
 for(const norm of [c.rms,c.ffnRms]){assert.equal(norm.divisor,Math.sqrt(norm.input.reduce((s,v)=>s+v*v,0)/norm.width+manifest.rmsNormEps));}
 if(layerIndex<config.layers-1){assert.equal(c.nextInput,c.output);links.push({position,from:layerIndex,to:layerIndex+1,exact:true});}
 for(const head of [0,7,config.heads-1]){const a=prefillAttentionRecord({record,config,view:{row:position,layer:layerIndex,head,dim:config.headDim-1}});assert.equal(a.input,r.rms1.out);assert.equal(a.trace.actual,r.mixed[head*config.headDim+config.headDim-1]);assert.equal(Math.fround(a.trace.result),a.trace.actual);}
 const html=renderPrefillLayer({...o,view:{row:position,layer:layerIndex,head:7}});assert.equal((html.match(/data-pf-layer="/g)||[]).length,config.layers+(layerIndex>0?1:0)+(layerIndex<config.layers-1?1:0));
 const expected={input:r.input,output:r.output,gamma1:c.rms.gamma,rms1Out:r.rms1.out,projected:r.projected,residual:r.residual,gamma2:c.ffnRms.gamma,rms2Out:r.rms2.out,gate:r.gate,up:r.up,activated:r.activated,compressed:r.compressed};
 for(const [,v,role,d]of html.matchAll(/data-pl-value="([^"]+)" data-pl-role="([^"]+)" data-pl-dim="(\d+)"/g)){const x=expected[role]?.[+d]??({rmsDivisor:c.rms.divisor,epsilon:manifest.rmsNormEps,ffnDivisor:c.ffnRms.divisor,weight:r.weights[7][position]})[role];assert.equal(+v,x===0?0:x,role);scalarChecks++;}
 cases.push({layerIndex,position});if([0,1,11,23].includes(layerIndex)&&position===lesson.tokens[0].position)samples.push({layerIndex,position,input:Array.from(r.input.slice(0,5)),rms1Gamma:Array.from(c.rms.gamma.slice(0,5)),rms1:Array.from(r.rms1.out.slice(0,5)),projected:Array.from(r.projected.slice(0,5)),residual:Array.from(r.residual.slice(0,5)),rms2Gamma:Array.from(c.ffnRms.gamma.slice(0,5)),rms2:Array.from(r.rms2.out.slice(0,5)),gate:Array.from(r.gate.slice(0,5)),up:Array.from(r.up.slice(0,5)),activated:Array.from(r.activated.slice(0,5)),down:Array.from(r.compressed.slice(0,5)),output:Array.from(r.output.slice(0,5))});
}
for(const layerIndex of [-1,config.layers,1.5])assert.equal(getPrefillLayerContext({record,config,norms:model.norms,position:0,layerIndex}),null);
assert.equal(hash(),before);assert.notDeepEqual(samples[0].input,samples.at(-1).input);
const nextId=tokenizer.encode('我')[0],decoded=model.forward(nextId),decodeRecord={id:2,ids:[...record.ids,nextId],rows:[...record.rows,decoded],cache:{...model.cacheSummary(),phase:'Decode'}};
for(const layerIndex of [0,11,23]){const c=getTransformerLayerContext({record:decodeRecord,position:record.ids.length,layerIndex,config,norms:model.norms,tokenById:id=>tokenizer.labels[id]});assert.equal(c.phase,'Decode');assert.equal(c.input,decoded.layers[layerIndex].input);assert.equal(c.output,decoded.layers[layerIndex].output);assert.equal(getPrefillLayerContext({record:decodeRecord,position:record.ids.length,layerIndex,config,norms:model.norms}),null);}
assert.equal(hash(),before);
const protectedPaths=['qwen2-runtime.js','qwen2-worker.js','qwen2-tokenizer.js','tensor-data.js','tensor-inspection.js','rmsnorm-lesson.js','ffn-rmsnorm-lesson.js','swiglu-lesson.js','attention-lesson.js','attention-heads.js','style.css','page.html'];for(const p of protectedPaths)assert.equal((await readFile(p,'utf8')).replace(/\r\n/g,'\n'),execFileSync('git',['show','b031be9:'+p],{maxBuffer:30e6}).toString().replace(/\r\n/g,'\n'),p);
await mkdir('docs/prefill-layer',{recursive:true});await writeFile(process.env.LAYER_REPORT||'docs/prefill-layer/verification.json',JSON.stringify({config,allLayerIndices:config.layers,genericDecodeContextChecked:true,cases:cases.length,scalarChecks,links,samples,readOnlyHashBefore:before,readOnlyHashAfter:hash(),protectedPaths},null,2)+'\n');
console.log(`PASS: all ${config.layers} layers, ${cases.length} real contexts, ${scalarChecks} scalar checks, ${links.length} exact full-vector layer links; independent parameters, real AV, both residuals; engine and existing lessons unchanged.`);
