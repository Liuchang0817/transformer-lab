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

import {createGenerationFlow,pendingSelection,decodeRecord,predictionRecord,sampleRecord} from '../generation-flow.js';
import {cacheRecord,renderKvLesson} from '../prefill-kv.js';
import {renderTransformerLayer} from '../prefill-layer.js';
import {generationStop} from '../autoregressive-lesson.js';
import {probabilityRecord} from '../probability-lesson.js';
import {finalLogitsRecord,verifyLmHeadBinding} from '../final-logits-lesson.js';
import {rankedFor} from '../computation-lesson.js';
import {choose,randomAt,MAX_NEW} from '../engine.js';
import {EOS,END_OF_TEXT} from '../qwen2-tokenizer.js';
const realConfig={temperature:.7,method:'top-p',k:20,p:.8,seed:42};
const s={ids:record.ids.slice(),activations:record.rows.slice(),logits:record.logits,cacheReport:record.cache,history:[],config:{...realConfig},done:false,round:0};
const hash=a=>{const h=createHash('sha256');for(const x of a)h.update(new Uint8Array(x.buffer,x.byteOffset,x.byteLength));return h.digest('hex');},prefillHash=hash(record.rows.flatMap(r=>r.layers.flatMap(l=>[l.k,l.v,l.output])));
let appendCalls=0,logitChecks=0,layerChecks=0,cacheChecks=0,renderSources=0;const events=[];
const append=async id=>{appendCalls++;const before=model.length,row=model.forward(id);return {rows:[row],logits:model.logits(row),cache:{...model.cacheSummary(),phase:'Decode',previousLength:before,processed:1}};};
const flow=createGenerationFlow({state:()=>s,append}),reference=new Qwen2(weights),referenceRows=record.ids.map(id=>reference.forward(id));let referenceLogits=reference.logits(referenceRows.at(-1));
while(!s.done){
 const index=s.history.length,input=predictionRecord(s,record,index);assert.ok(input);assert.equal(input.ids.length,s.ids.length);assert.equal(input.logits,s.logits);
 const expected=choose(rankedFor(referenceLogits,realConfig),randomAt(realConfig.seed,index)),beforeCalls=appendCalls,beforeLength=model.length,prefix=model.cache.map(l=>l.slice()),prefixHash=hash(prefix.flatMap(l=>l.flatMap(e=>[e.k,e.v]))),r=flow.select();
 assert.equal(r.chosen,expected);assert.equal(appendCalls,beforeCalls);assert.equal(model.length,beforeLength);assert.equal(flow.select(),r);assert.equal(s.history.length,index+1);assert.deepEqual(r.inputIds,input.ids);assert.equal(r.reason,generationStop(expected,index+1));
 const f=finalLogitsRecord({page:1,scope:'prediction',lesson,trackedToken:lesson.tokens[0],rows:input.rows,ids:input.ids,logits:input.logits,config,norms:model.norms,tokenLabels:tokenizer.labels});assert.equal(f.position,input.ids.length-1);assert.equal(f.input,input.rows.at(-1).layers.at(-1).output);assert.equal(f.binding.tied,true);
 const prob=probabilityRecord({page:4,ids:input.ids,logits:input.logits,round:r,roundIndex:index,tokenLabels:tokenizer.labels});assert.ok(prob);assert.equal(prob.observation.picked,r.chosen);assert.equal(prob.observation.pickedInterval.filtered,r.probability);
 if(r.reason){assert.equal(pendingSelection(s),null);await flow.decode();assert.equal(appendCalls,beforeCalls);events.push({index,id:r.chosen,stop:r.reason,append:false,length:model.length});break;}
 assert.equal(pendingSelection(s),r);const a=flow.decode(),b=flow.decode();assert.equal(a,b);await Promise.all([a,b]);await flow.decode();assert.equal(appendCalls,beforeCalls+1);assert.equal(s.ids.at(-1),r.chosen);assert.equal(model.length,beforeLength+1);assert.equal(s.cacheReport.processed,1);
 for(let l=0;l<config.layers;l++){assert.deepEqual(model.cache[l].slice(0,prefix[l].length),prefix[l]);}assert.equal(hash(prefix.flatMap(l=>l.flatMap(e=>[e.k,e.v]))),prefixHash);
 const rr=reference.forward(expected);referenceRows.push(rr);referenceLogits=reference.logits(rr);for(let j=0;j<s.logits.length;j++){assert.equal(s.logits[j],referenceLogits[j]);logitChecks++;}
 const decoded=decodeRecord(s,index);assert.ok(decoded);assert.equal(decoded.ids.length,r.length+1);assert.equal(decoded.rows.at(-1),s.activations.at(-1));assert.equal(decoded.logits,s.logits);
 for(let l=0;l<config.layers;l++){const c=getTransformerLayerContext({record:decoded,position:r.length,layerIndex:l,config,norms:model.norms,tokenById:id=>tokenizer.labels[id]});assert.equal(c.input,s.activations.at(-1).layers[l].input);assert.equal(c.rms.gamma,model.norms.blocks[l].rms1);assert.equal(c.ffnRms.input,c.residual);assert.equal(c.output,s.activations.at(-1).layers[l].output);for(let d=0;d<config.width;d++){assert.equal(c.residual[d],Math.fround(c.input[d]+c.projection[d]));assert.equal(c.output[d],Math.fround(c.residual[d]+c.swiglu.y[d]));layerChecks+=2;}}
 if(index<2)for(const l of [0,11,23])for(const h of [0,7,13]){
  const o={record:decoded,config,lesson,norms:model.norms,question:QUESTION,tokenById:id=>tokenizer.labels[id],view:{row:r.length,layer:l,head:h,kvDim:63,kvReadKey:0}};
  assert.ok(renderTransformerLayer(o).includes('本轮只计算新增'));
  for(let page=1;page<=4;page++){const html=renderKvLesson({...o,cacheAdapter:cacheRecord},page);assert.ok(!html.includes('NaN')&&!html.includes('undefined'));for(const [,n,role,p,d]of html.matchAll(/data-kv-value="([^"]+)" data-kv-role="([^"]+)" data-kv-position="(\d+)" data-kv-dim="(\d+)"/g)){const m=cacheRecord(o),stored=decoded.rows[+p].layers[l],k=+d,offset=m.kv*config.headDim,expected=({input:m.r.rms1.out[k],Q:m.r.q[h*config.headDim+k],KRaw:stored.kRaw[offset+k],K:stored.k[offset+k],V:stored.v[offset+k],Dot:m.dot,Weight:m.weight,Product:m.product,Output:m.output})[role];assert.equal(+n,expected===0?0:expected);renderSources++;}}
  for(const kv of [0,1])for(const p of [0,promptIdsLength(),r.length]){const c=model.inspectCache(l,kv,p);for(let d=0;d<config.headDim;d++){assert.equal(c.k[d],decoded.rows[p].layers[l].k[kv*config.headDim+d]);assert.equal(c.v[d],decoded.rows[p].layers[l].v[kv*config.headDim+d]);cacheChecks+=2;}}
 }
 events.push({index,id:r.chosen,position:r.length,append:true,processed:1,cacheBefore:r.cache.length,cacheAfter:s.cacheReport.length});
}
function promptIdsLength(){return record.ids.length-1;}
assert.ok(events.length>2);assert.equal(prefillHash,hash(record.rows.flatMap(r=>r.layers.flatMap(l=>[l.k,l.v,l.output]))));assert.equal(record.cache.length,record.ids.length);
for(let i=0;i<s.history.length-1;i++){const r=decodeRecord(s,i);assert.ok(r);assert.equal(r.ids.length,s.history[i].length+1);assert.equal(r.logits,s.history[i+1].logits);assert.equal(r.cache,s.history[i+1].cache);}
const fixtures=[];
for(const [id,count,reason] of [[EOS,0,'EOS'],[END_OF_TEXT,0,'END_OF_TEXT'],[tokenizer.encode('。')[0],MAX_NEW-1,'MAX_NEW'],[tokenizer.encode('。')[0],0,null]]){
 const logits=new Float32Array(record.logits.length).fill(-1000);logits[id]=0;const fake={ids:record.ids.slice(),activations:[],logits,cacheReport:record.cache,history:Array.from({length:count},()=>({chosen:0})),config:{...realConfig},done:false};let calls=0;
 const f=createGenerationFlow({state:()=>fake,append:async chosen=>{calls++;assert.equal(chosen,id);return {rows:[{}],logits,cache:{phase:'Decode',length:record.ids.length+1,previousLength:record.ids.length,processed:1}};}}),r=f.select();assert.equal(r.reason,reason);assert.equal(calls,0);await f.decode();assert.equal(calls,reason?0:1);fixtures.push({id,condition:reason??'ordinary punctuation',appendCalls:calls,testFixture:true});
}
const app=await readFile('app.js','utf8'),extract=s=>s.replace(/\r\n/g,'\n').match(/async function emitToken\(\) \{[\s\S]*?\n\}/)[0];assert.equal(extract(app),extract(execFileSync('git',['show','9fba411:app.js'],{maxBuffer:3e6}).toString()));
for(const p of ['qwen2-runtime.js','qwen2-worker.js','qwen2-tokenizer.js','engine.js','final-logits-lesson.js','probability-lesson.js','autoregressive-lesson.js','rmsnorm-lesson.js','attention-lesson.js','swiglu-lesson.js','ffn-rmsnorm-lesson.js','prefill-input.js','style.css'])assert.equal((await readFile(p,'utf8')).replace(/\r\n/g,'\n'),execFileSync('git',['show','9fba411:'+p],{maxBuffer:30e6}).toString().replace(/\r\n/g,'\n'),p);
await mkdir('docs/inference-generation',{recursive:true});await writeFile('docs/inference-generation/verification.json',JSON.stringify({config,events,answer:tokenizer.decode(s.history.map(r=>r.chosen).filter(id=>id!==EOS&&id!==END_OF_TEXT)),stopReason:s.history.at(-1).reason,appendCalls,logitChecks,layerChecks,cacheChecks,renderSources,fixtures,prefillHashBefore:prefillHash,prefillHashAfter:hash(record.rows.flatMap(r=>r.layers.flatMap(l=>[l.k,l.v,l.output]))),independentEmitTokenUnchanged:true,lmBinding:verifyLmHeadBinding()},null,2)+'\n');
console.log(`PASS: ${events.length} native sampled rounds / ${appendCalls} single-token Decode calls; ${logitChecks} exact reference logits, ${layerChecks} layer/residual values, ${cacheChecks} Cache cells, ${renderSources} KV lesson cells; immutable Prefill, four stop fixtures, unchanged original emitter.`);
