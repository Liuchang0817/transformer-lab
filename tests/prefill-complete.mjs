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

import {prefillCacheRecord,renderKvLesson} from '../prefill-kv.js';
import {prefillCompletionRecord,renderPrefillCompletion} from '../prefill-completion.js';
import {prefillEmbeddingContext,renderPrefillInput} from '../prefill-input.js';
import {prepareTokenization} from '../tokenization-lesson.js';
const data=prepareTokenization(QUESTION,lesson,tokenizer),fingerprint=()=>createHash('sha256').update(Buffer.concat(rows.flatMap(r=>r.layers.flatMap(l=>[l.k,l.v,l.output]).map(a=>Buffer.from(a.buffer,a.byteOffset,a.byteLength))))).digest('hex'),before=fingerprint();
let cacheChecks=0,sourceChecks=0,embeddingChecks=0;const cases=[];
// Prove returned records are the real runtime cache, across every layer/position/KV head.
for(let l=0;l<config.layers;l++)for(let p=0;p<record.ids.length;p++)for(let kv=0;kv<config.kvHeads;kv++){
 const cached=model.inspectCache(l,kv,p),r=rows[p].layers[l];
 for(let d=0;d<config.headDim;d++){assert.equal(cached.k[d],r.k[kv*config.headDim+d]);assert.equal(cached.v[d],r.v[kv*config.headDim+d]);cacheChecks+=2;}
}
for(const l of [0,11,23])for(const p of [0,1,lesson.tokens[0].position,record.ids.length-1])for(const h of [0,7,13])for(const dim of [0,31,63]){
 const o={record,config,lesson,question:QUESTION,tokenById:id=>tokenizer.labels[id],view:{row:p,layer:l,head:h,kvDim:dim,kvReadKey:Math.max(0,p-1)},tokenization:data},m=prefillCacheRecord(o);
 assert.equal(m.kv,Math.floor(h/(config.heads/config.kvHeads)));assert.equal(m.K.length,config.headDim);assert.equal(m.T,record.ids.length);
 for(let page=1;page<=4;page++){
  const html=renderKvLesson(o,page);assert.ok(!html.includes('NaN')&&!html.includes('undefined'));assert.ok(html.includes(`data-kv-page="${page}"`));
  if(page===3)assert.ok(html.includes(`data-kv-prefix-length="${p+1}"`));
  for(const [,n,role,j,d] of html.matchAll(/data-kv-value="([^"]+)" data-kv-role="([^"]+)" data-kv-position="(\d+)" data-kv-dim="(\d+)"/g)){
   const pos=+j,k=+d,r=rows[pos].layers[l],offset=m.kv*config.headDim;
   const expected=({input:rows[p].layers[l].rms1.out[k],Q:rows[p].layers[l].q[h*config.headDim+k],KRaw:r.kRaw[offset+k],K:r.k[offset+k],V:r.v[offset+k],Weight:m.weight,Dot:m.dot,Product:m.product,Output:m.output})[role];
   assert.equal(+n,expected===0?0:expected,`${role}/${l}/${pos}/${d}`);sourceChecks++;
  }
 }
 for(const page of [1,2]){const c=prefillCompletionRecord(o),html=renderPrefillCompletion(o,page);assert.equal(c.output,rows.at(-1).layers.at(-1).output);for(const [,n,role,d]of html.matchAll(/data-complete-value="([^"]+)" data-complete-role="([^"]+)" data-complete-dim="(\d+)"/g)){const a=role==='last'?c.output:role==='tracked'?c.selected:rows[+role.slice(9)].layers.at(-1).output;assert.equal(+n,a[+d]===0?0:a[+d]);sourceChecks++;}}
 cases.push({l,p,h,dim});
}
for(let p=0;p<record.ids.length;p++){
 const o={record,config,lesson,question:QUESTION,tokenById:id=>tokenizer.labels[id],view:{row:p,layer:0,head:0,step:'embedding'},tokenization:data},ctx=prefillEmbeddingContext(o);
 assert.equal(ctx.lesson.tokens[ctx.selected].position,p);assert.equal(ctx.lesson.tokens[ctx.selected].id,record.ids[p]);
 for(let page=1;page<=4;page++){const html=renderPrefillInput(o,{page,pair:0}, {position:p,pair:0,cos:model.rope[p].cos[0],sin:model.rope[p].sin[0],angle:Math.atan2(model.rope[p].sin[0],model.rope[p].cos[0])});assert.ok(html.includes(`data-embedding-page="${page}"`));assert.ok(!html.includes('undefined')&&!html.includes('NaN'));embeddingChecks++;}
}
for(let page=1;page<=6;page++){const html=renderPrefillInput({record,config,lesson,question:QUESTION,tokenById:id=>tokenizer.labels[id],view:{row:lesson.tokens[0].position,step:'prompt'},tokenization:data},{page,selected:0});assert.ok(html.includes(`Tokenization · ${page}/6`));assert.ok(html.includes('system')&&html.includes('assistant'));}
const payload=2*config.layers*record.ids.length*config.kvHeads*config.headDim*Float32Array.BYTES_PER_ELEMENT;assert.equal(record.cache.bytes,payload);
const oldLength=record.ids.length;model.forward(tokenizer.encode('我')[0]);assert.equal(model.cacheSummary().length,oldLength+1);assert.equal(record.cache.length,oldLength);assert.equal(prefillCompletionRecord({record,config,view:{row:0}}).last,oldLength-1);assert.equal(fingerprint(),before);
for(const f of ['qwen2-runtime.js','qwen2-worker.js','qwen2-tokenizer.js','tensor-inspection.js','tensor-data.js','tokenization-lesson.js','rmsnorm-lesson.js','attention-lesson.js','attention-heads.js','ffn-rmsnorm-lesson.js','swiglu-lesson.js','style.css','page.html'])assert.equal((await readFile(f,'utf8')).replace(/\r\n/g,'\n'),execFileSync('git',['show','b5f25ac:'+f],{maxBuffer:30e6}).toString().replace(/\r\n/g,'\n'),f);
await mkdir('docs/prefill-complete',{recursive:true});await writeFile(process.env.PREFILL_COMPLETE_REPORT||'docs/prefill-complete/verification.json',JSON.stringify({config,cacheChecks,sourceChecks,embeddingChecks,cases,tokenizationPages:6,kvPages:4,completionPages:2,payloadBytes:payload,readOnlyBefore:before,readOnlyAfter:fingerprint(),runtimeCacheExactlyMatches:true,prefillAfterExternalDecodeUnchanged:true},null,2)+'\n');
console.log(`PASS: ${cacheChecks} native cache components, ${sourceChecks} displayed sources, ${embeddingChecks} shared Embedding pages across all Prompt positions, six original Tokenization pages, GQA and exact last-position handoff; no engine changes.`);
