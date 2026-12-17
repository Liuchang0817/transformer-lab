import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {Qwen2} from '../qwen2-runtime.js';
import {Qwen2Tokenizer} from '../qwen2-tokenizer.js';
import {QUESTION,SYSTEM_PROMPT} from '../engine.js';
import {prepareQuestion} from '../lesson.js';
import {describeModel} from '../tensor-inspection.js';
import {prefillAttentionRecord,renderPrefillAttention,prefillContextMarkup} from '../prefill-attention.js';
const json=async p=>JSON.parse(await readFile(p,'utf8')),manifest=await json('qwen2.5/q8-v1/weights.json'),weights={};
for(const shard of manifest.shards){const bytes=new Uint8Array(await readFile('qwen2.5/q8-v1/'+shard.file));for(const [name,{kind,shape,offset,scaleOffset}]of Object.entries(shard.tensors)){const n=shape.reduce((a,b)=>a*b,1);weights[name]=kind==='float'?new Float32Array(bytes.buffer,offset,n):{weight:new Int8Array(bytes.buffer,offset,n),scale:new Float32Array(bytes.buffer,scaleOffset,shape[0]),rows:shape[0],columns:shape[1]};}}
const tokenizer=new Qwen2Tokenizer(await json('qwen2.5/tokenizer.json')),lesson=prepareQuestion(QUESTION,tokenizer,SYSTEM_PROMPT),model=new Qwen2(weights),config=describeModel(model),rows=lesson.promptIds.map(id=>model.forward(id));
const record={id:1,ids:[...lesson.promptIds],rows:rows.slice(),logits:model.logits(rows.at(-1)),cache:{...model.cacheSummary(),phase:'Prefill',processed:rows.length,previousLength:0}};
const fingerprint=()=>{const h=createHash('sha256');for(const row of record.rows){const l=row.layers[0];for(const a of [l.input,l.rms1.out,l.q,l.k,l.v,l.mixed,l.projected,l.residual,...l.weights])h.update(new Uint8Array(a.buffer,a.byteOffset,a.byteLength));}return h.digest('hex');};
const before=fingerprint(),positions=[0,...lesson.tokens.map(t=>t.position),record.ids.length-1];let cases=0,values=0,terms=0;
for(const row of positions)for(let head=0;head<config.heads;head++)for(const dim of [0,5,config.headDim-1]){
 const o={record,config,view:{row,head,dim},question:QUESTION,lesson,tokenById:id=>tokenizer.labels[id]},m=prefillAttentionRecord(o),html=renderPrefillAttention(o),kv=Math.floor(head/(config.heads/config.kvHeads));
 assert.equal(m.T,record.ids.length);assert.equal(m.input,rows[row].layers[0].rms1.out);assert.equal(m.a.kv,kv);assert.equal(m.trace.n,record.ids.length);
 for(let k=0;k<m.T;k++){assert.equal(m.trace.left[k],rows[row].layers[0].weights[head][k]??0);assert.equal(m.trace.right[k],rows[k].layers[0].v[kv*config.headDim+dim]);assert.equal(m.trace.products[k],m.trace.left[k]*m.trace.right[k]);if(k>row)assert.equal(m.trace.left[k],0);terms++;}
 assert.equal(Math.fround(m.trace.result),m.output[dim]);assert.ok(Math.abs(Array.from(m.weights).reduce((s,v)=>s+v,0)-1)<1e-6);
 for(const match of html.matchAll(/data-pf-value="([^"]+)" data-pf-role="([^"]+)" data-pf-position="(\d+)" data-pf-dim="(\d+)"/g)){
  const [,value,role,p,d]=match,j=+p,f=+d,l=rows[row].layers[0];let expected;
  if(role==='Input')expected=l.rms1.out[f];else if(['Output','SelectedOutput','RuntimeSum'].includes(role))expected=l.mixed[head*config.headDim+f];else if(['Weight','FactorA'].includes(role))expected=l.weights[head][j]??0;else if(['Value','FactorV'].includes(role))expected=rows[j].layers[0].v[kv*config.headDim+f];else if(['Product','SelectedProduct'].includes(role))expected=m.trace.products[j];else expected=m.trace.result;
  assert.equal(+value,expected===0?0:expected,role);values++;
 }
 assert.equal((html.match(/data-pf-key="/g)||[]).length,m.T+1+new Set([m.k,m.q,0,Math.min(m.T-1,m.q+1)]).size);
 const header=prefillContextMarkup(o);assert.ok(header.includes('输入记录 #1'));assert.ok(!header.includes('NaN'));cases++;
}
assert.equal(fingerprint(),before);const appended=model.forward(tokenizer.encode('我')[0]);rows.push(appended);assert.equal(record.rows.length,record.ids.length);assert.equal(prefillAttentionRecord({record,config,view:{row:0,head:0}}).T,lesson.promptIds.length);assert.equal(fingerprint(),before);
assert.equal(prefillAttentionRecord({record:{...record,cache:{...record.cache,phase:'Decode'}},config,view:{row:0,head:0}}),null);
const allowed=new Set(['embedding-intro.js','embedding-continuation.js','stage-navigation.js','app.js','attention-lesson.js','attention-guided.js','matrix-view.js','attention-value.js','attention-softmax.js','attention-heads.js']),paths=execFileSync('git',['ls-tree','-r','--name-only','748ac18']).toString().trim().split('\n').filter(p=>(p.endsWith('.js')&&!allowed.has(p))||['style.css','page.html','qwen2.5/tokenizer.json'].includes(p));
for(const p of paths)assert.equal((await readFile(p,'utf8')).replace(/\r\n/g,'\n'),execFileSync('git',['show','748ac18:'+p],{maxBuffer:30e6}).toString().replace(/\r\n/g,'\n'),p+' unchanged');
const sample=prefillAttentionRecord({record,config,view:{row:lesson.tokens[0].position,head:0,dim:0}});
const example={position:sample.q,tokenId:record.ids[sample.q],queryHead:sample.h,kvHead:sample.a.kv,dimension:sample.d,inputPrefix:Array.from(sample.input.slice(0,5)),outputPrefix:Array.from(sample.output.slice(0,5)),storedWeightLength:sample.weights.length,displayWeightLength:sample.T,selectedKey:sample.k,selectedWeight:sample.weights[sample.k],selectedValue:sample.a.V.get(sample.k,sample.d),product:sample.trace.products[sample.k],readOnlyFullSum:sample.trace.result,runtimeOutput:sample.trace.actual};
const report={recordId:record.id,input:QUESTION,promptTokens:record.ids.length,body:lesson.tokens,config,example,cases,sourceValues:values,fullAvTerms:terms,allOutputsMatchFloat32Runtime:true,prefixUnaffectedByAppend:true,readOnlyHashBefore:before,readOnlyHashAfter:fingerprint(),protectedSources:paths.length,protectedPaths:paths};
if(process.env.PREFILL_REPORT){await mkdir('docs/prefill-attention',{recursive:true});await writeFile(process.env.PREFILL_REPORT,JSON.stringify(report,null,2)+'\n');}
console.log(`PASS: ${cases} real Token/Head/dimension cases, ${values} displayed sources, ${terms} complete AV terms; exact runtime outputs; same Prefill after append; ${paths.length} other sources unchanged.`);
