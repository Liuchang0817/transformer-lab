import assert from 'node:assert/strict';
import {readFile,mkdir,writeFile} from 'node:fs/promises';
import {Qwen2} from '../qwen2-runtime.js';
import {Qwen2Tokenizer} from '../qwen2-tokenizer.js';
import {QUESTION,SYSTEM_PROMPT} from '../engine.js';
import {prepareQuestion} from '../lesson.js';
import {describeModel,createTensorInspection} from '../tensor-inspection.js';
import {embeddingLookupRecord,renderEmbeddingIntro,embeddingPage} from '../embedding-intro.js';
const json=async p=>JSON.parse(await readFile(p,'utf8'));
const manifest=await json('qwen2.5/q8-v1/weights.json'),weights={};
for(const shard of manifest.shards){const bytes=new Uint8Array(await readFile('qwen2.5/q8-v1/'+shard.file));for(const [name,{kind,shape,offset,scaleOffset}]of Object.entries(shard.tensors)){const size=shape.reduce((a,b)=>a*b,1);weights[name]=kind==='float'?new Float32Array(bytes.buffer,offset,size):{weight:new Int8Array(bytes.buffer,offset,size),scale:new Float32Array(bytes.buffer,scaleOffset,shape[0]),rows:shape[0],columns:shape[1]};}}
const runtime=new Qwen2(weights),tokenizer=new Qwen2Tokenizer(await json('qwen2.5/tokenizer.json')),lesson=prepareQuestion(QUESTION,tokenizer,SYSTEM_PROMPT),ids=lesson.promptIds,rows=ids.map(id=>runtime.forward(id)),config=describeModel(runtime),inspect=createTensorInspection(runtime),before=runtime.embedding.weight.slice(),results=[];
for(let selected=0;selected<lesson.tokens.length;selected++){
 const token=lesson.tokens[selected],options={lesson,selected,rows,config,ids,question:QUESTION},data=embeddingLookupRecord(options),slice=inspect({name:'embedding',row:token.id,col:0,rows:1,cols:5}),full=runtime.inspectEmbedding(token.id).values;
 assert.ok(data);assert.equal(ids[data.position],data.row);assert.equal(data.row,token.id);assert.equal(data.vocab,runtime.embedding.rows);assert.equal(data.width,runtime.embedding.columns);
 for(let d=0;d<config.width;d++){const expected=Math.fround(runtime.embedding.weight[token.id*config.width+d]*runtime.embedding.scale[token.id]);assert.equal(data.values[d],expected);assert.equal(full[d],expected);}
 assert.deepEqual(data.prefix,slice.values);
 const html=renderEmbeddingIntro(options),cells=[...html.matchAll(/data-embedding-value="([^"]+)" data-embedding-dim="(\d+)"/g)];assert.equal(cells.length,5);for(const [,value,dim]of cells)assert.equal(+value,full[+dim]);
 assert.ok(html.includes(`data-embedding-row="${token.id}"`));assert.ok(html.includes(`data-embedding-shape="${config.vocab},${config.width}"`));assert.ok(html.includes(`Position = ${token.position}`));assert.ok(!html.includes('RoPE')&&!html.includes('PositionEmbedding'));assert.ok(!/NaN|undefined/.test(html));
 results.push({token:token.label,id:token.id,position:token.position,lookupRow:data.row,firstFive:Array.from(data.prefix),dimension:data.width,exact:true});
}
assert.equal(runtime.length,ids.length);assert.deepEqual(runtime.embedding.weight,before);assert.equal(embeddingLookupRecord({lesson,selected:0,rows:[],config,ids}),null);assert.match(renderEmbeddingIntro({lesson,selected:0,rows:[],config,ids,question:QUESTION}),/不使用示例数值/);assert.deepEqual([0,1,2,3,4,5,6].map(embeddingPage),[1,1,1,1,2,3,4]);
const report={model:'Qwen2.5-0.5B-Instruct / shipped INT8 parameters',input:QUESTION,contextLength:ids.length,bodyTokens:lesson.tokens.length,embeddingShape:[config.vocab,config.width],tokenizerBaseVocabulary:lesson.vocabSize,tokenizerAddedTokens:lesson.addedTokens,fullComponentsVerified:lesson.tokens.length*config.width,displayedComponentsVerified:lesson.tokens.length*5,source:'Float32 recorded token embedding; independently checked against INT8 × row scale and inspectTensor embedding slice',results,readOnly:true};
if(process.env.EMBEDDING_REPORT){await mkdir('docs/embedding-intro',{recursive:true});await writeFile(process.env.EMBEDDING_REPORT,JSON.stringify(report,null,2)+'\n');}
console.log(`PASS: ${lesson.tokens.length} real Token IDs/lookup rows/positions; ${lesson.tokens.length*config.width} exact stored-weight Float32 components and ${lesson.tokens.length*5} displayed values; shape ${config.vocab}×${config.width}, full context ${ids.length}, no invented data or source mutation.`);
