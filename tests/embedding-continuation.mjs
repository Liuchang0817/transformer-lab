import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {Qwen2,ROPE_THETA} from '../qwen2-runtime.js';
import {Qwen2Tokenizer} from '../qwen2-tokenizer.js';
import {QUESTION,SYSTEM_PROMPT} from '../engine.js';
import {prepareQuestion} from '../lesson.js';
import {describeModel} from '../tensor-inspection.js';
import {inputMatrixRecord,ropePairRecord,rotationPlot,renderEmbeddingContinuation} from '../embedding-continuation.js';
const json=async p=>JSON.parse(await readFile(p,'utf8')),manifest=await json('qwen2.5/q8-v1/weights.json'),weights={};
for(const shard of manifest.shards){const bytes=new Uint8Array(await readFile('qwen2.5/q8-v1/'+shard.file));for(const [name,{kind,shape,offset,scaleOffset}]of Object.entries(shard.tensors)){const n=shape.reduce((a,b)=>a*b,1);weights[name]=kind==='float'?new Float32Array(bytes.buffer,offset,n):{weight:new Int8Array(bytes.buffer,offset,n),scale:new Float32Array(bytes.buffer,scaleOffset,shape[0]),rows:shape[0],columns:shape[1]};}}
const model=new Qwen2(weights),tokenizer=new Qwen2Tokenizer(await json('qwen2.5/tokenizer.json')),lesson=prepareQuestion(QUESTION,tokenizer,SYSTEM_PROMPT),ids=lesson.promptIds,rows=ids.map(id=>model.forward(id)),config=describeModel(model),o={lesson,ids,rows,config,selected:0,page:2,layer:0,head:0,pair:0,question:QUESTION},matrix=inputMatrixRecord(o),before=lesson.tokens.map(t=>rows[t.position].layers.map(r=>[r.qRaw.slice(),r.q.slice(),r.kRaw.slice(),r.k.slice(),r.v.slice()]));
assert.deepEqual(matrix.shape,[ids.length,model.embedding.columns]);let components=0,rotationComponents=0,maxRelativeNormError=0,example;
for(let p=0;p<ids.length;p++)for(let d=0;d<config.width;d++){assert.equal(matrix.vectors[p][d],Math.fround(model.embedding.weight[ids[p]*config.width+d]*model.embedding.scale[ids[p]]));components++;}
for(let selected=0;selected<lesson.tokens.length;selected++)for(const layer of [0,config.layers-1])for(let head=0;head<config.heads;head++)for(let pair=0;pair<config.headDim/2;pair++){
 const t=lesson.tokens[selected],table=model.rope[t.position],cos=table.cos[pair],sin=table.sin[pair],angle=(Math.atan2(sin,cos)+2*Math.PI)%(2*Math.PI),rope={position:t.position,pair,cos,sin,angle},data=ropePairRecord({...o,selected,layer,head,pair,rope});
 assert.ok(data);assert.deepEqual(data.dims,[pair,pair+config.headDim/2]);assert.equal(data.kv,Math.floor(head/(config.heads/config.kvHeads)));assert.equal(data.thetaBase,ROPE_THETA);assert.equal(cos,Math.fround(Math.cos(data.angle)));assert.equal(sin,Math.fround(Math.sin(data.angle)));
 for(const [raw,out]of [[data.q0,data.q],[data.k0,data.k]]){
  assert.equal(out[0],Math.fround(raw[0]*cos-raw[1]*sin));assert.equal(out[1],Math.fround(raw[0]*sin+raw[1]*cos));rotationComponents+=2;
  const norm=Math.hypot(...raw),error=Math.abs(norm-Math.hypot(...out))/Math.max(1,norm);maxRelativeNormError=Math.max(error,maxRelativeNormError);assert.ok(error<2e-7);
 }
 if(selected===0&&layer===0&&head===0&&pair===0){example={position:t.position,pair,dims:data.dims,queryHead:head,kvHead:data.kv,omega:data.omega,angle:data.angle,wrapped:angle,cos,sin,qBefore:data.q0,qAfter:data.q,kBefore:data.k0,kAfter:data.k};
  for(const active of ['Q','K']){const svg=rotationPlot(data,active);assert.equal((svg.match(/data-rotation-vector=/g)||[]).length,2);for(const [,key,x,y,s]of svg.matchAll(/data-rotation-vector="([^"]+)" data-vector-x="([^"]+)" data-vector-y="([^"]+)" data-plot-scale="([^"]+)"/g)){assert.deepEqual([+x,+y],data[key]);assert.ok(svg.includes(`x2="${160+(+x)*(+s)}" y2="${112-(+y)*(+s)}"`));}}

 }
}
for(const page of [2,3,4]){const t=lesson.tokens[0],table=model.rope[t.position],rope={position:t.position,pair:0,cos:table.cos[0],sin:table.sin[0],angle:(Math.atan2(table.sin[0],table.cos[0])+2*Math.PI)%(2*Math.PI)},html=renderEmbeddingContinuation({...o,page,rope});assert.ok(!/NaN|undefined/.test(html));if(page===2){assert.ok(html.includes(`data-input-shape="${ids.length},${config.width}"`));for(const [,value,p,d]of html.matchAll(/data-matrix-value="([^"]+)" data-position="(\d+)" data-dim="(\d+)"/g))assert.equal(+value,rows[+p].token[+d]);}if(page===3){assert.ok(html.includes('V 内容表示')&&html.includes('不进行 RoPE 旋转'));assert.ok(!html.includes('PositionEmbedding'));}}
for(let i=0;i<lesson.tokens.length;i++)for(let l=0;l<config.layers;l++){const r=rows[lesson.tokens[i].position].layers[l];assert.deepEqual([r.qRaw,r.q,r.kRaw,r.k,r.v],before[i][l]);}
assert.equal(model.length,ids.length);assert.equal(ropePairRecord({...o,rope:null}),null);
const report={model:'Qwen2.5-0.5B-Instruct / shipped INT8 parameters',input:QUESTION,bodyTokens:lesson.tokens.length,inputShape:matrix.shape,fullEmbeddingComponents:components,queryHeads:config.heads,kvHeads:config.kvHeads,headDimension:config.headDim,ropeTheta:ROPE_THETA,pairing:'j and j + headDimension/2 (split halves)',testedLayers:[0,config.layers-1],rotationComponents,maxRelativeNormError,example,readOnly:true};
if(process.env.EMBEDDING_CONTINUATION_REPORT){await mkdir('docs/embedding-continuation',{recursive:true});await writeFile(process.env.EMBEDDING_CONTINUATION_REPORT,JSON.stringify(report,null,2)+'\n');}
console.log(`PASS: full X ${matrix.shape} (${components} actual embedding components), ${rotationComponents} exact Float32 Q/K rotation components, every head/pair at two layers and four positions, GQA, theta ${ROPE_THETA}, split-half pairing, true SVG coordinates, no tensor/cache mutation.`);
