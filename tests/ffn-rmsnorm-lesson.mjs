import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {Qwen2,RMS_NORM_EPS} from '../qwen2-runtime.js';
import {Qwen2Tokenizer} from '../qwen2-tokenizer.js';
import {QUESTION,SYSTEM_PROMPT} from '../engine.js';
import {prepareQuestion} from '../lesson.js';
import {describeModel} from '../tensor-inspection.js';
import {ffnRmsRecord,renderFfnRmsNorm} from '../ffn-rmsnorm-lesson.js';
import {rmsScalePlot} from '../rmsnorm-lesson.js';
const json=async p=>JSON.parse(await readFile(p,'utf8')),manifest=await json('qwen2.5/q8-v1/weights.json'),weights={};
for(const shard of manifest.shards){const bytes=new Uint8Array(await readFile('qwen2.5/q8-v1/'+shard.file));for(const [name,{kind,shape,offset,scaleOffset}]of Object.entries(shard.tensors)){const n=shape.reduce((a,b)=>a*b,1);weights[name]=kind==='float'?new Float32Array(bytes.buffer,offset,n):{weight:new Int8Array(bytes.buffer,offset,n),scale:new Float32Array(bytes.buffer,scaleOffset,shape[0]),rows:shape[0],columns:shape[1]};}}
const model=new Qwen2(weights),tokenizer=new Qwen2Tokenizer(await json('qwen2.5/tokenizer.json')),lesson=prepareQuestion(QUESTION,tokenizer,SYSTEM_PROMPT),ids=lesson.promptIds,rows=ids.map(id=>model.forward(id)),config=describeModel(model),o={lesson,ids,rows,config,norms:model.norms,selected:0,page:1,layer:0,question:QUESTION};
const before=lesson.tokens.map(t=>rows[t.position].layers.map(r=>[r.residual.slice(),r.rms2.normalized.slice(),r.rms2.out.slice()])),gammaBefore=model.norms.blocks.map(b=>b.rms2.slice());
let checked=0,scalarChecks=0,htmlChecks=0;const examples=[];
for(let selected=0;selected<lesson.tokens.length;selected++)for(let layer=0;layer<config.layers;layer++){
 const data=ffnRmsRecord({...o,selected,layer}),t=lesson.tokens[selected],r=rows[t.position].layers[layer];
 assert.ok(data);assert.equal(data.input,r.residual);assert.equal(data.normalized,r.rms2.normalized);assert.equal(data.output,r.rms2.out);assert.equal(data.gamma,model.blocks[layer].post_attention_layernorm);assert.equal(data.gamma,weights[`model.layers.${layer}.post_attention_layernorm.weight`]);
 assert.notEqual(data.input,r.input);assert.notEqual(data.gamma,model.norms.blocks[layer].rms1);
 for(let d=0;d<config.width;d++)assert.equal(data.input[d],Math.fround(r.input[d]+r.projected[d]),'FFN input is the first residual add, not projected attention alone');
 const fullSum=r.residual.reduce((s,x)=>s+x*x,0),mean=fullSum/config.width,divisor=Math.sqrt(mean+RMS_NORM_EPS);
 assert.equal(data.sumSquares,fullSum);assert.equal(data.meanSquare,mean);assert.equal(data.divisor,divisor);assert.equal(data.epsilon,RMS_NORM_EPS);scalarChecks++;
 for(let d=0;d<config.width;d++){
  assert.equal(data.normalized[d],Math.fround(data.input[d]/divisor));
  assert.equal(data.output[d],Math.fround(data.normalized[d]*data.gamma[d]));checked++;
 }
 if(layer===0){
  assert.notEqual(mean,r.residual.slice(0,5).reduce((s,x)=>s+x*x,0)/5,'preview cannot replace full vector');
  examples.push({token:t.label,id:t.id,position:t.position,width:config.width,sumSquares:fullSum,meanSquare:mean,epsilon:RMS_NORM_EPS,divisor,runtimeRmsWithoutEpsilon:r.rms2.rms,input:Array.from(data.input.slice(0,5)),squares:Array.from(data.input.slice(0,5),x=>x*x),normalized:Array.from(data.normalized.slice(0,5)),gamma:Array.from(data.gamma.slice(0,5)),output:Array.from(data.output.slice(0,5))});
 }
 if([0,config.layers-1].includes(layer))for(const page of [1,2,3])for(const dimension of [0,4,config.width-1]){
  const html=renderFfnRmsNorm({...o,selected,layer,page,dimension});assert.ok(!/NaN|undefined/.test(html));assert.ok(html.includes('data-norm-source="ffn"'));if(page===1){const path=html.slice(html.indexOf('<div class="fr-path"'),html.indexOf('<p class="fr-reason"'));const order=['Attention 输出 A','残差相加 X + A = H₁','FFN RMSNorm（本页）','H₂ → SwiGLU FFN','H₁ + F = H₃'].map(s=>path.indexOf(s));assert.ok(order.every((p,i)=>p>=0&&(!i||p>order[i-1])),'visual path preserves both residual connections');}
  assert.equal((html.match(/data-rms-role="input"/g)||[]).length,5);
  if(page===3){assert.equal((html.match(/data-rms-role="output"/g)||[]).length,5);assert.equal((html.match(/data-rms-role="gamma"/g)||[]).length,5);}
  for(const [,v,role,d]of html.matchAll(/data-rms-value="([^"]+)" data-rms-role="([^"]+)"(?: data-rms-dim="(\d+)")?/g)){
   const actual={input:data.input[d],square:data.input[d]*data.input[d],normalized:data.normalized[d],gamma:data.gamma[d],output:data.output[d],meanSquare:mean,divisor,epsilon:RMS_NORM_EPS,plusEpsilon:mean+RMS_NORM_EPS,selectedInput:data.input[d],selectedSquare:data.input[d]*data.input[d],selectedNormalized:data.normalized[d],selectedGamma:data.gamma[d],selectedOutput:data.output[d]}[role];
   assert.equal(+v,actual,`${role} d${d}`);htmlChecks++;
  }
 }
}
const d0=ffnRmsRecord(o),plot=rmsScalePlot(d0.input),limit=Math.max(...Array.from(d0.input.slice(0,16),Math.abs),1e-8)*1.2;
for(const [,i,v]of plot.matchAll(/data-rms-dimension="(\d+)" data-rms-bar-value="([^"]+)"/g)){
 assert.equal(+v,d0.input[+i]);const h=Math.abs(+v)*(56/limit),y=+v>=0?79-h:79;assert.ok(plot.includes(`x="${52+(+i)*29}" y="${y}"`));
}
for(let i=0;i<lesson.tokens.length;i++)for(let l=0;l<config.layers;l++){const r=rows[lesson.tokens[i].position].layers[l];assert.deepEqual([r.residual,r.rms2.normalized,r.rms2.out],before[i][l]);assert.deepEqual(model.norms.blocks[l].rms2,gammaBefore[l]);}
// Independently verify that the final RMSNorm output feeds both actual FFN projections.
let ffnProjectionChecks=0;
for(const t of lesson.tokens)for(const layer of [0,config.layers-1])for(const branch of ['gate','up'])for(const component of [0,17,config.intermediate-1]){
 const r=rows[t.position].layers[layer],w=model.blocks[layer][branch+'_proj'][0];let sum=0;for(let i=0;i<config.width;i++)sum+=r.rms2.out[i]*w.weight[component*config.width+i];const expected=Math.fround(sum*w.scale[component]);assert.equal(r[branch][component],expected);ffnProjectionChecks++;
}
assert.equal(model.length,ids.length);assert.equal(ffnRmsRecord({...o,norms:null}),null);
const report={model:'Qwen2.5-0.5B-Instruct / shipped INT8 parameters',input:QUESTION,contextTokens:ids.length,bodyTokens:lesson.tokens.length,hiddenDimension:config.width,layers:config.layers,epsilon:RMS_NORM_EPS,fullVectorChecks:scalarChecks,ffnProjectionChecks,normalizedComponents:checked,outputComponents:checked,htmlValueChecks:htmlChecks,rounding:'Float32 after division, then Float32 after multiplication by learned gamma',source:'layers[layer].residual = Float32(input + projected) / rms2.normalized / rms2.out / post_attention_layernorm.weight',readOnly:true,examples};
if(process.env.FFN_RMS_REPORT){await mkdir('docs/ffn-rmsnorm',{recursive:true});await writeFile(process.env.FFN_RMS_REPORT,JSON.stringify(report,null,2)+'\n');}
console.log(`PASS: FFN residual provenance, ${scalarChecks} full ${config.width}-dimension RMS checks, epsilon ${RMS_NORM_EPS}, ${checked} exact Float32 normalized + ${checked} output components, real gamma weights, ${htmlChecks} source-linked values, true SVG bars, no input/parameter/cache mutation.`);
