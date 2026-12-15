import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {Qwen2} from '../qwen2-runtime.js';
import {Qwen2Tokenizer} from '../qwen2-tokenizer.js';
import {QUESTION,SYSTEM_PROMPT,distribution,randomAt,choose,TOKEN_VOCAB} from '../engine.js';
import {prepareQuestion} from '../lesson.js';
import {probabilitySnapshot,probabilityRecord,renderProbabilityLesson,SAMPLING_METHODS} from '../probability-lesson.js';
const json=async p=>JSON.parse(await readFile(p,'utf8')),manifest=await json('qwen2.5/q8-v1/weights.json'),weights={};
for(const shard of manifest.shards){const bytes=new Uint8Array(await readFile('qwen2.5/q8-v1/'+shard.file));for(const [name,{kind,shape,offset,scaleOffset}]of Object.entries(shard.tensors)){const n=shape.reduce((a,b)=>a*b,1);weights[name]=kind==='float'?new Float32Array(bytes.buffer,offset,n):{weight:new Int8Array(bytes.buffer,offset,n),scale:new Float32Array(bytes.buffer,scaleOffset,shape[0]),rows:shape[0],columns:shape[1]};}}
const model=new Qwen2(weights),tokenizer=new Qwen2Tokenizer(await json('qwen2.5/tokenizer.json')),lesson=prepareQuestion(QUESTION,tokenizer,SYSTEM_PROMPT),ids=lesson.promptIds,rows=ids.map(id=>model.forward(id)),logits=model.logits(rows.at(-1)),config={temperature:.7,method:'top-p',k:20,p:.8,seed:42},round={length:ids.length,logits,config},o={page:1,ids,logits,round,roundIndex:0,tokenLabels:tokenizer.labels,question:QUESTION};
assert.equal(tokenizer.labels.length,TOKEN_VOCAB);assert.equal(Object.keys(tokenizer.labels).length,TOKEN_VOCAB);
const near=(a,b,t=1e-12)=>assert.ok(Math.abs(a-b)<t,`${a} != ${b}`),saved=logits.slice(),savedConfig=JSON.stringify(config),norm=rows.at(-1).final.out.slice(),length=model.length;
let fullProbabilityChecks=0,htmlChecks=0,snapshotChecks=0;const proofs=[],filterProofs=[];
for(const temperature of [.1,.7,1,1.5,2]){
 const c={...config,temperature,method:'sample'},r=distribution(logits,c),scaled=Float32Array.from(logits.subarray(0,TOKEN_VOCAB),z=>z/temperature);let m=-Infinity;for(const z of scaled)m=Math.max(m,z);
 const exps=Array.from(scaled,z=>Math.exp(z-m)),sum=exps.reduce((s,v)=>s+v,0);
 for(const row of r){assert.equal(row.prob,exps[row.id]/sum);assert.ok(row.prob>=0);assert.ok(row.id<TOKEN_VOCAB);fullProbabilityChecks++;}
 near(r.reduce((s,v)=>s+v.prob,0),1);const s=probabilitySnapshot(logits,c);assert.equal(s.denominator,sum);near(s.probabilitySum,1);near(s.filteredSum,1);proofs.push({temperature,fullSum:s.probabilitySum,denominator:sum,top1:s.top[0]});
}
for(const [method]of SAMPLING_METHODS)for(const params of [{k:1,p:.01},{k:3,p:.9},{k:20,p:.8},{k:TOKEN_VOCAB,p:1}]){
 const c={...config,...params,method},reference=distribution(logits,c),kept=reference.filter(r=>r.keep),s=probabilitySnapshot(logits,c,{random:randomAt(c.seed,2)});
 assert.equal(s.keptCount,kept.length);assert.equal(s.picked,choose(reference,s.random));near(s.mass,kept.reduce((t,r)=>t+r.prob,0));near(s.filteredSum,1);
 if(method==='top-k')assert.equal(s.keptCount,params.k);if(method==='greedy'){assert.equal(s.keptCount,1);assert.equal(s.picked,reference[0].id);}
 if(method==='top-p'&&params.p<1){assert.ok(s.previousMass<params.p);assert.ok(s.lastKept.cumulative>=params.p);}
 if(method==='top-p'&&params.p===1)assert.equal(s.keptCount,TOKEN_VOCAB);
 if(method==='top-k-p'){const mass=reference.slice(0,params.k).reduce((t,r)=>t+r.prob,0);let n=0,cum=0;for(let i=0;i<params.k;i++){if(cum<params.p*mass||i===0||params.p===1)n++;cum+=reference[i].prob;}assert.equal(s.keptCount,n);}
 let end=0;for(const segment of s.segments){assert.equal(segment.low,end);end=segment.high;}near(end,1);assert.ok(s.random>=s.pickedInterval.low&&s.random<s.pickedInterval.high);snapshotChecks++;filterProofs.push({config:c,count:s.keptCount,originalMass:s.mass,normalizedSum:s.filteredSum,firstIds:kept.slice(0,10).map(r=>r.id),lastKept:kept.at(-1).id,previousCumulative:s.previousMass,crossingCumulative:s.lastKept.cumulative});
}
const boundaryConfig={...config,method:'sample'},boundaryRows=distribution(logits,boundaryConfig);
for(const random of [0,boundaryRows[0].filtered,1-1/4294967296]){const s=probabilitySnapshot(logits,boundaryConfig,{random});assert.equal(s.picked,choose(boundaryRows,random));assert.ok(random>=s.pickedInterval.low&&random<s.pickedInterval.high);snapshotChecks++;}
const settings=[{}, {temperature:1.5,k:3,p:.9,method:'top-k-p'},{temperature:2,k:1,p:1,method:'sample'},{method:'greedy'},{p:1,method:'top-p'}];
for(const demo of settings)for(const page of [1,2,3,4]){
 const opts={...o,page,demo},d=probabilityRecord(opts),html=renderProbabilityLesson(opts),actual=distribution(logits,d.config),k=distribution(logits,{...d.config,method:'top-k'}),p=distribution(logits,{...d.config,method:'top-p'}),lookup=a=>new Map(a.map(r=>[r.id,r]));const aMap=lookup(actual),kMap=lookup(k),pMap=lookup(p);
 assert.ok(!/NaN|undefined/.test(html));assert.equal(d.last,ids.length-1);assert.equal(d.simulated,Object.keys(demo).some(k=>demo[k]!==config[k]));
 for(const m of html.matchAll(/data-ps-value="([^"]+)" data-ps-role="([^"]+)" data-ps-id="(-?\d+)"[^>]*>/g)){
  const [,v,role,n]=m,id=+n,T=+m[0].match(/data-ps-temperature="([^"]+)"/)?.[1];let expected;
  if(role==='logit')expected=logits[id];else if(role==='temperature')expected=probabilitySnapshot(logits,{...d.config,temperature:T,method:'sample'}).top.find(r=>r.id===id).prob;
  else if(role==='standard')expected=d.standard.top.find(r=>r.id===id)?.prob??d.standard.selected.prob;
  else if(role==='k-prob')expected=kMap.get(id).prob;else if(role==='p-prob')expected=pMap.get(id).prob;else if(role==='cumulative')expected=pMap.get(id).cumulative;
  else if(['filtered','low','high'].includes(role))expected=d.observation.intervalRows.find(r=>r.id===id)[role];
  else expected=({'max':d.standard.max,exp:d.standard.selectedExp,denominator:d.standard.denominator,'probability-sum':d.standard.probabilitySum,'k-count':k.filter(r=>r.keep).length,'p-count':p.filter(r=>r.keep).length,'actual-count':d.observation.keptCount,'p-before':d.topP?.previousMass,'p-crossing':d.topP?.lastKept.cumulative,mass:d.observation.mass,'k-mass':k.filter(r=>r.keep).reduce((s,r)=>s+r.prob,0),'filtered-sum':d.observation.filteredSum,random:d.random,'picked-low':d.observation.pickedInterval.low,'picked-high':d.observation.pickedInterval.high})[role];
  assert.equal(+v,expected,role);htmlChecks++;
 }
 if(page===4&&d.config.method==='greedy')assert.ok(!html.includes('data-ps-random='));
}
const baseline=probabilityRecord({...o,page:4}),recorded=probabilityRecord({...o,page:4,round:{...round,random:baseline.random,chosen:baseline.observation.picked}});assert.equal(recorded.recorded,true);assert.equal(recorded.simulated,false);assert.equal(recorded.observation.picked,baseline.observation.picked);
assert.equal(probabilityRecord({...o,page:4,round:{...round,chosen:-1}}),null,'never present an inconsistent recorded choice as real');
const sampleRows=distribution(logits,{...config,method:'sample'});let draw=0;while(choose(sampleRows,randomAt(config.seed,draw))===sampleRows[0].id&&draw<1000)draw++;assert.ok(draw<1000);const other=probabilityRecord({...o,page:4,demo:{method:'sample'},draw});assert.notEqual(other.observation.picked,sampleRows[0].id);assert.equal(other.observation.picked,choose(sampleRows,other.random));assert.ok(other.simulated);
// A second actual forward record tests last-position and saved-round isolation.
assert.deepEqual(logits,saved);assert.deepEqual(rows.at(-1).final.out,norm);assert.equal(model.length,length);assert.equal(JSON.stringify(config),savedConfig);
const next=model.forward(baseline.observation.picked),nextLogits=model.logits(next),nextRound={length:ids.length+1,logits:nextLogits,config};assert.equal(probabilityRecord({...o,page:4,ids:[...ids,baseline.observation.picked],logits:nextLogits,round:nextRound,roundIndex:1}).last,ids.length);assert.equal(probabilityRecord({...o,page:4}).observation.picked,baseline.observation.picked);
const report={model:'shipped Qwen2.5-0.5B-Instruct INT8',storedVocab:logits.length,validVocab:TOKEN_VOCAB,contextLength:ids.length,predictionPosition:ids.length-1,realConfig:config,fullProbabilityChecks,snapshotChecks,htmlSourceChecks:htmlChecks,temperatureProofs:proofs,filterProofs,defaultChoice:{random:baseline.random,id:baseline.observation.picked,token:tokenizer.labels[baseline.observation.picked],interval:[baseline.observation.pickedInterval.low,baseline.observation.pickedInterval.high],keptCount:baseline.observation.keptCount,mass:baseline.observation.mass,sum:baseline.observation.filteredSum},nonHighestTeachingSample:{draw,random:other.random,id:other.observation.picked,token:tokenizer.labels[other.observation.picked],interval:[other.observation.pickedInterval.low,other.observation.pickedInterval.high]},recordedChoiceVerified:true,simulationIsolation:true,historicalRoundVerified:true,topKTopPBoundaryVerified:true,combinedOrderVerified:true,readOnly:true};
if(process.env.PROBABILITY_REPORT){await mkdir('docs/probability',{recursive:true});await writeFile(process.env.PROBABILITY_REPORT,JSON.stringify(report,null,2)+'\n');}
console.log(`PASS: ${fullProbabilityChecks} complete-vocabulary temperature probabilities, ${snapshotChecks} true filter/normalization/interval snapshots, ${htmlChecks} HTML source values, Top-p crossing/p=1/combined order, random vs greedy, non-highest real-logit teaching sample, saved rounds and untouched inference state.`);
