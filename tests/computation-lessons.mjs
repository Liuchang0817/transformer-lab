// Offline acceptance: use the shipped Qwen weights, never substitute demo numbers.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
import * as engine from '../engine.js';
import * as lesson from '../lesson.js';
import * as computation from '../computation-lesson.js';
import * as learning from '../learning-lab.js';
import { LEARNING_CONTENT } from '../learning-content.js';
import * as tokenModule from '../qwen2-tokenizer.js';
import { Qwen2 } from '../qwen2-runtime.js';
import { attentionExperiment, ropeExperiment, dot } from '../learning-math.js';
import { attentionRow, attentionContribution, renderInferenceExplorer } from '../inference-explorer.js';
import * as workbench from '../workbench-view.js';
import * as teaching from '../teaching-animation.js';
import {createMatrixWorkbench,buildMatrixScene,MatrixMultiplication} from '../matrix-workbench.js';
import {describeModel,createTensorInspection} from '../tensor-inspection.js';
import {RemoteMatrix} from '../matrix-view.js';
import {dotTrace,attentionMatrices,gqaHead} from '../tensor-data.js';
import {lessonStep} from '../lesson-curriculum.js';
import {createLessonMotion} from '../lesson-motion.js';
import {createDOMLesson} from '../lesson-dom.js';
import {ATTENTION_COURSE,attentionPlan} from '../attention-course.js';
import {createAttentionLesson} from '../attention-lesson.js';
import * as tokenizationLesson from '../tokenization-lesson.js';
import * as navigation from '../stage-navigation.js';
import * as embeddingIntro from '../embedding-intro.js';
import * as embeddingContinuation from '../embedding-continuation.js';
import * as rmsnormLesson from '../rmsnorm-lesson.js';
import * as ffnRmsnormLesson from '../ffn-rmsnorm-lesson.js';
import * as swigluLessonModule from '../swiglu-lesson.js';
import * as finalLogitsModule from '../final-logits-lesson.js';
import * as probabilityModule from '../probability-lesson.js';
import * as autoregressiveModule from '../autoregressive-lesson.js';
import * as inferenceJourney from '../inference-journey.js';
import * as prefillLayer from '../prefill-layer.js';
import * as prefillAttention from '../prefill-attention.js';
import * as prefillFlow from '../prefill-flow.js';
import * as prefillInput from '../prefill-input.js';
import * as prefillKv from '../prefill-kv.js';
import * as generationFlow from '../generation-flow.js';
import * as generationLesson from '../generation-lesson.js';
import * as prefillCompletion from '../prefill-completion.js';

const base = new URL('../', import.meta.url);
const json = async name => JSON.parse(await readFile(new URL(name, base), 'utf8'));
const manifest = await json('qwen2.5/q8-v1/weights.json');
const weights = {};
for (const shard of manifest.shards) {
  const bytes = new Uint8Array(await readFile(new URL(`qwen2.5/q8-v1/${shard.file}`, base)));
  for (const [name, tensor] of Object.entries(shard.tensors)) {
    const { kind, shape, offset, scaleOffset } = tensor;
    const size = shape.reduce((a, b) => a * b, 1);
    weights[name] = kind === 'float' ? new Float32Array(bytes.buffer, offset, size) : {
      weight: new Int8Array(bytes.buffer, offset, size),
      scale: new Float32Array(bytes.buffer, scaleOffset, shape[0]), rows: shape[0], columns: shape[1],
    };
  }
}
const tokenizer = new tokenModule.Qwen2Tokenizer(await json('qwen2.5/tokenizer.json'));
const questionLesson = lesson.prepareQuestion(engine.QUESTION, tokenizer, engine.SYSTEM_PROMPT);
const ids = questionLesson.promptIds;
const model = new Qwen2(weights);
const rows = ids.map(id => model.forward(id));
const logits = model.logits(rows.at(-1));
const config = { temperature: .7, method: 'top-p', p: .8, k: 20, seed: 42 };
const round = { length: ids.length, logits, config };
const trace = { ids, logits, layers: Array.from({ length: 24 }, (_, layer) => ({
  k: rows.map(r => r.layers[layer].k), v: rows.map(r => r.layers[layer].v),
})) };
const near = (a, b, tolerance = 1e-5) => assert.ok(Math.abs(a - b) < tolerance, `${a} != ${b}`);
const escape = s => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
const tokenById = id => escape(tokenizer.labels[id] ?? id);
// A read-only weight inspection must match the same matrix row and leave cache intact.
const cachedLength=model.length;
for(const layer of [0,23])for(const head of [0,7,13])for(const component of [0,17,63]){
  const inspection=model.inspectProjection(layer,head,component);
  for(const [name,record] of Object.entries(inspection.projections)){
    const row=rows[questionLesson.tokens[1].position].layers[layer];
    const actual=name==='Q'?row.qRaw: name==='K'?row.kRaw:row.v;
    near(dot(Array.from(record.weights),Array.from(row.rms1.out))+record.bias,actual[record.row],1e-3);
  }
}
assert.equal(model.length,cachedLength);
assert.throws(()=>model.inspectProjection(-1,0,0));
for(const example of rows.at(-1).logitExamples){
  const inspected=model.inspectEmbedding(example.id);
  near(dot(Array.from(inspected.values),Array.from(rows.at(-1).final.out)),logits[example.id],1e-3);
}
assert.throws(()=>model.inspectEmbedding(151665));
let learningScenes=0;
const selected=questionLesson.tokens[1].position;
const options={stage:0,trace,rows,norms:model.norms,round,roundIndex:0,layerIndex:0,row:selected,head:0,lesson:questionLesson,tokenById};
let workbenchScenes=0;
for(let stage=0;stage<12;stage++)for(const depth of ['intuition','calculation','derivation']){
  const opts={...options,stage,depth,workbench:true,inspectorOpen:true,route:LEARNING_CONTENT[stage].route};
  const html=workbench.renderWorkbenchVisual(opts);
  assert.ok(html.includes(`data-visual-stage="${stage}"`));
  assert.ok(!html.includes('undefined')&&!html.includes('NaN'),`workbench ${stage}/${depth}`);
  for(const inspectorTab of ['details','math','experiment','advanced','about']){
    const view=learning.renderLearningPanel({...opts,inspectorTab});
    assert.ok(!view.panel.includes('undefined')&&!view.panel.includes('NaN'),`inspector ${stage}/${inspectorTab}`);
    assert.ok(!view.panel.includes('data-attention-cell='),'inspector never duplicates primary heatmap');
  }
  workbenchScenes++;
}
// Read-only inspection of actual FFN and cache data, including GQA boundary heads.
const cacheSummary=model.cacheSummary();
assert.equal(cacheSummary.length,ids.length);
assert.equal(cacheSummary.bytes,ids.length*24*2*2*64*4);
for(const layer of [0,23]){
  for(const name of ['gate_proj','up_proj','down_proj','o_proj'])for(const d of [0,17]){
    const inspected=model.inspectLinear(layer,name,d),a=rows[selected].layers[layer];
    const input=name==='down_proj'?a.activated:name==='o_proj'?a.mixed:a.rms2.out;
    const actual=name==='down_proj'?a.compressed:name==='o_proj'?a.projected:name==='gate_proj'?a.gate:a.up;
    near(dot(Array.from(inspected.weights),Array.from(input)),actual[d],1e-3);
  }
  for(const head of [0,6,7,13]){
    const data=attentionRow(rows,layer,selected,head,ids.length);
    assert.equal(data.kv,Math.floor(head/7));
    data.actual.forEach((x,j)=>near(x,data.reconstructed[j],1e-7));
    for(let j=selected+1;j<ids.length;j++){assert.equal(data.actual[j],0);assert.equal(data.exp[j],0);}
    for(const dim of [0,17,63]){const c=attentionContribution(rows,layer,selected,head,dim,ids.length);near(c.sum,c.actual,1e-5);}
    const cache=model.inspectCache(layer,Math.floor(head/7),selected);
    assert.deepEqual(cache.k,rows[selected].layers[layer].k.slice(Math.floor(head/7)*64,Math.floor(head/7)*64+64));
    const actualFirst=rows[selected].layers[layer].k[Math.floor(head/7)*64];cache.k[0]=999;
    assert.equal(rows[selected].layers[layer].k[Math.floor(head/7)*64],actualFirst,'cache inspection returns a copy');
  }
}
assert.equal(model.length,cacheSummary.length);
assert.throws(()=>model.inspectCache(0,2,0));assert.throws(()=>model.inspectLinear(0,'unknown',0));assert.throws(()=>model.inspectLinear(0,'down_proj',896));
const inspectStart=performance.now();let attentionMarkup;
for(let i=0;i<20;i++)attentionMarkup=renderInferenceExplorer({...options,stage:4});
const inspectionMs=performance.now()-inspectStart;
assert.ok([...attentionMarkup.matchAll(/data-attention-cell=/g)].length<=144,'attention matrix DOM is windowed');
assert.ok(inspectionMs<5000,'20 cached local inspections must finish within a coarse regression budget');
const scoreTensor=learning.tensorDefinitions({...options,stage:4}).find(t=>t.key==='s');
assert.deepEqual(scoreTensor.values,attentionRow(rows,0,selected,0,ids.length).masked,'formula inspector uses the same FP32 scores as heatmap');
const probabilityTensor=learning.tensorDefinitions({...options,stage:10}).find(t=>t.key==='p');
assert.equal(probabilityTensor.values.length,engine.TOKEN_VOCAB);
for(const candidate of computation.rankedFor(logits,config).slice(0,12))assert.equal(probabilityTensor.values[candidate.id],candidate.prob);
for(let stage=0;stage<12;stage++)for(const depth of ['intuition','calculation','derivation']){
  const view=learning.renderLearningPanel({...options,stage,depth,derivationStep:99});
  assert.ok(view.controls.includes('三种深度共享当前计算记录'));
  assert.ok(!view.panel.includes('NaN')&&!view.panel.includes('undefined'),`${stage}/${depth}: ${view.panel.match(/.{0,60}(?:NaN|undefined).{0,60}/)?.[0]}`);
  for(const tensor of learning.tensorDefinitions({...options,stage})){
    const html=learning.renderTensorInspector({...options,stage,tensorScope:'vector'},tensor.key);
    assert.ok(!html.includes('NaN')&&!html.includes('undefined'),tensor.key);
  }
  learningScenes++;
}
const changedProjection=model.inspectProjection(0,0,17);
const projectionHtml=computation.renderComputation({...options,stage:3,step:2,layer:rows[selected].layers[0],outputComponent:17,weightInspection:changedProjection,decode:(...args)=>tokenizer.decode(...args),escape,tokenName:j=>tokenById(ids[j])});
assert.ok(projectionHtml.includes('Q 头 1 的分量 17'));
const baseline=attentionExperiment(rows,0,selected,0);
for(let j=0;j<=selected;j++)near(baseline.weights[j],rows[selected].layers[0].weights[0][j]);
near(baseline.output[0],rows[selected].layers[0].mixed[0]);
const q0=rows[selected].layers[0].qRaw,q=rows[selected].layers[0].q;
for(const pair of [0,17,31]){
  const experiment=ropeExperiment([q0[pair],q0[pair+32]],[1,0],selected,0,pair);
  near(experiment.q[0],q[pair]);near(experiment.q[1],q[pair+32]);
}
for(const stage of [3,4,5,6,8,9,10]){
  const opts={...options,stage,depth:'derivation',lab:{delta:2,limit:ids.length-1,shift:100,scoreDelta:3,scale:2,alpha:0,gateDelta:2,translation:5,temperature:1.5}};
  const before=rows[selected].layers[0].q.slice(),cache=model.length,html=learning.renderLabOutput(opts);
  assert.ok(!html.includes('NaN')&&!html.includes('undefined'));
  assert.deepEqual(rows[selected].layers[0].q,before);assert.equal(model.length,cache);
}
let scenes = 0;
for (const row of [questionLesson.tokens[1].position, ids.length - 1]) {
  for (const layerIndex of [0, 23]) for (const head of [0, 6, 7, 13]) {
    const a = rows[row].layers[layerIndex], offset = Math.floor(head / 7) * 64;
    // Projection examples must come from the same real matrix row as the selected head.
    for (const [name, headIndex] of [['Q', head], ['K', Math.floor(head / 7)], ['V', Math.floor(head / 7)]]) {
      const matrix = model.blocks[layerIndex][`${name.toLowerCase()}_proj`][0];
      const example = model.norms.blocks[layerIndex].projections[name][headIndex];
      for (let d = 0; d < 4; d++) near(example.weights[d], matrix.weight[headIndex * 64 * 896 + d] * matrix.scale[headIndex * 64]);
    }
    near(Array.from(a.weights[head]).reduce((x, y) => x + y, 0), 1);
    for (let d = 0; d < 4; d++) {
      near(a.mixed[head * 64 + d], Array.from(a.weights[head]).reduce((sum, p, j) => sum + p * rows[j].layers[layerIndex].v[offset + d], 0));
      near(a.residual[d], Math.fround(a.input[d] + a.projected[d]));
      near(a.output[d], Math.fround(a.residual[d] + a.compressed[d]));
      near(a.activated[d], Math.fround(a.gate[d] / (1 + Math.exp(-a.gate[d])) * a.up[d]));
    }
    for (const [stage, steps] of Object.entries(computation.COMPUTATION_STEPS)) for (let step = 0; step <= steps.length; step++) {
      const html = computation.renderComputation({ stage: +stage, step, layer: a, layerIndex, row, head,
        trace, rows, norms: model.norms, round, roundIndex: 0, promptLength: ids.length,
        decode: (...args) => tokenizer.decode(...args), escape, tokenById, tokenName: j => tokenById(ids[j]),
      });
      assert.ok(html.includes('substep-explain'));
      // Every animated contribution needs a visible origin and destination.
      const nodes = [...html.matchAll(/data-node="([^"]+)"/g)].map(m => m[1]);
      assert.equal(nodes.length, new Set(nodes).size, 'stations have unique identities');
      for (const [, from, to] of html.matchAll(/data-transfer-from="([^"]+)" data-transfer-to="([^"]+)"/g)) {
        assert.ok(nodes.includes(from) && nodes.includes(to), `missing animated endpoint ${from} -> ${to}`);
      }
      assert.ok(!html.includes('NaN') && !html.includes('undefined'), `stage=${stage} step=${step} layer=${layerIndex} head=${head}: ${html.match(/.{0,80}(?:NaN|undefined).{0,80}/)?.[0]}`);
      if (step === steps.length) assert.ok(html.includes('calc-handoff'));
      scenes++;
    }
  }
}
// Exercise the real application navigation against a minimal DOM, offline.
const elements = new Map();
const clicks=[],changes=[];
const element = id => {
  if (!elements.has(id)) elements.set(id, { children: [], innerHTML: '', value: '', dataset: {}, style:{}, remove(){}, classList:{toggle(){},contains(){return false;}},
    listeners: {}, setAttribute() {}, removeAttribute() {}, addEventListener(event,callback) { this.listeners[event]=callback; }, querySelectorAll: () => [], querySelector: selector => element(`${id}:${selector}`),
    focus() {}, scrollIntoView() {},
  });
  return elements.get(id);
};
let source = await readFile(new URL('app.js', base), 'utf8');
source = source.replace(/^import .*;\r?\n/gm, '').replaceAll('import.meta.url', JSON.stringify(base.href))
  .replace(/^ensureTokenizer\(\)\.then.*$/m, '');
source += '\nglobalThis.acceptance = { get state() { return state; }, go, navigate, showLessonStep, selectRound, selectPosition, setLayer, renderStage, renderLearning, readProjection, async ready(fixture) { tokenizer = fixture.tokenizer; questionLesson = fixture.questionLesson; promptIds = fixture.ids; norms = fixture.norms; state = { ...startState(), surface: "course", activations: fixture.rows, logits: fixture.logits }; worker = { postMessage(message) { const pending = workerPending; workerPending = undefined; pending.resolve(message.action === "inspectProjection" ? {inspection:fixture.inspect(...message.ids)} : fixture.append); } }; render(); } };';
source += '\nglobalThis.interactions = {startPlayback,stopPlayback,readLinear,readCache,applySetting,resetModel,generate, get playbackMode(){return playbackMode;}, installWorker(callback){worker={postMessage(message){const pending=workerPending;workerPending=undefined;Promise.resolve(callback(message)).then(pending.resolve,pending.reject);}};}};';
source=source.replace('questionLesson = fixture.questionLesson;', 'questionLesson = fixture.questionLesson; tokenizationData = prepareTokenization(QUESTION,questionLesson,tokenizer);');
const timers=new Map();let timerId=0;
const context = vm.createContext({ ...engine, ...lesson, ...computation, ...tokenModule, ...tokenizationLesson, ...navigation, ...embeddingIntro, ...embeddingContinuation, ...rmsnormLesson, ...ffnRmsnormLesson, ...swigluLessonModule, ...finalLogitsModule, ...probabilityModule, ...autoregressiveModule, ...inferenceJourney, ...prefillLayer, ...prefillAttention, ...prefillFlow, ...prefillInput, ...prefillKv, ...prefillCompletion, ...generationFlow, ...generationLesson, ...learning, ...workbench, ...teaching, LEARNING_CONTENT, createMatrixWorkbench,lessonStep,createLessonMotion,createDOMLesson,ATTENTION_COURSE,attentionPlan,createAttentionLesson,
  setTimeout(callback){timers.set(++timerId,callback);return timerId;},clearTimeout(id){timers.delete(id);},
  createFlow: () => () => {}, modelJSON() { throw new Error('unexpected network'); }, URL,
  document: { head:{insertAdjacentHTML(){}}, documentElement:{dataset:{},classList:{toggle(){}}}, getElementById: element, addEventListener(event,callback) {if(event==='click')clicks.push(callback);if(event==='change')changes.push(callback);}, querySelectorAll: () => [] },
  location: { hostname: 'localhost' }, matchMedia: () => ({ matches: false }), console,
});
vm.runInContext(source, context);
const api = context.acceptance;
const interactions=context.interactions;
const tick=async()=>{assert.ok(timers.size);const [id,callback]=timers.entries().next().value;timers.delete(id);await callback();};
const ranked = computation.rankedFor(logits, config);
const chosen = engine.choose(ranked, engine.randomAt(config.seed, 0));
const nextRow = model.forward(chosen), nextLogits = model.logits(nextRow);
await api.ready({ tokenizer, questionLesson, ids, norms: model.norms, rows, logits, inspect:(...args)=>model.inspectProjection(...args), append: { rows: [nextRow], logits: nextLogits } });
const click=data=>{const button={dataset:data,closest(){return {querySelector:()=>({textContent:''})};}};clicks.forEach(callback=>callback({target:{closest:selector=>selector.includes('button[data-open-course]')||selector.includes('button[data-inference-phase]')||selector.includes('button[data-pl-residual]')||selector.includes('button[data-ps-')||selector.includes('button[data-ar-')?null:button}}));};
api.go(3); click({learningDepth:'derivation'});
assert.equal(api.state.learningDepth,'derivation');
api.state.projectionComponent=17;
await api.readProjection();
assert.equal(api.state.projectionInspection.component,17);
click({symbolKey:'Wq'});
assert.ok(elements.get('learning-panel').innerHTML.includes('896 项乘积之和'));
click({tensorScope:'sequence'});assert.equal(api.state.tensorScope,'sequence');
api.go(4);
const originalQ=rows[api.state.row].layers[0].q.slice(),recordedLayer=api.state.layer;
elements.get('learning-panel').listeners.input({target:{dataset:{labParam:'delta'},type:'range',value:'1.2'}});
assert.equal(api.state.experiments[4].delta,1.2);
assert.equal(api.state.layer,recordedLayer);assert.deepEqual(rows[api.state.row].layers[0].q,originalQ);
click({labReset:''});assert.equal(api.state.experiments[4],undefined);
click({quizAnswer:'1'});assert.equal(api.state.quizAnswers[4],1);
// Transport is independent of learning depth, phase navigation and generation.
api.state.learningDepth='intuition';api.go(0);
api.navigate(1);assert.equal(api.state.lessonStep,2);assert.equal(api.state.learningDepth,'intuition');
api.state.learningDepth='derivation';api.go(4);
const sameRow=api.state.row,sameHead=api.state.head;
api.navigate(1);assert.equal(api.state.lessonStep,2,'Attention opens at lesson 1 and advances only on explicit navigation');
assert.equal(api.state.row,sameRow);assert.equal(api.state.head,sameHead);
api.state.learningDepth='calculation';api.setLayer(0);
let teachingScenes=0;
for(let stage=0;stage<12;stage++){
  if(stage===4){api.state.lessonStep=1;api.state.attentionPage=1;}
  api.go(stage);
  await api.showLessonStep(99);assert.equal(api.state.lessonStep,[0,1,2,4,7,8,9,10,11].includes(stage)?1:0,'cannot skip ahead');
  const steps=teaching.TEACHING_STEPS[stage];
  const o={...options,stage,trace,rows,norms:model.norms,round,roundIndex:0,lesson:questionLesson,tokenById};
  const before=rows[selected].layers[0].q.slice();
  for(let step=0;step<=steps.length;step++){
    const f=teaching.teachingFrame({...o,step});
    assert.equal(f.step,step);assert.ok(f.action&&f.why&&f.result&&f.next);
    assert.equal(new Set(f.nodes.map(n=>n.id)).size,f.nodes.length);
    for(const e of f.edges)assert.ok(f.nodes.some(n=>n.id===e.from)&&f.nodes.some(n=>n.id===e.to));
    assert.ok(!teaching.renderTeachingFrame(f).includes('NaN'),'no invented/missing numbers');
    if(stage===1&&step===4)await api.navigate(1);
    else if(step&&stage!==0&&stage!==2&&stage!==7&&stage!==8&&stage!==9&&stage!==10&&stage!==11&&stage!==4&&!(stage===1&&step<4))await api.showLessonStep(step);
    teachingScenes++;
  }
  if(stage===0){
    interactions.startPlayback();assert.equal(interactions.playbackMode,null);assert.equal(timers.size,0);
    interactions.startPlayback('history');assert.equal(interactions.playbackMode,null);
    api.navigate(1);assert.equal(api.state.lessonStep,2);api.navigate(1);assert.equal(api.state.lessonStep,3);
    api.navigate(1);assert.equal(api.state.lessonStep,4,'one click leaves the BPE role page');
    api.navigate(-1);assert.equal(api.state.lessonStep,3);api.navigate(1);
    for(let n=5;n<=6;n++){api.navigate(1);assert.equal(api.state.lessonStep,n);}
    api.navigate(-1);assert.equal(api.state.lessonStep,5);api.navigate(1);api.navigate(1);assert.equal(api.state.stage,1);
    assert.deepEqual(rows[selected].layers[0].q,before);continue;
  }
  if(stage===2||stage===7){
    interactions.startPlayback();assert.equal(interactions.playbackMode,null);assert.equal(timers.size,0);
    interactions.startPlayback('history');assert.equal(interactions.playbackMode,null);
    api.navigate(-1);if(stage===7){assert.equal(api.state.stage,4);api.go(7);}assert.equal(api.state.lessonStep,1);
    await api.navigate(1);assert.equal(api.state.lessonStep,2);await api.navigate(1);assert.equal(api.state.lessonStep,3);
    await api.navigate(-1);assert.equal(api.state.lessonStep,2);await api.navigate(1);assert.equal(api.state.completedStages[stage],true);
    api.navigate(1);assert.equal(api.state.stage,stage===7?8:4);assert.deepEqual(rows[selected].layers[0].q,before);continue;
  }
  if(stage===11){
    interactions.startPlayback();assert.equal(interactions.playbackMode,null);assert.equal(timers.size,0);interactions.startPlayback('history');assert.equal(interactions.playbackMode,null);
    for(const n of [2,3,4]){await api.navigate(1);assert.equal(api.state.lessonStep,n);}await api.navigate(-1);assert.equal(api.state.lessonStep,3);await api.navigate(1);assert.equal(api.state.stage,11);assert.equal(api.state.history.length,0);continue;
  }
  if(stage===10){
    interactions.startPlayback();assert.equal(interactions.playbackMode,null);assert.equal(timers.size,0);interactions.startPlayback('history');assert.equal(interactions.playbackMode,null);
    api.navigate(-1);assert.equal(api.state.stage,9);api.go(10);assert.equal(api.state.lessonStep,1);
    for(const n of [2,3,4]){await api.navigate(1);assert.equal(api.state.lessonStep,n);}await api.navigate(-1);assert.equal(api.state.lessonStep,3);await api.navigate(1);assert.equal(api.state.completedStages[10],true);api.navigate(1);assert.equal(api.state.stage,11);continue;
  }
  if(stage===9){
    interactions.startPlayback();assert.equal(interactions.playbackMode,null);assert.equal(timers.size,0);
    interactions.startPlayback('history');assert.equal(interactions.playbackMode,null);
    api.navigate(-1);assert.equal(api.state.stage,8);api.go(9);assert.equal(api.state.lessonStep,1);
    for(const n of [2,3]){await api.navigate(1);assert.equal(api.state.lessonStep,n);}await api.navigate(-1);assert.equal(api.state.lessonStep,2);await api.navigate(1);assert.equal(api.state.completedStages[9],true);api.navigate(1);assert.equal(api.state.stage,10);continue;
  }
  if(stage===8){
    interactions.startPlayback();assert.equal(interactions.playbackMode,null);assert.equal(timers.size,0);api.navigate(-1);assert.equal(api.state.stage,7);api.go(8);assert.equal(api.state.lessonStep,1);
    for(const n of [2,3,4]){await api.navigate(1);assert.equal(api.state.lessonStep,n);}await api.navigate(-1);assert.equal(api.state.lessonStep,3);await api.navigate(1);assert.equal(api.state.completedStages[8],true);api.navigate(1);assert.equal(api.state.stage,9);continue;
  }
  if(stage===4){api.go(5);assert.deepEqual(rows[selected].layers[0].q,before);continue;}
  api.navigate(-1);assert.equal(api.state.lessonStep,steps.length-1);
  await api.showLessonStep(steps.length);
  api.navigate(1);assert.equal(api.state.stage,stage===2?4:Math.min(11,stage+1),'the explicit next action continues to the next stage');
  assert.equal(api.state.lessonStep,stage===11?steps.length:stage===1?1:stage===6?api.state.ffnRmsPage??1:stage===7?api.state.swigluPage??1:(stage===2||stage===3)?api.state.attentionPage:0);assert.equal(api.state.layer,0);
  assert.deepEqual(rows[selected].layers[0].q,before);
}
assert.equal(api.state.history.length,0,'all teaching steps leave actual generation untouched');
await interactions.generate(false);assert.equal(api.state.history.length,1,'only generation appends');
api.go(0);api.state.lessonStep=6;api.state.lessonToken=2;api.state.row=ids.length;api.navigate(1);
assert.equal(api.state.stage,1);assert.equal(api.state.row,questionLesson.tokens[2].position,'Tokenization hands its tracked body Token to Embedding even after exploring generated positions');
api.selectRound(1);api.selectPosition(ids.length);api.go(2);
assert.equal(api.state.row,ids.length,'newly generated position remains selectable');
api.go(9);assert.ok(elements.get('stage-content').innerHTML.includes('RMSNorm'));
for (const config of [
  { temperature: .7, method: 'greedy', k: 20, p: .8, seed: 42 },
  { temperature: 1.4, method: 'top-k', k: 1, p: .8, seed: 42 },
  { temperature: 1, method: 'top-p', k: 20, p: 1, seed: 42 },
]) {
  const ranked = computation.rankedFor(logits, config);
  assert.equal(ranked.length, engine.TOKEN_VOCAB);
  near(ranked.reduce((sum, r) => sum + r.filtered, 0), 1);
  const html = computation.renderComputation({ stage: 10, step: 4, trace, round: { ...round, config },
    roundIndex: 0, tokenById, tokenName: j => tokenById(ids[j]), row: 0 });
  assert.ok(!html.includes('undefined') && !html.includes('NaN'));
}
// Actual event handlers: preserve shared selection, finite window navigation,
// sampling isolation, cache reads, timed stepping/replay and generation pause.
const snapshotLength=api.state.history.length;
api.go(3);api.state.tabs[3]=1;api.state.head=7;
click({cell:'K element',row:'25',column:'67',sequenceColumn:'false'});
assert.equal(api.state.head,7);assert.equal(api.state.projectionComponent,3);assert.equal(api.state.row,25);
click({projectionCell:'K:17'});await Promise.resolve();await Promise.resolve();
assert.equal(api.state.symbols[3],'kRaw');assert.equal(api.state.projectionName,'K');assert.equal(api.state.projectionInspection.component,17);
api.go(4);api.state.learningDepth='calculation';api.setLayer(5);api.state.head=7;
click({attentionCell:'25:26'});
assert.equal(api.state.row,25);assert.equal(api.state.explorer.keyPosition,26);
assert.equal(api.state.selection.kind,'attention');assert.equal(api.state.inspectorOpen,true);
assert.ok(elements.get('learning-panel').innerHTML.includes('Q')||elements.get('inspector-title').textContent.includes('Q'));
click({inspectorClose:''});assert.equal(api.state.inspectorOpen,false);
click({navToggle:''});assert.equal(api.state.navCollapsed,true);
click({inspectorToggle:''});assert.equal(api.state.inspectorOpen,true);
click({learningDepth:'derivation'});click({learningDepth:'intuition'});click({learningDepth:'calculation'});
assert.equal(api.state.row,25);assert.equal(api.state.layer,5);assert.equal(api.state.head,7);
assert.equal(api.state.explorer.keyPosition,26);
const change=(dataset,value,max='895',min='0')=>elements.get('learning-panel').listeners.change({target:{dataset,value,max,min,hasAttribute(key){return key==='data-tensor-index'&&'tensorIndex'in dataset||key==='data-tensor-row-start'&&'tensorRowStart'in dataset;}}});
change({explorerField:'attentionView'},'masked');assert.equal(api.state.explorer.attentionView,'masked');
change({explorerField:'dimension'},'17','63');assert.equal(api.state.tensorComponent,17);
assert.ok(!elements.get('stage-content').innerHTML.includes('完整注意力权重 A'),'legacy duplicated matrix is removed');
assert.ok([...elements.get('stage-content').innerHTML.matchAll(/data-attention-cell=/g)].length<=144,'one windowed primary heatmap');
click({inspectorTab:'advanced'});api.state.inspectorTool='source';api.renderLearning();
assert.ok(!elements.get('learning-panel').innerHTML.includes('data-attention-cell='),'inspector does not duplicate the main heatmap');
click({symbolKey:'q'});click({captureTensor:''});assert.equal(api.state.tensorBaseline.values.length,64);
click({tensorScope:'column'});change({tensorRowStart:''},'12','32');assert.equal(api.state.tensorRowStart,12);
click({tensorPick:'13:17'});assert.equal(api.state.row,13);assert.equal(api.state.tensorComponent,17);
click({clearTensor:''});assert.equal(api.state.tensorBaseline,null);
click({selectTensor:'q',dimension:'9'});assert.equal(api.state.tensorComponent,9);assert.equal(api.state.symbols[4],'q');assert.equal(api.state.selection.kind,'tensor');
click({pickHead:'13'});assert.equal(api.state.head,13);
click({pickHead:'7'});
const previousHistoryCount=api.state.history.length;
const teachingStage=api.state.stage;
elements.get('transport-mode').listeners.change({target:{value:'history'}});
assert.equal(api.state.transportMode,'history');assert.equal(api.state.stage,teachingStage);assert.equal(api.state.history.length,previousHistoryCount,'switching replay mode does not generate');
elements.get('transport-mode').listeners.change({target:{value:'lesson'}});assert.equal(api.state.transportMode,'lesson');
api.go(4);
const configBefore=JSON.stringify(api.state.config);
api.go(10);change({samplingParam:'temperature'},'1.6','2','.2');change({samplingParam:'method'},'top-k-p');
click({repeatSample:''});assert.equal(api.state.explorer.sampleCount,1);
assert.equal(JSON.stringify(api.state.config),configBefore);assert.equal(api.state.history.length,snapshotLength);
click({samplingReset:''});assert.equal(api.state.explorer.sampling,undefined);
interactions.installWorker(message=>message.action==='inspectLinear'?{linear:model.inspectLinear(...message.ids)}:message.action==='inspectCache'?{cacheInspection:model.inspectCache(...message.ids)}:message.action==='prefill'?{rows,logits,cache:{...model.cacheSummary(),phase:'Prefill',processed:ids.length,previousLength:0}}:{rows:[nextRow],logits:nextLogits,cache:{...model.cacheSummary(),phase:'Decode',processed:1,previousLength:ids.length}});
api.go(8);api.state.tensorComponent=17;api.state.explorer.featureDimension=123;
const ffnInput=learning.tensorDefinitions({...options,stage:8,workbench:true}).find(t=>t.key==='y');assert.deepEqual(ffnInput.values,Array.from(rows[selected].layers[0].rms2.out),'FFN input inspector uses the second RMSNorm');
await interactions.readLinear('gate_proj');assert.equal(api.state.linearInspection.component,123);
await interactions.readLinear('down_proj');assert.equal(api.state.linearInspection.component,17);
api.go(11);click({cachePosition:'2'});await interactions.readCache();assert.equal(api.state.cacheInspection.position,2);assert.equal(api.state.cacheInspection.head,1);
const historyLength=api.state.history.length;
api.go(4);interactions.startPlayback();assert.equal(interactions.playbackMode,null,'Attention cannot schedule automatic teaching');assert.equal(timers.size,0);
interactions.startPlayback('history');assert.equal(interactions.playbackMode,null,'Attention has no automatic history playback');assert.equal(timers.size,0);
api.go(5);interactions.startPlayback();assert.equal(interactions.playbackMode,'lesson');
await tick();assert.equal(api.state.lessonStep,1);interactions.stopPlayback();assert.equal(timers.size,0);
assert.equal(api.state.history.length,historyLength);
interactions.startPlayback();await tick();assert.equal(api.state.lessonStep,2);click({stageRestart:''});assert.equal(api.state.lessonStep,1);assert.equal(timers.size,0);interactions.stopPlayback();
api.state.history.push({...api.state.history[0],length:ids.length+1,logits:nextLogits,config:{...config,temperature:1.2}});
api.selectRound(0);interactions.startPlayback('history');await tick();assert.equal(api.state.round,1);await tick();assert.equal(interactions.playbackMode,null);
interactions.startPlayback('history');assert.equal(api.state.round,0,'restart history playback from the last saved round');assert.equal(interactions.playbackMode,'history');await tick();assert.equal(api.state.round,1);interactions.stopPlayback();
api.go(11);click({inspectorTab:'advanced'});api.state.inspectorTool='source';click({saveRun:''});assert.ok(elements.get('learning-panel').innerHTML.includes('1.2'));
await interactions.resetModel();assert.equal(api.state.history.length,0);api.go(11);click({inspectorTab:'advanced'});api.state.inspectorTool='source';api.renderLearning();assert.ok(elements.get('learning-panel').innerHTML.includes('展开 2 轮设置'),'saved actual runs survive experiment reset');
// Pausing in-flight generation commits exactly the current token, not another.
let finishAppend;
interactions.installWorker(()=>new Promise(resolve=>{finishAppend=resolve;}));
const generating=interactions.generate(true);assert.ok(finishAppend);
await interactions.generate(true);finishAppend({rows:[nextRow],logits:nextLogits});await generating;
assert.equal(api.state.history.length,1);assert.equal(api.state.done,false);
// Full teaching playback stops at this stage and cannot append.
api.go(11);interactions.startPlayback();assert.equal(timers.size,0,'Autoregressive teaching cannot schedule playback');
assert.equal(interactions.playbackMode,null);assert.equal(api.state.history.length,1);
click({clearRuns:''});
api.selectRound(0);
api.state.history[0].chosen = tokenModule.EOS;
api.go(11);
for (let step = 1; step <= 4; step++) await api.showLessonStep(step);
api.state.done=true;api.state.autoregressiveCursor=api.state.history.length;api.navigate(1);assert.equal(api.state.completedStages[11],true);assert.equal(elements.get('next').disabled,true,'completed final page cannot generate another round');
const stoppedRound = api.state.round;
api.navigate(1);
assert.equal(api.state.round, stoppedRound, 'EOS cannot enter another round');
// Stress the actual runtime with two cached score magnitudes that used to
// replace a larger scaled maximum with a smaller one (and overflow exp).
{
const position=model.length, qRaw=nextRow.layers[0].qRaw, q=new Float32Array(64);
for(let pair=0;pair<32;pair++){const rotated=ropeExperiment([qRaw[pair],qRaw[pair+32]],[0,0],position,0,pair).q;q[pair]=rotated[0];q[pair+32]=rotated[1];}
const normQ=dot(Array.from(q),Array.from(q)),savedKeys=[model.cache[0][0].k.slice(),model.cache[0][1].k.slice()];
for(let j=0;j<2;j++){model.cache[0][j].k.fill(0);for(let d=0;d<64;d++)model.cache[0][j].k[d]=q[d]*(j===0?16000:4000)/normQ;}
const stressed=model.forward(chosen);
assert.ok(stressed.layers[0].weights[0].every(Number.isFinite));near(stressed.layers[0].weights[0].reduce((s,x)=>s+x),1);
savedKeys.forEach((k,j)=>model.cache[0][j].k.set(k));model.cache.forEach(layer=>layer.pop());model.length--;
}
// Second-round adapters and full dot-product traces use the same real records.
const tensorConfig=describeModel(model),inspectTensor=createTensorInspection(model),matrixCache=new Map();
const realWeight=(layer,name,transposed)=>{
  const key=`${layer}:${name}:${transposed}`;
  if(!matrixCache.has(key)){
    const shape=name==='embedding'?[tensorConfig.vocab,tensorConfig.width]:tensorConfig.tensors[name];
    matrixCache.set(key,new RemoteMatrix({id:key,name,shape:transposed?[shape[1],shape[0]]:shape,storedShape:shape,tensor:name,layer,transposed,request:async q=>inspectTensor(q)}));
  }
  return matrixCache.get(key);
};
let matrixProofs=0;
const immutableBefore={length:model.length,weight:model.blocks[0].q_proj[0].weight.slice(),activation:rows[selected].layers[0].qRaw.slice(),cache:model.cache[0][0].k.slice()};
for(const layer of [0,23])for(const head of [0,7,13]){
  const opts={...options,stage:3,rows,trace:{ids,logits},row:selected,layerIndex:layer,head,norms:model.norms};
  for(const tab of ['Q','K','V']){
    const scene=buildMatrixScene(opts,tensorConfig,{tab},(name,t)=>realWeight(layer,name,t));
    const h=tab==='Q'?head:gqaHead(head,tensorConfig);
    assert.deepEqual(scene.A.shape,[ids.length,tensorConfig.width]);
    for(const component of [0,17,63]){
      const j=h*tensorConfig.headDim+component,t=await new MatrixMultiplication(scene).trace(selected,j);
      near(t.result,t.actual,1e-3);assert.equal(t.n,tensorConfig.width);assert.equal(t.prefix.length,t.n+1);matrixProofs++;
    }
  }
  const att=attentionMatrices(rows,layer,head,tensorConfig,ids.length);
  for(const query of [0,selected,ids.length-1]){
    near(att.actual.shape[0],ids.length);
    for(let key=0;key<ids.length;key++){
      assert.equal(att.actual.get(query,key),rows[query].layers[layer].weights[head][key]??0);
      near(att.row(query).probability[key],att.actual.get(query,key),1e-7);
      if(key>query){assert.equal(att.masked.get(query,key),-Infinity);assert.equal(att.actual.get(query,key),0);}
    }
    for(const d of [0,31,63]){const t=dotTrace(att.actual,att.V,query,d,{actual:att.H.get(query,d)});near(t.result,t.actual,1e-5);matrixProofs++;}
  }
}
for(const stage of [2,6,7,8,9])for(const tab of stage===6?['projection','residual']:stage===8?['gate','up','silu','product','down','residual']:stage===9?['logits','norm']:['norm']){
  const opts={...options,stage,rows,trace:{ids,logits},row:selected,layerIndex:0,head:7,norms:model.norms};
  const scene=buildMatrixScene(opts,tensorConfig,{tab},(name,t)=>realWeight(0,name,t));
  assert.ok(scene);const i=scene.C.shape[0]===1?0:selected,j=stage===9&&tab==='logits'?ranked[0].id:17;
  if(scene.kind==='multiplication'){const t=await new MatrixMultiplication(scene).trace(i,j);near(t.result,t.actual,2e-3);matrixProofs++;}
  if(scene.kind==='elementwise'&&scene.operator==='+'){assert.equal(Math.fround(scene.A.get(i,j)+scene.B.get(i,j)),scene.C.get(i,j));matrixProofs++;}
  if(scene.kind==='elementwise'&&scene.operator==='⊙'){assert.equal(Math.fround(scene.A.get(i,j)*scene.B.get(i,j)),scene.C.get(i,j));matrixProofs++;}
}
const tensorStarted=performance.now(),fullOverview=inspectTensor({name:'q_proj',mode:'overview',transposed:true});
const tensorOverviewMs=performance.now()-tensorStarted;
assert.equal(fullOverview.counts.reduce((a,b)=>a+b,0),tensorConfig.width**2);
assert.ok(fullOverview.values.length<=65536);assert.ok(tensorOverviewMs<10000,'full overview coarse performance guard');
assert.equal(model.length,immutableBefore.length);assert.deepEqual(model.blocks[0].q_proj[0].weight,immutableBefore.weight);assert.deepEqual(rows[selected].layers[0].qRaw,immutableBefore.activation);assert.deepEqual(model.cache[0][0].k,immutableBefore.cache);
console.log(`PASS: ${matrixProofs} real matrix proofs across Q/K/V, GQA attention, A×V, Output/FFN/LM Head, residual and SwiGLU; bounded complete Wq overview ${tensorOverviewMs.toFixed(1)} ms; model/cache/weights/activations unchanged.`);
console.log(`PASS: ${teachingScenes} teaching frames + ${scenes} real-weight calculation scenes + ${learningScenes} learning views + ${workbenchScenes} workbench views and 180 inspector views; FFN/cache inspection, FP32 attention provenance, shared state, tensor comparison, sampling isolation, playback/pause/reset, actual-run comparison, generation pause and runtime overflow regression. Cached attention inspection: ${inspectionMs.toFixed(1)} ms / 20 renders (window ≤144 cells).`);
