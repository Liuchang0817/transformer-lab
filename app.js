import { QUESTION, SYSTEM_PROMPT, MAX_NEW, WIDTH, LAYERS, HEADS, KV_HEADS, HEAD_WIDTH, VOCAB_SIZE, distribution, randomAt, choose } from './engine.js';
import { Qwen2Tokenizer, EOS, END_OF_TEXT } from './qwen2-tokenizer.js';
import { modelJSON } from './model-cache.js';
import { renderWorkbenchVisual } from './workbench-view.js';
import { TEACHING_STEPS, teachingFrame, createTeachingPlayer } from './teaching-animation.js';
import { LESSON_STEPS, prepareQuestion, renderLesson } from './lesson.js';
import { COMPUTATION_STEPS, renderComputation, rankedFor } from './computation-lesson.js';
import { renderLearningPanel, renderTensorInspector, renderLabOutput, tensorDefinitions } from './learning-lab.js';
import { LEARNING_CONTENT } from './learning-content.js';
import { createMatrixWorkbench } from './matrix-workbench.js';
import { lessonStep } from './lesson-curriculum.js';
import { createLessonMotion } from './lesson-motion.js';
import { createDOMLesson } from './lesson-dom.js';
import { ATTENTION_COURSE, attentionPlan } from './attention-course.js';
import { createAttentionLesson } from './attention-lesson.js';
import { TOKENIZATION_COURSE, prepareTokenization, renderTokenization } from './tokenization-lesson.js';
import { TEACHING_NAVIGATION, navigationStage, navigationMarkup } from './stage-navigation.js';
import { embeddingIntroStep, embeddingPage, renderEmbeddingIntro } from './embedding-intro.js';
import { EMBEDDING_TITLES, renderEmbeddingContinuation } from './embedding-continuation.js';
import { RMS_COURSE, renderRmsNorm } from './rmsnorm-lesson.js';
import { FFN_RMS_COURSE, renderFfnRmsNorm } from './ffn-rmsnorm-lesson.js';
import { SWIGLU_COURSE, createSwiGLULesson } from './swiglu-lesson.js';
import { FINAL_COURSE, createFinalLogitsLesson } from './final-logits-lesson.js';
import { PROBABILITY_COURSE, renderProbabilityLesson, probabilityRecord } from './probability-lesson.js';
import { AUTOREGRESSIVE_COURSE, createAutoregressiveLesson, generationStop } from './autoregressive-lesson.js';
import {INFERENCE_PHASES,journeyBreadcrumb,journeyProgress,renderJourneyPage,INFERENCE_CSS} from './inference-journey.js';
import {getPrefillLayerContext,getTransformerLayerContext,renderPrefillLayer,renderTransformerLayer,LAYER_MODULES,PREFILL_LAYER_CSS} from './prefill-layer.js';
import { prefillAttentionRecord, renderPrefillAttention, PREFILL_STEP_FLOW, PREFILL_CSS } from './prefill-attention.js';
import {INPUT_COURSES,prefillEmbeddingContext,renderPrefillInput,PREFILL_INPUT_CSS} from './prefill-input.js';
import {KV_COURSE} from './prefill-kv.js';
import {COMPLETION_COURSE} from './prefill-completion.js';
import {createGenerationFlow,pendingSelection,isAppended,decodeRecord,predictionRecord} from './generation-flow.js';
import {cacheRecord,renderKvLesson} from './prefill-kv.js';
import {DECODE_STEPS,FIRST_STEPS,generationContext,selectedTokenMarkup,renderDecodeGate,renderDecodeCacheBrief,renderStopSummary,GENERATION_CSS} from './generation-lesson.js';
import {PREFILL_FLOW,prefillStep,renderPrefillFlowContext,renderPrefillFlowPage,renderPromptStrip,PREFILL_FLOW_CSS} from './prefill-flow.js';

const byId = id => document.getElementById(id);
document.head.insertAdjacentHTML('beforeend',`<style data-inference-style>${INFERENCE_CSS}${PREFILL_CSS}</style><style data-prefill-flow-style>${PREFILL_FLOW_CSS}${PREFILL_INPUT_CSS}</style>`);
const localPreview = ['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);
const pad = n => String(n).padStart(2, '0');
const num = (n, digits = 3) => Number.isFinite(n) ? (Math.abs(n) < 0.5 * 10 ** -digits ? 0 : n).toFixed(digits) : '−∞';
const pct = n => `${(n * 100).toFixed(n > 0 && n < 0.001 ? 3 : 1)}%`;
const label = id => tokenizer?.labels[id] ?? (id === EOS ? 'EOS' : String(id));
const escape = value => String(value).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const showToken = id => escape(label(id));
let tokenizer;
let questionLesson;
let tokenizationData;
let embeddingRope;
let embeddingRopeRevision=0;
let promptIds = [];
let worker;
let workerRequest = 0;
let workerPending;
let workerJobs = [];
let norms;
let tensorConfig;
let prefillRecord, prefillSerial=0;
let renderingPrefill=false;
let busy = false;
let generationRunning = false, generationContinue = false;
let playbackTimer, playbackEpoch = 0, playbackMode = null;
let lessonRevision=0, currentLessonPlan=null, currentLessonData=null, motionDone=Promise.resolve(), pausedAuto=false, plainSceneHTML=null;
let lessonPaused = false;
const savedRuns = [];
const initialConfig = () => ({ temperature: 0.7, method: 'top-p', k: 20, p: 0.8, seed: 42 });
const startState = () => ({ surface:'inference', inferencePhase:'input', learningDepth: 'intuition', inspectorOpen: false, inspectorTab: 'details', inspectorTool: 'tensor', selection: null, navCollapsed: false, transportMode: 'lesson', completedStages: {}, derivations: {}, symbols: {}, experiments: {}, quizAnswers: {}, tensorScope: 'component', tensorComponent: 0, tensorRowStart: null, tensorBaseline: null, projectionComponent: 0, projectionName: 'Q', projectionInspection: null, linearInspection: null, explorer: {}, cacheReport: null, cacheInspection: null, playbackDelay: 1000, reducedMotion: false, embeddingId: null, embeddingInspection: null, viewMode: 'guided', stage: 0, layer: 0, head: 0, row: questionLesson?.tokens[0].position ?? 0, lessonStep: 0, lessonToken: 0, round: 0, tabs: {}, pages: {}, history: [], ids: [...promptIds], config: initialConfig(), done: false, activations: [], logits: null });
let state = startState();
const generationFlow=createGenerationFlow({state:()=>state,append:id=>askWorker('append',[id])});
const inferenceActive=()=>state.surface==='inference';
const pilotActive=()=>inferenceActive()&&state.inferencePhase==='prefill'&&Boolean(state.prefillPilot?.active);
const generationActive=()=>inferenceActive()&&['first','decode','stop'].includes(state.inferencePhase);
const decodeActive=()=>generationActive()&&state.inferencePhase==='decode';
const layerActive=()=>pilotActive()||decodeActive();
const sharedDecodeCSS=(PREFILL_CSS+PREFILL_LAYER_CSS+PREFILL_FLOW_CSS).replaceAll('[data-prefill-pilot=true]',':is([data-prefill-pilot=true],[data-decode-pilot=true])').replaceAll('data-prefill-view','data-layer-view');
document.head.insertAdjacentHTML('beforeend',`<style data-generation-style>${sharedDecodeCSS}${GENERATION_CSS}</style>`);
const lessonMotion=createLessonMotion({onState(snapshot){state.animation=snapshot;byId('stage-content').dataset.animationStatus=snapshot.status;renderTransport();}});
const domLesson=createDOMLesson({root:byId('stage-content'),onSelect(selection){state.selection=selection;state.inspectorOpen=true;state.inspectorTab='details';renderLearning();}});
const matrixWorkbench = createMatrixWorkbench({requestRope:async(position,pair)=>(await askWorker('inspectRope',[position,pair])).rope,onTeachingInterrupt(){stopPlayback();state.lessonStep=0;currentLessonPlan=null;renderNav();renderTransport();},root:byId('stage-content'),request:async query=>(await askWorker('inspectTensor',[query])).tensor,onSelection(selection){
  if(selection.inspect!==false&&lessonMotion.state.status==='playing')stopPlayback();
  state.selection=selection;if(selection.inspect!==false){state.inspectorOpen=true;state.inspectorTab='details';}
  state.tensorComponent=selection.col;
  if(state.stage===3&&['Q','K','V'].includes(matrixWorkbench.ui?.tab)){state.projectionName=matrixWorkbench.ui.tab;state.projectionComponent=selection.col%(tensorConfig?.headDim??64);state.symbols[3]=selection.key==='B'?`W${state.projectionName.toLowerCase()}`:selection.key==='A'?'x':({Q:'qRaw',K:'kRaw',V:'v'})[state.projectionName];}
  if(state.stage===4||state.stage===5){state.explorer.keyPosition=state.stage===5&&matrixWorkbench.scene?.kind==='multiplication'?matrixWorkbench.ui.k:selection.col;}
  if(Number.isInteger(selection.head)){state.head=selection.head;const picker=byId('stage-tools').querySelector('[data-head-select]');if(picker)picker.value=state.head;}
  if(Number.isInteger(selection.position)&&selection.position>=0&&selection.position<selectedRound().length)selectPosition(selection.position);
  renderHeader(selectedRound());renderLearning();
}});

const attentionLesson = createAttentionLesson({root:byId('stage-content'),request:async query=>(await askWorker('inspectTensor',[query])).tensor,
  onContext(){if(layerActive()){savePrefillSelection();renderStage();return;}stopPlayback({keepLesson:true});showLessonStep(state.lessonStep,{replay:true});},
  onInterrupt(){if(pilotActive()||state.stage===4)stopPlayback({keepLesson:true});},
  onSelect(){state.inspectorOpen=true;state.inspectorTab='details';renderLearning();}
});
const swigluLesson=createSwiGLULesson({request:async query=>(await askWorker('inspectTensor',[query])).tensor,onUpdate(){if(!inferenceActive()&&state.stage===8||layerActive()&&activeLayerView()?.module==='swiglu')renderStage();}});
const finalLogitsLesson=createFinalLogitsLesson({request:async query=>(await askWorker('inspectTensor',[query])).tensor,onUpdate(){if(!inferenceActive()&&state.stage===9||generationActive()&&generationModule()==='final')renderStage();}});
const autoregressiveLesson=createAutoregressiveLesson({request:async(layer,head,position)=>(await askWorker('inspectCache',[layer,head,position])).cacheInspection,onUpdate(){if(!inferenceActive()&&state.stage===11||generationActive()&&generationModule()==='autoregressive')renderStage();}});
let probabilityReady=false;
const currentPlan=()=>state.stage===4?attentionPlan(state.lessonStep):lessonStep(state.stage,state.lessonStep);

const usesIntroLesson = () => state.stage < 2 || (state.stage === 2 && state.layer === 0 &&
  (!questionLesson || questionLesson.tokens.some(token => token.position === state.row)));
const stepNames = () => state.stage===0?TOKENIZATION_COURSE.map(s=>s.name):state.stage===2?RMS_COURSE.map(s=>s.action):state.stage===7?FFN_RMS_COURSE.map(s=>s.action):state.stage===8?SWIGLU_COURSE.map(s=>s.action):state.stage===9?FINAL_COURSE.map(s=>s.action):state.stage===10?PROBABILITY_COURSE.map(s=>s.action):state.stage===11?AUTOREGRESSIVE_COURSE.map(s=>s.action):state.stage===4?ATTENTION_COURSE.map(s=>s.action):TEACHING_STEPS[state.stage].map(s=>s[0]);

const stages = [
  ['切分文本', 'Qwen BPE', '从用户正文出发，查看字节怎样合成 token。'],
  ['词向量与位置', '词嵌入与 RoPE', '跟踪同一组 Token ID 怎样进入第一层解码器。'],
  ['注意力前归一化', 'RMSNorm 1', '查看每个 token 怎样调整进入注意力前的向量尺度。'],
  ['Q / K / V 投影', '线性映射 + RoPE', '输入分别投影出 Q、K、V；Q、K 再施加旋转位置编码 RoPE。2 个 KV 头被 14 个 Q 头共享。'],
  ['缩放与因果遮罩', '缩放点积 + 因果遮罩 + GQA', '跟踪同一个查询头：先与各位置的键打分，再除以 √64，最后遮住未来位置。'],
  ['注意力聚合', 'Softmax → 加权求和', '用注意力权重对 V 加权求和，每个 Q 头得到一个 64 维输出。'],
  ['输出投影与残差', 'o_proj → 残差相加', '14 个头输出拼接后经过输出投影，再加回该层输入。'],
  ['前馈前归一化', 'RMSNorm 2', '送入前馈前，对刚更新的向量再做一次 RMSNorm。'],
  ['SwiGLU 前馈与残差', 'gate/up → SiLU → down → 残差', '前馈用 SwiGLU：gate 经 SiLU 后与 up 逐项相乘，再降维并加回残差。'],
  ['最终归一化与打分', '最终 RMSNorm → logits', '对最后输出做 RMSNorm，与词嵌入点积得到全词表 logits。'],
  ['候选概率与采样', '温度 → Softmax → 筛选 → 选择', '温度缩放后算 Softmax，再按采样策略筛选并选出一个 token。'],
  ['拼接与循环生成', '追加 → 再推理 / 停止', '把新 token 追加到序列继续推理，直到生成 <|im_end|> 或达到上限。'],
];
const stageNames = ['Tokenization', 'Embedding & Position', 'RMSNorm', 'Q/K/V Projection', 'Scaled Attention & Causal Mask', 'Attention Aggregation', 'Output Projection & Residual', 'FFN RMSNorm', 'SwiGLU FFN', 'Final RMSNorm & Logits', 'Probability & Sampling', 'Autoregressive Generation'];
const stageHints = [
  '先点一个 Token 查看 ID 和位置，再用「下一步」展开 UTF-8 字节与 BPE 合并。',
  '选择一个 Token，对照它的词表 ID 与向量预览；「下一步」解释查表和序列位置。',
  '对照归一化前后的同一分量；点击数值检查，用「下一步」分解 RMSNorm。',
  '从同一个输入看 Q、K、V 三条投影；点击输出分量检查数值与权重来源。',
  '先选一个 Query–Key 单元格，再切换 QKᵀ、缩放、Mask 和 Softmax 对照。',
  '先选一个注意力单元格，再查看下方各位置的 Value 贡献和当前头输出。',
  '从拼接的头输出沿箭头看输出投影，再对照输入、更新和残差结果。',
  '对照注意力残差与前馈输入；点击分量检查第二次归一化的数值。',
  '沿 Gate 与 Up 两条分支观察门控，点击 SiLU 或乘法节点检查所选特征。',
  '先看候选 Logit 的正负与排名；点击候选检查分数和词向量来源。',
  '点击候选对照原始概率与筛选后概率；正式采样设置在「采样参数」中。',
  '先观察上下文与缓存的循环关系；用独立的「生成 1 Token」产生实际回答。',
];

function choiceButtons(items, key, current) {
  return `<div class="segmented">${items.map(([name, value]) => `<button type="button" data-${key}="${value}" aria-pressed="${value === current}">${name}</button>`).join('')}</div>`;
}

function selectedRound() {
  return state.history[state.round] ?? { length: state.ids.length, logits: state.logits, config: state.config, cache: state.cacheReport };
}

function visiblePositions(length = selectedRound().length) {
  const question = questionLesson?.tokens.map(token => token.position) ?? [];
  const generated = Array.from({ length: Math.max(0, length - promptIds.length) }, (_, i) => promptIds.length + i);
  return [...question, ...generated].filter(position => position < length);
}

function positionLabel(position) {
  if (position === promptIds.length - 1) return '回答起点';
  return `${showToken(state.ids[position])} · 位置 ${position}`;
}

function selectPosition(position) {
  state.row = position;
  const index = questionLesson?.tokens.findIndex(token => token.position === position);
  if (index >= 0) state.lessonToken = index;
}

function inputContext(round) {
  return `<div class="input-context-line"><span>第 ${state.round+1} 轮 / 上下文 ${round.length} Tokens</span><small>${state.stage>=9?'使用末尾位置预测下一个 Token':'选择中央对象，在检查器中查看真实数值和来源'}</small></div>`;
}

function renderHeader(round) {
  const focus=round.length?(state.stage>=9?round.length-1:state.row):-1;
  const inLayer=state.stage>=2&&state.stage<=8||state.stage===11;
  byId('header-context').innerHTML=`<label>Layer <select id="layer" ${inLayer?'':'disabled'} aria-label="当前 Layer">${inLayer?Array.from({length:LAYERS},(_,i)=>`<option value="${i}"${i===state.layer?' selected':''}>${i+1} / ${LAYERS}</option>`).join(''):`<option>${state.stage>=9?'24 / 24':'输入'}</option>`}</select></label><label>Token <select id="position" ${focus<0||state.stage>=9?'disabled':''} aria-label="当前 Token">${Array.from({length:round.length},(_,i)=>`<option value="${i}"${i===focus?' selected':''}>${i} · ${showToken(state.ids[i])}</option>`).join('')||'<option>等待分词</option>'}</select></label><button type="button" class="icon-button" data-inspect-token aria-label="检查当前 Token" ${focus<0?'disabled':''}>⌖</button>`;
  byId('input-text').textContent=QUESTION;
}

function templateDetails(round) {
  return `<details class="lesson-details context-details"><summary>查看本轮完整模型输入</summary><pre>${escape(decode(state.ids.slice(0, round.length), true))}</pre></details>`;
}

function composeTrace(round,record) {
  const ids = (record?.ids??state.ids).slice(0, round.length);
  if (!round.logits) return { ids };
  const rows = (record?.rows??state.activations).slice(0, round.length);
  const gather = (records, keys) => Object.fromEntries(keys.map(key => [key, records.map(item => item[key])]));
  const rms = items => gather(items, ['rms', 'normalized', 'out']);
  const layers = Array.from({ length: LAYERS }, (_, index) => {
    const items = rows.map(row => row.layers[index]);
    return {
      ...gather(items, ['input', 'q', 'k', 'v', 'mixed', 'projected', 'residual', 'gate', 'up', 'activated', 'compressed', 'output']),
      rms1: rms(items.map(item => item.rms1)),
      rms2: rms(items.map(item => item.rms2)),
      weights: items.map(item => item.weights),
    };
  });
  const final = rms(rows.map(row => row.final));
  return { ids, layers, final, last: final.out.at(-1), logits: round.logits };
}

function renderNav() {
  if (!byId('stage-nav').children.length) {
    byId('stage-nav').innerHTML = navigationMarkup();
  }
  const current=navigationStage(state.stage),attentionActive=!inferenceActive()&&current.stage===4;
  byId('stage-nav').querySelectorAll('[data-inference-phase]').forEach(button=>{if(inferenceActive()&&button.dataset.inferencePhase===state.inferencePhase)button.setAttribute('aria-current','step');else button.removeAttribute('aria-current');});
  byId('stage-nav').querySelectorAll('[data-prefill-entry]').forEach(button=>{button.disabled=busy||!prefillRecord;button.setAttribute('aria-pressed',String(pilotActive()));});
  byId('stage-nav').querySelectorAll('[data-stage]').forEach(button => {
    const route=+button.dataset.stage,item=navigationStage(route),main=button.hasAttribute('data-nav-main');
    if(!inferenceActive()&&(main?item.stage===current.stage:route===state.stage))button.setAttribute('aria-current',main?'step':'page');
    else button.removeAttribute('aria-current');
    button.dataset.completed=String(Boolean(state.completedStages[item.stage]));
    const status=item.stage===current.stage?'当前阶段':state.completedStages[item.stage]?'已完成':'未完成';
    button.setAttribute('title',`${item.label} · ${status}`);
    button.setAttribute('aria-label',`${pad(item.number)} ${main?item.label:stages[route][0]+'（Attention 内的可选计算视图）'} · ${status}`);
  });
  byId('stage-nav').querySelectorAll('.attention-nav-pages').forEach(el=>el.hidden=!attentionActive);
  byId('stage-nav').querySelectorAll('[data-attention-page]').forEach(button=>{
    const page=+button.dataset.attentionPage,reached=state.attentionReached??1;
    button.disabled=page>reached;
    if(!inferenceActive()&&state.stage===4&&(state.lessonStep||1)===page)button.setAttribute('aria-current','page');else button.removeAttribute('aria-current');
    button.dataset.completed=String(Boolean(state.completedStages[4])||page<reached);
    button.querySelector('small').textContent=button.dataset.completed==='true'?'✓':'';
  });
  renderPrefillModuleNavigation();
  if(inferenceActive()){byId('step-count').textContent=`${INFERENCE_PHASES.findIndex(p=>p.id===state.inferencePhase)+1} / ${INFERENCE_PHASES.length} 主线`;return;}
  byId('step-count').textContent = `${pad(current.number)} / ${TEACHING_NAVIGATION.length}`;
  byId('previous').disabled = state.lessonStep === 0 || state.stage===4&&state.lessonStep===1;
  if(embeddingIntroStep(state.stage,state.lessonStep))byId('previous').disabled=true;
  if(state.stage===2&&state.lessonStep<=1)byId('previous').disabled=true;
  if(state.stage===7&&state.lessonStep<=1)byId('previous').disabled=!state.attentionPage;
  if(state.stage===8&&state.lessonStep<=1)byId('previous').disabled=false;
  if(state.stage===9&&state.lessonStep<=1)byId('previous').disabled=false;
  byId('next').disabled = busy && state.stage>0 || state.stage===11&&state.lessonStep>=stepNames().length;
}

function renderConsole() {
  const emitted = state.history.filter(round => round.chosen !== EOS && round.chosen !== END_OF_TEXT).length;
  byId('generation-count').textContent = `${emitted} 个 token`;
  const reply = (tokenizer && decode(state.history.map(round => round.chosen), !state.done)) ?? '';
  byId('decoded-reply').textContent = reply || (emitted ? '等待拼成完整字符' : '');
  byId('decoded-reply').hidden = emitted === 0;
  const html = state.history.length ? state.history.map((round, i) => `<button type="button" data-round="${i}" class="generated-token ${round.chosen === EOS || round.chosen === END_OF_TEXT ? 'eos' : ''} ${i === state.round ? 'is-selected' : ''}" aria-pressed="${i === state.round}" aria-label="第 ${i + 1} 轮，${showToken(round.chosen)}">${showToken(round.chosen)}</button>`).join('') : '<span class="placeholder">模型就绪后，点击「生成 1 Token」开始回答</span>';
  if (byId('generated').innerHTML !== html) byId('generated').innerHTML = html;
  byId('generate').disabled = state.done || busy || !state.logits;
  byId('run').disabled = generationRunning ? !generationContinue : state.done || busy || !state.logits;
  byId('run').textContent = generationRunning ? generationContinue ? '暂停生成' : '完成当前 Token…' : state.history.length && !state.done ? '继续生成' : '连续生成';
  byId('reset').disabled = busy || !tokenizer;
  byId('round').innerHTML = state.history.map((round, i) => `<option value="${i}">第 ${i + 1} 轮 · ${showToken(round.chosen)}</option>`).join('') + (state.done ? '' : `<option value="${state.history.length}">第 ${state.history.length + 1} 轮 · 待生成</option>`);
  byId('round').value = state.round;
  const { temperature, method, k, p, seed } = state.config;
  byId('method').value = method;
  byId('temperature').value = temperature;
  byId('temperature-value').textContent = temperature.toFixed(1);
  byId('method-settings').hidden = method === 'greedy' || method === 'sample';
  byId('combined-settings').hidden = method !== 'top-k-p';
  byId('combined-p').value = p;
  const threshold = byId('threshold');
  const withK = method === 'top-k' || method === 'top-k-p';
  const config = withK ? [1, 151665, 1, k] : [0.05, 1, 0.01, p];
  [threshold.min, threshold.max, threshold.step, threshold.value] = config;
  threshold.setAttribute('aria-label', withK ? '保留候选数 k' : '累计概率 p');
  byId('threshold-label').textContent = withK ? '保留候选数 k' : '累计概率 p';
  byId('threshold-value').textContent = withK ? k : p.toFixed(2);
  if (document.activeElement !== byId('seed')) byId('seed').value = seed;
  for (const id of ['method', 'temperature', 'threshold', 'seed', 'combined-p', 'round']) byId(id).disabled = busy;
  byId('replay-previous').disabled = busy || state.round <= 0;
  byId('replay-next').disabled = busy || state.round >= state.history.length - 1;
  byId('replay-play').disabled = busy || state.history.length < 2;
  byId('replay-play').textContent = playbackMode === 'history' ? '暂停回放' : '播放历史';
}

function renderTransport() {
  byId('lab').dataset.inference=String(inferenceActive());byId('lab').dataset.surface=state.surface;byId('lab').dataset.generation=String(generationActive());byId('lab').dataset.decodePilot=String(decodeActive());
  if(inferenceActive())return renderInferenceTransport();
  byId('lab').dataset.prefillPilot=String(pilotActive());
  const intro=embeddingIntroStep(state.stage,state.lessonStep),manual=[0,1,2,4,7,8,9,10,11].includes(state.stage),names=stepNames(),mode=manual?'lesson':state.transportMode??'lesson';
  byId('lab').dataset.attentionManual=String(state.stage===4);
  byId('lab').dataset.tokenizationManual=String(state.stage===0);
  byId('lab').dataset.embeddingIntro=String(intro);
  byId('lab').dataset.embeddingContinuation=String(state.stage===1&&!intro);
  byId('lab').dataset.rmsLesson=String(state.stage===2);
  byId('lab').dataset.ffnRmsLesson=String(state.stage===7);
  byId('lab').dataset.swigluLesson=String(state.stage===8);
  byId('lab').dataset.finalLesson=String(state.stage===9);
  byId('lab').dataset.probabilityLesson=String(state.stage===10);
  byId('lab').dataset.autoregressiveLesson=String(state.stage===11);
  document.querySelectorAll('.transport-mode-label,.transport-caption,[data-playback-toggle],[data-step-restart],[data-stage-restart]').forEach(el=>el.hidden=manual);
  byId('execution-controls').innerHTML=mode==='history'?`<div class="execution-progress"><span>${state.history.length?'生成记录':'还没有生成记录'}</span><progress max="${Math.max(1,state.history.length)}" value="${Math.min(state.history.length,state.round+1)}" aria-label="历史回放进度"></progress><small>${Math.min(state.history.length,state.round+1)}/${state.history.length}</small></div>`:`<div class="execution-progress"><span>${state.lessonStep===0?'准备开始':names[state.lessonStep-1]??'输出'}</span><progress max="${names.length}" value="${state.lessonStep}" aria-label="当前阶段计算进度"></progress><small>${state.lessonStep}/${names.length}</small><progress data-animation-progress max="1" value="${lessonMotion.state.progress}" aria-label="当前微步骤动画进度"></progress><small>${lessonMotion.state.status==='playing'?'演示中':lessonMotion.state.status==='paused'?'已暂停':'逐步教学'}</small></div>`;
  if(manual)byId('execution-controls').innerHTML=`<div class="execution-progress"><span>点击下一步继续</span><progress max="${names.length}" value="${state.lessonStep}" aria-label="Attention 教学进度"></progress><small>${state.lessonStep}/${names.length}</small></div>`;
  if(state.stage===0)byId('execution-controls').innerHTML=`<div class="execution-progress"><span>逐页学习 · 手动推进</span><progress max="6" value="${state.lessonStep}" aria-label="Tokenization 教学进度"></progress><small>${state.lessonStep}/6</small></div>`;
  if(state.stage===1)byId('execution-controls').innerHTML=`<div class="execution-progress"><span>${intro?'点击下一步继续':EMBEDDING_TITLES[embeddingPage(state.lessonStep)-1]}</span><progress max="4" value="${embeddingPage(state.lessonStep)}" aria-label="Embedding 教学进度"></progress><small>${embeddingPage(state.lessonStep)}/4</small></div>`;
  if(state.stage===2)byId('execution-controls').innerHTML=`<div class="execution-progress"><span>点击下一步继续</span><progress max="3" value="${state.lessonStep}" aria-label="RMSNorm 教学进度"></progress><small>${state.lessonStep}/3</small></div>`;
  if(state.stage===7)byId('execution-controls').innerHTML=`<div class="execution-progress"><span>点击下一步继续</span><progress max="3" value="${state.lessonStep}" aria-label="FFN RMSNorm 教学进度"></progress><small>${state.lessonStep}/3</small></div>`;
  if(state.stage===8)byId('execution-controls').innerHTML=`<div class="execution-progress"><span>点击下一步继续</span><progress max="4" value="${state.lessonStep}" aria-label="SwiGLU FFN 教学进度"></progress><small>${state.lessonStep}/4</small></div>`;
  if(state.stage===11)byId('execution-controls').innerHTML=`<div class="execution-progress"><span>手动逐轮推进</span><progress max="4" value="${state.lessonStep}" aria-label="Autoregressive Generation 教学进度"></progress><small>${state.lessonStep}/4</small></div>`;
  if(state.stage===10)byId('execution-controls').innerHTML=`<div class="execution-progress"><span>点击下一步继续</span><progress max="4" value="${state.lessonStep}" aria-label="Probability & Sampling 教学进度"></progress><small>${state.lessonStep}/4</small></div>`;
  if(state.stage===9)byId('execution-controls').innerHTML=`<div class="execution-progress"><span>点击下一步继续</span><progress max="3" value="${state.lessonStep}" aria-label="Final RMSNorm 教学进度"></progress><small>${state.lessonStep}/3</small></div>`;
  byId('transport-mode').value=mode;
  byId('lab').dataset.inspector=state.inspectorOpen?'open':'closed';
  byId('lab').dataset.nav=state.navCollapsed?'collapsed':'expanded';
  byId('context-inspector').hidden=!state.inspectorOpen;
  const plan=currentLessonPlan??currentPlan();
  byId('transport-explanation').innerHTML=mode==='history'?'回放已保存的真实生成记录，不修改缓存。':`<p><b>正在发生</b>${escape(plan.action)}</p><p><b>为什么</b>${escape(plan.why)}</p><p><b>得到了什么</b>${escape(currentLessonData?.detail??(currentLessonData?.actual!==undefined?`${plan.result} 当前真实输出 [${currentLessonData.row},${currentLessonData.col}]=${num(currentLessonData.actual,6)}。`:plan.result))}</p>`;

  document.querySelectorAll('[data-transport-group]').forEach(el=>el.hidden=el.dataset.transportGroup!==mode);
  document.querySelectorAll('[data-playback-toggle]').forEach(el=>{el.textContent=playbackMode==='lesson'||lessonMotion.state.status==='playing'?'暂停':lessonPaused||lessonMotion.state.status==='paused'?'继续':'播放';el.disabled=(busy&&state.stage>0&&playbackMode!=='lesson')||!tokenizer;});
  document.querySelectorAll('[data-inspector-toggle]').forEach(el=>el.setAttribute('aria-expanded',String(state.inspectorOpen)));
  document.querySelectorAll('[data-nav-toggle]').forEach(el=>{el.setAttribute('aria-expanded',String(!state.navCollapsed));el.setAttribute('aria-label',state.navCollapsed?'展开阶段导航':'收起阶段导航');});
}

function savePrefillSelection(){
  const v=activeLayerView();
  if(v&&v.module==='attention'&&v.open&&attentionLesson.active){Object.assign(v,attentionLesson.snapshot());}
}
function enterInference(phase){
 if(!INFERENCE_PHASES.some(p=>p.id===phase)||busy||phase!=='input'&&!prefillRecord)return;
 if(!inferenceActive()){
  const attention=attentionLesson.snapshot();if(state.stage===4&&attentionLesson.active){state.row=attention.row;state.head=attention.head;}
  state.courseBookmark={view:{stage:state.stage,layer:state.layer,row:state.row,head:state.head,round:state.round,lessonStep:state.lessonStep,inspectorOpen:state.inspectorOpen,inspectorTab:state.inspectorTab,selection:state.selection},attention};
 }
 savePrefillSelection();stopPlayback();generationContinue=false;attentionLesson.dispose();swigluLesson.dispose();matrixWorkbench.dispose();
 if(state.prefillPilot)state.prefillPilot.active=false;
 state.surface='inference';state.inferencePhase=phase;state.inspectorOpen=false;if(['first','decode','stop'].includes(phase))generationState();
 if(phase==='prefill'){
  const previous=state.prefillPilot;
  state.prefillPilot=previous?.recordId===prefillRecord.id?{...previous,active:true,open:false,module:null}:{active:true,open:false,layerMode:true,layer:0,step:'prompt',module:null,modules:{},flowPages:{},recordId:prefillRecord.id,row:questionLesson.tokens[0].position,head:0,page:1,dim:0,summary:'attention'};
 }
 render();
}
function enterPrefillPilot(){enterInference('prefill');}
function leaveInference(){
 savePrefillSelection();attentionLesson.dispose();swigluLesson.dispose();
 if(state.prefillPilot)state.prefillPilot.active=false;
 if(state.courseBookmark){Object.assign(state,state.courseBookmark.view);attentionLesson.restore(state.courseBookmark.attention);}
 state.surface='course';
}
function renderInferenceTransport(){
 const lab=byId('lab');lab.dataset.inference='true';lab.dataset.inferencePhase=state.inferencePhase;lab.dataset.prefillPilot=String(pilotActive());lab.dataset.prefillInput=String(pilotActive()&&['prompt','embedding'].includes(prefillStep(state.prefillPilot).id));
 for(const name of ['attentionManual','tokenizationManual','embeddingIntro','embeddingContinuation','rmsLesson','ffnRmsLesson','swigluLesson','finalLesson','probabilityLesson','autoregressiveLesson'])lab.dataset[name]='false';
 lab.dataset.inspector=state.inspectorOpen?'open':'closed';lab.dataset.nav=state.navCollapsed?'collapsed':'expanded';byId('context-inspector').hidden=!state.inspectorOpen;
 document.querySelectorAll('[data-nav-toggle]').forEach(el=>el.setAttribute('aria-expanded',String(!state.navCollapsed)));
 document.querySelectorAll('.transport-mode-label,.transport-caption,[data-playback-toggle],[data-step-restart],[data-stage-restart]').forEach(el=>el.hidden=true);
 if(generationActive())return renderGenerationTransport();
 const phase=state.inferencePhase,index=INFERENCE_PHASES.findIndex(p=>p.id===phase),v=state.prefillPilot,course=pilotActive()&&prefillCourse(),page=course?prefillPage():0;
 byId('previous').disabled=index===0&&!course;byId('next').disabled=index===INFERENCE_PHASES.length-1&&!course||phase==='input'&&!prefillRecord;
 byId('previous').textContent=course?'← '+(page===1?'返回 Prefill':'上一步'):'← '+(INFERENCE_PHASES[index-1]?.label??'输入准备');
 byId('next').textContent=course?(page===course.pages?'查看结束 · 返回 Prefill':'下一步 →'):'下一步：'+(INFERENCE_PHASES[index+1]?.label??'停止与完整回答')+' →';
 if(pilotActive()&&!v.module&&course){const i=PREFILL_FLOW.indexOf(prefillStep(v));byId('previous').textContent=page===1?'← '+(PREFILL_FLOW[i-1]?.label??'输入准备'):'← 上一步';byId('next').textContent=page===course.pages?'下一步：'+(PREFILL_FLOW[i+1]?.label??'第一个回答 Token')+' →':'下一步 →';}
 if(pilotActive()&&v.module==='attention-summary'){byId('previous').disabled=false;byId('previous').textContent='← 返回 Prefill';byId('next').textContent='展开 Attention 六步 →';}
 if(pilotActive()&&!v.module&&!course){const i=PREFILL_FLOW.indexOf(prefillStep(v));byId('previous').textContent=i?'← '+PREFILL_FLOW[i-1].label:'← 输入准备';byId('next').textContent=i<PREFILL_FLOW.length-1?'下一步：'+PREFILL_FLOW[i+1].label+' →':'下一步：第一个回答 Token →';}
 byId('execution-controls').innerHTML=journeyProgress(phase);
 renderPrefillModuleNavigation();
}
function renderInferenceStage(){
 renderTransport();
 if(pilotActive()&&prefillRecord)return renderPrefillPilotStage();
 if(generationActive())return renderGenerationStage();
 matrixWorkbench.dispose();attentionLesson.dispose();swigluLesson.dispose();finalLogitsLesson.dispose();autoregressiveLesson.dispose();
 const phase=state.inferencePhase;
 byId('stage-input-context').innerHTML=journeyBreadcrumb(phase);
 byId('stage-content').innerHTML=renderJourneyPage({phase,record:prefillRecord,lesson:questionLesson,question:QUESTION,config:tensorConfig,tokenById:label});
 byId('stage-content').dataset.lessonStage='inference-'+phase;byId('stage-content').dataset.lessonStep='';byId('stage-content').dataset.animationStatus='settled';
}
function generationState(){return state.generation??={firstPage:1,firstResult:false,index:Math.max(0,state.history.length-1),step:'input',pages:{cache:1,logits:1,sampling:1},views:{},module:null,modulePage:1,review:Math.max(0,state.history.length-1),arCursor:undefined,demo:{},draw:0};}
function decodeView(){const g=generationState();return g.views[g.index]??={active:true,row:state.history[g.index]?.length??prefillRecord?.ids.length??0,layer:0,head:0,key:0,dim:0,module:null,open:false,page:1,modules:{}};}
function activeLayerView(){return decodeActive()?decodeView():state.prefillPilot;}
function generationModule(){const g=generationState();if(g.module)return g.module;if(state.inferencePhase==='first')return g.firstPage<=3?'final':'probability';if(decodeActive()){if(decodeView().module)return decodeView().module;return {input:'embedding',cache:'cache',logits:'final',sampling:'probability'}[g.step]??'layer';}return 'stop';}
function generationPrediction(){const g=generationState(),i=state.inferencePhase==='stop'?g.review:state.inferencePhase==='first'?0:g.index+1,record=predictionRecord(state,prefillRecord,i),event=state.history[i];return {index:i,record,event,round:record?{length:record.ids.length,logits:record.logits,config:event?.config??state.config,random:event?.random,chosen:event?.chosen,cache:record.cache}:null};}
function generationData(){const g=generationState(),prediction=generationPrediction(),index=state.inferencePhase==='first'?0:state.inferencePhase==='stop'?g.review:g.index,record=state.inferencePhase==='decode'?decodeRecord(state,index):prediction.record??prefillRecord;return {phase:state.inferencePhase,state,g,index,event:state.history[index],record,config:tensorConfig,question:QUESTION,prompt:prefillRecord,promptLength:promptIds.length,tracked:state.prefillPilot?.row??questionLesson.tokens[0].position,tokenLabels:tokenizer.labels,decode,busy,prediction};}
function generationCourse(){const g=generationState(),m=generationModule();if(g.module)return m==='final'?FINAL_COURSE:m==='probability'?PROBABILITY_COURSE:AUTOREGRESSIVE_COURSE;if(decodeActive()&&LAYER_MODULES[decodeView().module])return LAYER_MODULES[decodeView().module];return null;}
function generationPage(){const g=generationState();if(g.module)return g.modulePage;if(decodeActive()&&LAYER_MODULES[decodeView().module])return prefillPage();if(state.inferencePhase==='first')return g.firstPage;return g.pages[g.step]??1;}
function generationSimulated(){const g=generationState(),p=generationPrediction();return Object.keys(g.demo).some(k=>g.demo[k]!==p.round?.config[k])||g.draw>0;}
function renderGenerationTransport(){
 renderPrefillModuleNavigation();
 const g=generationState(),m=generationModule(),course=generationCourse(),page=generationPage(),prev=byId('previous'),next=byId('next');prev.disabled=busy;next.disabled=busy||!prefillRecord;prev.textContent='← 上一步';next.textContent='下一步 →';
 if(course){const count=Array.isArray(course)?course.length:course.pages;prev.textContent=page===1?'← 返回当前流程':'← 上一步';next.textContent=page===count?'查看结束 · 返回流程':'下一步 →';}
 else if(state.inferencePhase==='first'){prev.textContent=g.firstPage===1?'← Prefill 完成':'← 上一步';if(g.firstPage===7){next.textContent=g.firstResult?(state.history[0]?.reason||state.done&&state.history.length===1?'查看停止与回答 →':'进入 Decode（不执行） →'):state.history[0]?'查看实际首 Token →':'确认采样 · 产生首 Token';if(!g.firstResult&&!state.history[0]&&generationSimulated())next.disabled=true;}}
 else if(decodeActive()){
  const event=state.history[g.index],record=decodeRecord(state,g.index);if(!record){next.textContent=event?.pending?'执行本轮 Decode · 1 Token':event?'查看停止与完整回答 →':'进入首 Token 教学 →';}
  else {const i=DECODE_STEPS.findIndex(s=>s.id===g.step);prev.textContent=g.step==='input'?'← 首 Token / 上一轮':'← 上一步';const count={cache:4,logits:3,sampling:4}[g.step]??1;next.textContent=page<count?'下一步 →':g.step==='sampling'?(state.history[g.index+1]?'查看已选择的下一 Token →':'确认采样 · 选择下一 Token'):('下一步：'+(DECODE_STEPS[i+1]?.label??'本轮结果')+' →');if(g.step==='sampling'&&!state.history[g.index+1]&&generationSimulated())next.disabled=true;}
 }
 else {prev.textContent='← 返回 Decode';next.textContent=state.done?'回答已结束':'手动继续生成步骤 →';next.disabled=busy||state.done;}
 if((m==='final'&&!finalLogitsLesson.ready&&page===2)||(m==='autoregressive'&&!autoregressiveLesson.ready))next.disabled=true;
 byId('execution-controls').innerHTML=journeyProgress(state.inferencePhase);
}
function sharedLayerOptions(record,v,lesson){const round={length:record.ids.length,logits:record.logits,cache:record.cache,config:state.config};return {workbench:true,stage:({rms:2,ffnRms:7,swiglu:8})[v.module]??4,depth:state.learningDepth,inspectorOpen:state.inspectorOpen,inspectorTab:state.inspectorTab,inspectorTool:state.inspectorTool,selection:state.selection,layerIndex:v.layer,row:v.row,head:v.head,rows:record.rows,norms,round,roundIndex:record.ids.length-promptIds.length,lesson,tokenById:showToken,modelConfig:tensorConfig,trace:composeTrace(round,record),explorer:{keyPosition:v.key},embeddedAttention:true,attentionSelection:{key:v.key,dim:v.dim}};}
function renderSharedLayerLesson(o,v,context,root){
 if(v.module==='attention'){const opts=sharedLayerOptions(o.record,v,o.lesson),plan=attentionPlan(v.page);attentionLesson.update(opts,tensorConfig,v.page);attentionLesson.prepare(plan).catch(error=>{root.innerHTML=`<p role="alert">真实记录读取未完成：${escape(error.message)}</p>`;});}
 else {attentionLesson.dispose();const local=prefillModuleState(),args={...context.options,lesson:o.lesson,question:QUESTION,page:local.page,dimension:local.dimension,feature:local.feature,output:local.output};if(v.module==='swiglu'){swigluLesson.update(args);root.innerHTML=swigluLesson.render();}else root.innerHTML=(v.module==='rms'?renderRmsNorm:renderFfnRmsNorm)(args);root.querySelector('article')?.classList.add('pl-embedded');}
}
function renderGenerationStage(){
 const root=byId('stage-content');if(!prefillRecord||!tensorConfig){root.innerHTML='<p role="status">等待本次真实推理记录。</p>';return;}
 const o=generationData(),g=o.g,m=generationModule(),prediction=o.prediction,page=generationPage(),record=o.record;matrixWorkbench.dispose();if(m!=='final')finalLogitsLesson.dispose();if(m!=='autoregressive')autoregressiveLesson.dispose();if(m!=='swiglu')swigluLesson.dispose();if(m!=='attention')attentionLesson.dispose();
 byId('stage-input-context').innerHTML=generationContext(o);byId('lab').dataset.layerView=decodeActive()?(decodeView().module??'layer'):'';
 if(state.inferencePhase==='stop'&&!g.module){root.innerHTML=renderStopSummary(o);}
 else if(state.inferencePhase==='first'&&g.firstPage===7&&g.firstResult&&state.history[0]){
  root.innerHTML=`<article class="gen-execution"><h2>首个实际 Token 已选出</h2>${selectedTokenMarkup(o,state.history[0],0)}<p>此次选择已保存，返回或重新查看不会再次采样。${isAppended(state,state.history[0])?'这个 Token 的 Decode 也已有真实记录，可以直接回看。':'进入 Decode 后，还需要你明确点击执行，才会把这个非停止 Token 交给模型。'}</p><button type="button" class="button" data-gen-show-sampling>返回原 Sampling 计算</button></article>`;
 }
 else if(decodeActive()&&!record&&!g.module){root.innerHTML=renderDecodeGate(o);}
 else if(m==='final'&&prediction.record){const r=prediction.record,tracked=o.tracked<r.ids.length?o.tracked:r.ids.length-1;finalLogitsLesson.update({lesson:questionLesson,trackedToken:{position:tracked,id:r.ids[tracked],label:label(r.ids[tracked])},rows:r.rows,ids:r.ids,logits:r.logits,config:tensorConfig,norms,tokenLabels:tokenizer.labels,question:QUESTION,scope:'prediction',page:g.module?g.modulePage:state.inferencePhase==='first'?g.firstPage:g.pages.logits,candidate:g.candidate});root.innerHTML=finalLogitsLesson.render();}
 else if(m==='probability'&&prediction.record){root.innerHTML=renderProbabilityLesson({page:g.module?g.modulePage:state.inferencePhase==='first'?g.firstPage-3:g.pages.sampling,question:QUESTION,ids:prediction.record.ids,logits:prediction.record.logits,round:prediction.round,roundIndex:prediction.index,tokenLabels:tokenizer.labels,demo:g.demo,draw:g.draw,candidate:g.candidate});}
 else if(m==='autoregressive'){
  const maxCursor=state.history.length-(pendingSelection(state)?1:0),cursor=Math.min(g.arCursor??maxCursor,maxCursor);autoregressiveLesson.update({page:g.modulePage,question:QUESTION,lesson:questionLesson,promptIds,ids:state.ids,rows:state.activations,logits:state.logits,history:pendingSelection(state)?state.history.slice(0,-1):state.history,cache:state.cacheReport,config:tensorConfig,realConfig:state.config,tokenLabels:tokenizer.labels,decode,cursor,layer:g.arLayer??0,kvHead:g.arHead??0,position:g.arPosition,done:state.done,busy});root.innerHTML=autoregressiveLesson.render();root.querySelectorAll('[data-ar-advance]').forEach(b=>b.textContent=cursor<maxCursor?'查看下一个真实检查点':'返回当前生成步骤 →');
 }
 else if(decodeActive()&&record){
  const v=decodeView(),lesson={...questionLesson,tokens:[{position:record.ids.length-1,id:record.ids.at(-1),label:label(record.ids.at(-1))}],scopeLabel:'本轮新增'},args={record,config:tensorConfig,norms,view:v,lesson,question:QUESTION,tokenById:label,renderCacheBrief:renderDecodeCacheBrief};v.row=record.ids.length-1;
  if(g.step==='layers'){
   byId('stage-input-context').insertAdjacentHTML('beforeend',`<div class="gen-layer-controls"><strong>新位置 ${v.row} · Query Head</strong><label>Layer <select data-pf-layer-select>${Array.from({length:tensorConfig.layers},(_,i)=>`<option value="${i}" ${i===v.layer?'selected':''}>${i+1} / ${tensorConfig.layers}</option>`).join('')}</select></label><label>Head <select data-pf-head>${Array.from({length:tensorConfig.heads},(_,h)=>`<option value="${h}" ${h===v.head?'selected':''}>Q${h+1} → KV${Math.floor(h/(tensorConfig.heads/tensorConfig.kvHeads))+1}</option>`).join('')}</select></label>${v.module?'<button type="button" class="button" data-pf-home>返回本轮 Layer</button>':''}<span>当前 Token 完整 ${tensorConfig.layers} 层均已计算；自主选层，不重跑。</span></div>`);
   if(v.module)renderSharedLayerLesson(args,v,getTransformerLayerContext({...args,position:v.row,layerIndex:v.layer}),root);else root.innerHTML=renderTransformerLayer(args);
  }else if(g.step==='cache'){
   byId('stage-input-context').insertAdjacentHTML('beforeend',`<div class="gen-layer-controls"><label>Layer <select data-pf-layer-select>${Array.from({length:tensorConfig.layers},(_,i)=>`<option value="${i}" ${i===v.layer?'selected':''}>${i+1}</option>`).join('')}</select></label><span>查询固定为新增 Position ${v.row}，Key 可选择历史位置。</span></div>`);root.innerHTML=renderKvLesson({...args,cacheAdapter:cacheRecord},g.pages.cache);if(g.pages.cache===3)root.querySelectorAll('[data-pf-token]').forEach(b=>b.disabled=true);
  }else if(g.step==='input'){root.innerHTML=renderEmbeddingIntro({lesson,selected:0,rows:record.rows,ids:record.ids,config:tensorConfig,question:QUESTION});root.querySelector('.ei-next').textContent='下一步：查看这个新 Token 的 Transformer Layer 计算，读取历史 K/V 并追加本轮 K/V。';}
 }
 else root.innerHTML='<p role="status">此处还没有对应的真实前向记录，请先明确执行当前 Decode。</p>';
 root.querySelector('article.embedding-intro')?.classList.add('gen-shared');root.dataset.lessonStage='inference-'+state.inferencePhase;root.dataset.lessonStep=String(page);root.dataset.animationStatus='settled';root.dataset.generationRound=String(o.index);renderGenerationTransport();
}
async function confirmGeneration(){
 if(busy||!prefillRecord)return;const g=generationState(),p=generationPrediction();if(!p.record||generationSimulated()&&!p.event)return;
 const existing=state.history[p.index];if(existing){if(state.inferencePhase==='first'){g.firstResult=true;renderStage();}else{g.index=p.index;g.step='input';g.module=null;decodeView().module=null;if(existing.reason??generationStop(existing.chosen,p.index+1))enterInference('stop');else renderStage();}return;}
 if(p.index!==state.history.length||state.done||pendingSelection(state))return;const r=generationFlow.select();if(!r)return;g.demo={};g.draw=0;g.review=state.history.length-1;
 if(r.reason){enterInference('stop');return;}if(state.inferencePhase==='first')g.firstResult=true;else{g.index=state.history.length-1;g.step='input';decodeView().module=null;}render();
}
async function executeGenerationDecode(){
 if(busy||!decodeActive())return;const g=generationState(),r=state.history[g.index];if(!r?.pending||r!==pendingSelection(state))return;busy=true;render();
 try{await generationFlow.decode();g.step='input';status('本轮 Decode 已完成：只处理 1 个新 Token，未重复 Prefill。');}catch(error){modelError(error);}finally{busy=false;render();}
}
function resumeGeneration(){const g=generationState(),r=pendingSelection(state);if(!state.history.length){enterInference('first');return;}g.index=state.history.length-1;g.step=r?'input':'sampling';g.module=null;decodeView().module=null;enterInference('decode');}
function navigateGeneration(direction){
 if(busy)return;const g=generationState(),course=generationCourse(),page=generationPage();
 if(course){const count=Array.isArray(course)?course.length:course.pages;if(direction<0&&page===1||direction>0&&page===count){if(g.module){g.module=null;renderStage();}else collapsePrefill();return;}if(g.module)g.modulePage+=direction;else if(decodeView().module==='attention')decodeView().page+=direction;else prefillModuleState().page+=direction;renderStage();return;}
 if(state.inferencePhase==='first'){
  if(g.firstResult){if(direction<0){g.firstResult=false;renderStage();}else {g.index=0;g.step='input';if(state.history[0]?.reason??generationStop(state.history[0]?.chosen,1))enterInference('stop');else enterInference('decode');}return;}
  if(direction<0&&g.firstPage===1){enterInference('prefill');return;}if(direction>0&&g.firstPage===7)return confirmGeneration();g.firstPage+=direction;renderStage();return;
 }
 if(decodeActive()){
  const record=decodeRecord(state,g.index),r=state.history[g.index];if(!record){if(direction>0){if(r?.pending)return executeGenerationDecode();enterInference(r?'stop':'first');}else enterInference('first');return;}
  const count={cache:4,logits:3,sampling:4}[g.step]??1;if(count>1&&page+direction>=1&&page+direction<=count){g.pages[g.step]+=direction;renderStage();return;}if(direction>0&&g.step==='sampling')return confirmGeneration();const i=DECODE_STEPS.findIndex(s=>s.id===g.step),step=DECODE_STEPS[i+direction];if(step){g.step=step.id;renderStage();}else enterInference('first');return;
 }
 if(direction<0)enterInference('decode');else resumeGeneration();
}

function prefillFlowState(step=prefillStep(state.prefillPilot).id){
 const v=state.prefillPilot;return (v.flowPages??={})[step]??={page:1,selected:0,charIndex:0,pair:0,vector:'Q'};
}
function prefillCourse(){const v=state.prefillPilot;if(v.module)return INPUT_COURSES[v.module]??LAYER_MODULES[v.module];return ({prompt:INPUT_COURSES.tokenization,embedding:INPUT_COURSES.embedding,cache:KV_COURSE,complete:COMPLETION_COURSE})[prefillStep(v).id];}
function prefillModuleState(){
 const v=activeLayerView();if(INPUT_COURSES[v.module])return prefillFlowState(INPUT_COURSES[v.module].step);
 return (v.modules??={})[v.module]??={page:1,dimension:0,feature:0,output:0};
}
function prefillPage(){const v=activeLayerView();return v.module==='attention'?v.page:v.module?prefillModuleState().page:prefillFlowState().page;}
function openPrefillModule(name){
 if(decodeActive()){if(name==='attention-summary'){name='attention';decodeView().page=5;}if(!LAYER_MODULES[name])return;savePrefillSelection();const g=generationState(),v=decodeView();g.returnStep=g.step;g.step='layers';g.module=null;v.module=name;v.open=true;renderStage();return;}
 if(!LAYER_MODULES[name]&&!INPUT_COURSES[name]&&name!=='attention-summary')return;
 savePrefillSelection();const v=state.prefillPilot;if(!v.module)v.returnStep=prefillStep(v).id;v.step=INPUT_COURSES[name]?.step??'layers';v.module=name;if(LAYER_MODULES[name]||name==='attention-summary')v.summary=name==='attention-summary'?'attention':name;v.open=name!=='attention-summary';renderStage();
}
function readPrefillRope(local){
 const v=state.prefillPilot,position=v.row,pair=local.pair??0,id=prefillRecord.id,key=`${id}:${position}:${pair}`;
 if(local.ropeKey===key)return;local.ropeKey=key;local.rope={pending:true};
 askWorker('inspectRope',[position,pair]).then(({rope})=>{if(local.ropeKey!==key)return;local.rope=rope;if(pilotActive()&&prefillRecord.id===id&&state.prefillPilot.row===position)renderStage();}).catch(error=>{if(local.ropeKey!==key)return;local.rope={error:error.message};if(pilotActive()&&prefillRecord.id===id)renderStage();});
}
function selectPrefillStep(id){
 if(!PREFILL_FLOW.some(s=>s.id===id))return;
 savePrefillSelection();attentionLesson.dispose();swigluLesson.dispose();
 const v=state.prefillPilot;v.step=id;v.open=false;v.module=null;v.returnStep=null;renderStage();
}
function renderPrefillModuleNavigation(){
 if(generationActive()){
  const names={0:'tokenization',1:'embedding',2:'rms',4:'attention',7:'ffnRms',8:'swiglu',9:'final',10:'probability',11:'autoregressive'},selected=generationModule();
  byId('stage-nav').querySelectorAll('[data-nav-main]').forEach(button=>{const name=names[+button.dataset.stage],current=name===selected;let tag=button.querySelector('.pflow-module-tag');if(!tag){tag=document.createElement('small');tag.className='pflow-module-tag';button.querySelector('.stage-name').append(tag);}tag.textContent=current?'正在查看 · 同次记录':decodeActive()&&['rms','attention','ffnRms','swiglu'].includes(name)?'本轮 Decode 中复用':['final','probability'].includes(name)?'本轮预测中复用':name==='autoregressive'?'真实生成记录回放':'原有独立课程';button.dataset.flowModuleCurrent=String(current);button.title=`${navigationStage(+button.dataset.stage).label} · ${tag.textContent}`;button.setAttribute('aria-label',button.title);});return;
 }
 const current=pilotActive()?state.prefillPilot:null,order=['rms','attention','ffnRms','swiglu'],selected=current?.summary??'attention',index=order.indexOf(selected),inLayer=current&&prefillStep(current).id==='layers';
 const names={0:'tokenization',1:'embedding',2:'rms',4:'attention',7:'ffnRms',8:'swiglu'};
 byId('stage-nav').querySelectorAll('[data-nav-main]').forEach(button=>{
  const stage=+button.dataset.stage,name=names[stage];
  let tag=button.querySelector('.pflow-module-tag');if(!tag){tag=document.createElement('small');tag.className='pflow-module-tag';button.querySelector('.stage-name').append(tag);}
  const status=stage<2?(stage===0?'Prompt 内复用 · 六页':'Prefill 内复用 · 四页'):name?(inLayer?(name===selected?'正在查看 · Prefill':order.indexOf(name)<index?'本层前序 · Prefill':'本层后续 · Prefill'):'Prefill / Decode 复用'):stage<2?'输入准备':stage<11?'下一阶段 · 第一个回答 Token':'Decode 阶段复用';
  tag.textContent=status;button.dataset.flowModuleCurrent=String(Boolean(current&&(inLayer&&name===selected||current.module===name||!current.module&&(current.step==='prompt'&&stage===0||current.step==='embedding'&&stage===1))));
  if(inferenceActive()){button.title=`${navigationStage(stage).label} · ${status}${current&&name?' · 展开当前 Token / Layer 的计算':' · 独立学习'}`;button.setAttribute('aria-label',button.title);}
 });
 const title=byId('stage-nav').querySelector('.independent-navigation h2');if(title)title.innerHTML=inferenceActive()?'计算模块 <small>本流程中复用 · 可独立学习</small>':'独立计算学习 <small>自由探索</small>';
}
function renderPrefillPilotStage(){
 if(renderingPrefill)return;
 renderingPrefill=true;
 try{
 const v=state.prefillPilot,page=prefillPage(),course=prefillCourse();
 renderTransport();matrixWorkbench.dispose();if(v.module!=='swiglu')swigluLesson.dispose();finalLogitsLesson.dispose();autoregressiveLesson.dispose();
 const o={record:prefillRecord,config:tensorConfig,norms,view:v,lesson:questionLesson,question:QUESTION,tokenById:label,modelName:byId('model-title').textContent,tokenization:tokenizationData};
 const context=getPrefillLayerContext({...o,position:v.row,layerIndex:v.layer});
 if(!context)throw new Error('当前 Layer 的真实记录尚未就绪');
 if(v.key===undefined){const m=prefillAttentionRecord(o);if(m)v.key=m.k;}
 const flow=v.open?(v.module==='attention'?PREFILL_STEP_FLOW[v.page-1]:course?.flow):null;
 byId('stage-input-context').innerHTML=renderPrefillFlowContext(o)+`<style>${PREFILL_LAYER_CSS}${PREFILL_FLOW_CSS}${PREFILL_INPUT_CSS}</style>`+(flow?`<div class="pf-step-flow"><span>来自：${escape(flow[0])}</span><b>→ ${escape(flow[1])} →</b><span>交给：${escape(flow[2])}</span><small>${course.title} ${page}/${course.pages}</small></div>`:'');
 const root=byId('stage-content');
 if(LAYER_MODULES[v.module])renderSharedLayerLesson(o,v,context,root);
 else {attentionLesson.dispose();if(['prompt','embedding'].includes(prefillStep(v).id)){const local=prefillFlowState();if(prefillStep(v).id==='embedding'&&page===4)readPrefillRope(local);root.innerHTML=renderPrefillInput(o,local,local.rope);}else if(!v.module)root.innerHTML=prefillStep(v).id==='layers'?renderPrefillLayer(o):renderPrefillFlowPage({...o,page});else if(v.module==='attention-summary')root.innerHTML=renderPrefillAttention(o);}
 root.dataset.lessonStage='inference-prefill';root.dataset.lessonStep=String(page);root.dataset.animationStatus='settled';root.dataset.animationProgress='1';
 byId('lab').dataset.prefillView=v.module??(prefillStep(v).id==='layers'?'layer':prefillStep(v).id);byId('lab').dataset.prefillLayer=String(v.layer);byId('lab').dataset.prefillStep=prefillStep(v).id;root.dataset.prefillCourse=course?.title??'';
 renderPrefillModuleNavigation();
 renderLearning();
 for(const row of root.querySelectorAll('.pf-weight-row,.pflow-token-strip')){const selected=row.querySelector('[aria-pressed=true]');if(selected)row.scrollLeft=Math.max(0,selected.offsetLeft-row.offsetLeft-row.clientWidth/2+selected.offsetWidth/2);}
 }finally{renderingPrefill=false;}
}
function collapsePrefill(){if(decodeActive()){savePrefillSelection();const g=generationState();decodeView().module=null;g.step=g.returnStep??'layers';g.returnStep=null;renderStage();return;}savePrefillSelection();const v=state.prefillPilot;v.open=false;v.module=null;v.step=v.returnStep??'layers';v.returnStep=null;renderStage();}

function stopPlayback({keepLesson=false}={}) {
  playbackEpoch++;lessonRevision++;
  if(playbackTimer!==undefined)clearTimeout(playbackTimer);
  playbackTimer=undefined;playbackMode=null;lessonPaused=false;pausedAuto=false;
  lessonMotion.cancel();matrixWorkbench.clearTeaching(!keepLesson);domLesson.clear();if(state.stage===4)attentionLesson.clear();
  if(!keepLesson){currentLessonPlan=null;currentLessonData=null;}
}
function startPlayback(mode='lesson') {
  if(inferenceActive())return;
  if(state.stage===11)return;
  if(state.stage===10)return;
  if(state.stage===9)return;
  if(state.stage===8)return;
  if(state.stage===7)return;
  if(state.stage===2)return; // Three independent RMSNorm pages advance only on explicit navigation.
  if(state.stage===1)return;
  if(embeddingIntroStep(state.stage,state.lessonStep))return;
  if(state.stage===0)return; // Tokenization pages and BPE merges advance only on user clicks.
  if(state.stage===4)return; // Attention is a manual lesson, including when invoked programmatically.
  if(mode==='lesson'&&(lessonMotion.state.status==='playing'||playbackMode==='lesson')){
    pausedAuto=playbackMode==='lesson';playbackEpoch++;clearTimeout(playbackTimer);playbackTimer=undefined;playbackMode=null;lessonPaused=true;lessonMotion.pause();renderTransport();return;
  }
  if(mode==='lesson'&&lessonPaused){
    lessonPaused=false;const auto=pausedAuto;pausedAuto=false;lessonMotion.resume();
    if(auto){playbackMode='lesson';const epoch=++playbackEpoch;motionDone.then(()=>{if(epoch===playbackEpoch&&playbackMode==='lesson')playbackTimer=setTimeout(()=>playbackTick('lesson',epoch),120);});}
    renderTransport();return;
  }
  if(playbackMode===mode){stopPlayback({keepLesson:true});renderTransport();renderConsole();return;}
  if(busy&&(mode!=='lesson'||state.stage>0))return;
  stopPlayback({keepLesson:true});playbackMode=mode;
  if(mode==='history'&&state.round>=state.history.length-1)selectRound(0,true);
  const epoch=playbackEpoch;renderTransport();renderConsole();playbackTimer=setTimeout(()=>playbackTick(mode,epoch),100);
}
async function playbackTick(mode,epoch){
  if(inferenceActive()){stopPlayback({keepLesson:true});renderTransport();return;}
  if(state.stage===11){stopPlayback({keepLesson:true});renderTransport();return;}
  if(state.stage===10){stopPlayback({keepLesson:true});renderTransport();return;}
  if(state.stage===9){stopPlayback({keepLesson:true});renderTransport();return;}
  if(state.stage===8){stopPlayback({keepLesson:true});renderTransport();return;}
  if(state.stage===7){stopPlayback({keepLesson:true});renderTransport();return;}
  if(state.stage===2){stopPlayback({keepLesson:true});renderTransport();return;}
  if(state.stage===1){stopPlayback({keepLesson:true});renderTransport();return;}
  if(embeddingIntroStep(state.stage,state.lessonStep)){stopPlayback({keepLesson:true});renderTransport();return;}
  if(state.stage===0){stopPlayback({keepLesson:true});renderTransport();return;}
  if(state.stage===4){stopPlayback({keepLesson:true});renderTransport();return;}
  if(epoch!==playbackEpoch||playbackMode!==mode)return;
  if(busy&&state.stage>0){stopPlayback();render();return;}
  if(mode==='history'){
    if(state.round>=state.history.length-1){stopPlayback();render();return;}
    selectRound(state.round+1,true);
  }else{
    if(state.lessonStep>=stepNames().length){playbackMode=null;renderTransport();return;}
    const done=await showLessonStep(state.lessonStep+1);if(!done)return;
  }
  if(epoch!==playbackEpoch||playbackMode!==mode)return;
  renderTransport();playbackTimer=setTimeout(()=>playbackTick(mode,epoch),mode==='history'?state.playbackDelay:120);
}

function preserveDetails(root, html) {
  const identity = `${state.stage}:${state.learningDepth}`;
  const opened = root.dataset.detailContext === identity ? new Set([...root.querySelectorAll('details[open]')].map(d=>d.querySelector('summary')?.textContent)) : new Set();
  root.innerHTML = html; root.dataset.detailContext = identity;
  root.querySelectorAll('details').forEach(d=>{if(opened.has(d.querySelector('summary')?.textContent))d.open=true;});
}

function decode(ids, streaming = false) {
  return tokenizer?.decode(ids, streaming) ?? '';
}

function readEmbeddingRope(){
  const position=questionLesson?.tokens[state.lessonToken]?.position,pair=state.embeddingPair??0,key=`${position}:${pair}`;
  if(!tensorConfig||!Number.isInteger(position)||embeddingRope?.key===key)return;
  const revision=++embeddingRopeRevision;embeddingRope={key,pending:true};
  askWorker('inspectRope',[position,pair]).then(result=>{
    if(revision!==embeddingRopeRevision)return;
    embeddingRope={key,...result.rope};
    if(state.stage===1&&state.lessonStep===6)renderStage();
  }).catch(error=>{
    if(revision!==embeddingRopeRevision)return;
    embeddingRope={key,error:`真实 RoPE 读取未完成：${error.message}`};
    if(state.stage===1&&state.lessonStep===6)renderStage();
  });
}

function renderStage() {
  if(inferenceActive())return renderInferenceStage();
  byId('previous').textContent='← 上一步';
  if(embeddingIntroStep(state.stage,state.lessonStep)){
    state.lessonStep=1;
    if(questionLesson){const index=questionLesson.tokens.findIndex(t=>t.position===state.row);state.lessonToken=index<0?state.lessonToken:index;state.row=questionLesson.tokens[state.lessonToken].position;}
  }
  if(state.stage===0&&state.lessonStep===0)state.lessonStep=1;
  if(state.stage===4&&state.lessonStep===0)state.lessonStep=1;
  if(state.stage===2){
    if(state.lessonStep===0)state.lessonStep=1;
    const index=questionLesson?.tokens.findIndex(t=>t.position===state.row)??-1;
    if(index>=0)state.lessonToken=index;
  }
  if(state.stage===7){if(state.lessonStep===0)state.lessonStep=state.ffnRmsPage??1;const i=questionLesson?.tokens.findIndex(t=>t.position===state.row)??-1;if(i>=0)state.lessonToken=i;}
  if(state.stage===8){if(state.lessonStep===0)state.lessonStep=state.swigluPage??1;const i=questionLesson?.tokens.findIndex(t=>t.position===state.row)??-1;if(i>=0)state.lessonToken=i;}
  if(state.stage===11&&state.lessonStep===0)state.lessonStep=state.autoregressivePage??1;
  if(state.stage===10&&state.lessonStep===0)state.lessonStep=state.probabilityPage??1;
  if(state.stage===9){if(state.lessonStep===0)state.lessonStep=state.finalPage??1;const i=questionLesson?.tokens.findIndex(t=>t.position===state.row)??-1;if(i>=0)state.lessonToken=i;}
  byId('stage-content').dataset.lessonStage=String(state.stage);byId('stage-content').dataset.lessonStep=String(state.lessonStep);
  if(lessonMotion.state.status==='idle')byId('stage-content').dataset.animationProgress='0';
  const round=selectedRound(),positions=visiblePositions(round.length);
  if((state.row<0||state.row>=round.length)&&positions.length)selectPosition(positions.at(-1));
  renderTransport();
  renderHeader(round);
  const [title,,description]=stages[state.stage];
  const navigation=navigationStage(state.stage);
  byId('stage-intro').innerHTML=`<div class="stage-overline"><span>STAGE ${pad(navigation.number)} / ${TEACHING_NAVIGATION.length}</span><span>${navigation.stage===4?'Attention':stageNames[state.stage]}</span></div><h1 id="stage-title">${title}</h1><p class="stage-description">${description}</p>`;
  byId('stage-input-context').innerHTML=inputContext(round);
  const withHead=state.stage>=3&&state.stage<=6||state.stage===11;
  byId('stage-tools').innerHTML=withHead?`<label class="head-select">Head <select data-head-select aria-label="查询头">${Array.from({length:HEADS},(_,h)=>`<option value="${h}"${h===state.head?' selected':''}>Q${h+1} → KV${Math.floor(h/7)+1}</option>`).join('')}</select></label>`:'';
  const opts=learningOptions();
  if(state.stage!==4)attentionLesson.dispose();
  if(state.stage!==8)swigluLesson.dispose();
  if(state.stage!==9)finalLogitsLesson.dispose();
  if(state.stage!==11)autoregressiveLesson.dispose();
  if(state.stage===0){
    matrixWorkbench.dispose();
    byId('stage-content').innerHTML=renderTokenization({data:tokenizationData,question:QUESTION,page:state.lessonStep,selected:state.lessonToken,charIndex:state.tokenizationChar??0});
  }
  else if(embeddingIntroStep(state.stage,state.lessonStep)){
    matrixWorkbench.dispose();
    byId('stage-content').innerHTML=renderEmbeddingIntro({lesson:questionLesson,selected:state.lessonToken,rows:state.activations,config:tensorConfig,ids:opts.trace.ids,question:QUESTION});
  }
  else if(state.stage===1){
    matrixWorkbench.dispose();
    if(state.lessonStep===6)readEmbeddingRope();
    byId('stage-content').innerHTML=renderEmbeddingContinuation({lesson:questionLesson,selected:state.lessonToken,rows:state.activations,config:tensorConfig,ids:opts.trace.ids,question:QUESTION,page:embeddingPage(state.lessonStep),layer:state.layer,head:state.head,pair:state.embeddingPair??0,vector:state.embeddingRopeVector??'Q',rope:embeddingRope});
  }
  else if(state.stage===2){
    matrixWorkbench.dispose();
    byId('stage-content').innerHTML=renderRmsNorm({lesson:questionLesson,selected:state.lessonToken,trackedToken:{id:opts.trace.ids[state.row],position:state.row,label:label(opts.trace.ids[state.row])},rows:state.activations,norms,config:tensorConfig,ids:opts.trace.ids,question:QUESTION,page:state.lessonStep,layer:state.layer,dimension:state.rmsDimension??0});
  }
  else if(state.stage===4){matrixWorkbench.dispose();byId('stage-tools').innerHTML='';attentionLesson.update(opts,tensorConfig,state.lessonStep);}
  else if(state.stage===7){
    matrixWorkbench.dispose();
    byId('stage-content').innerHTML=renderFfnRmsNorm({lesson:questionLesson,selected:state.lessonToken,trackedToken:{id:opts.trace.ids[state.row],position:state.row,label:label(opts.trace.ids[state.row])},rows:state.activations,norms,config:tensorConfig,ids:opts.trace.ids,question:QUESTION,page:state.lessonStep,layer:state.layer,dimension:state.ffnRmsDimension??0});
  }
  else if(state.stage===8){
    matrixWorkbench.dispose();
    swigluLesson.update({lesson:questionLesson,selected:state.lessonToken,trackedToken:{id:opts.trace.ids[state.row],position:state.row,label:label(opts.trace.ids[state.row])},rows:state.activations,config:tensorConfig,ids:opts.trace.ids,question:QUESTION,page:state.lessonStep,layer:state.layer,feature:state.swigluFeature??0,output:state.swigluOutput??0});
    byId('stage-content').innerHTML=swigluLesson.render();
  }
  else if(state.stage===11){
    matrixWorkbench.dispose();
    autoregressiveLesson.update({page:state.lessonStep,question:QUESTION,lesson:questionLesson,promptIds,ids:state.ids,rows:state.activations,logits:state.logits,history:pendingSelection(state)?state.history.slice(0,-1):state.history,cache:state.cacheReport,config:tensorConfig,realConfig:state.config,tokenLabels:tokenizer?.labels,decode,cursor:pendingSelection(state)?Math.min(state.autoregressiveCursor??state.history.length,state.history.length-1):state.autoregressiveCursor,layer:state.layer,kvHead:state.autoregressiveKvHead??0,position:state.autoregressivePosition,done:state.done,busy});
    byId('stage-content').innerHTML=autoregressiveLesson.render();
    if(pendingSelection(state)){const b=byId('stage-content').querySelector('[data-ar-advance]'),cursor=Math.min(state.autoregressiveCursor??state.history.length,state.history.length-1);if(b&&cursor===state.history.length-1)b.textContent='执行已选 Token 的 Decode · 1 Token';}
  }
  else if(state.stage===10){
    matrixWorkbench.dispose();
    const probabilityOptions={page:state.lessonStep,question:QUESTION,ids:opts.trace.ids,logits:opts.trace.logits,round,roundIndex:state.round,tokenLabels:tokenizer?.labels,demo:state.probabilityDemo,draw:state.probabilityDraw??0,candidate:state.probabilityCandidate};
    probabilityReady=Boolean(probabilityRecord(probabilityOptions));
    byId('stage-content').innerHTML=renderProbabilityLesson(probabilityOptions);
  }
  else if(state.stage===9){
    matrixWorkbench.dispose();
    finalLogitsLesson.update({lesson:questionLesson,selected:state.lessonToken,trackedToken:{id:opts.trace.ids[state.row],position:state.row,label:label(opts.trace.ids[state.row])},rows:state.activations,config:tensorConfig,ids:opts.trace.ids,logits:opts.trace.logits,norms,tokenLabels:tokenizer?.labels,question:QUESTION,page:state.lessonStep,scope:state.finalScope??'tracking',candidate:state.finalCandidate});
    byId('stage-content').innerHTML=finalLogitsLesson.render();
  }
  else if(matrixWorkbench.enabled(opts,tensorConfig))matrixWorkbench.update(opts,tensorConfig);
  else {
    matrixWorkbench.dispose();
    const scene=state.stage<2?renderLesson({workbench:true,stage:state.stage,step:state.stage===0?3:Math.min(state.lessonStep,3),question:QUESTION,lesson:questionLesson,selected:state.lessonToken,rows:state.activations,norms,loading:busy,escape}):renderWorkbenchVisual({...opts,step:state.lessonStep,route:LEARNING_CONTENT[state.stage].route});
    paintCalculation(scene);
  }
  if(state.stage!==0&&state.stage!==4&&state.lessonStep===0&&!matrixWorkbench.active){const initial=lessonStep(state.stage,0);domLesson.prepare(initial,opts);domLesson.paint(initial,1);}
  byId('scene-footnote').innerHTML=`<span class="visual-status">${round.logits?'● 真实前向记录':state.stage===0&&tokenizer?'● 真实分词结果':'○ 模型准备中'}</span><span>点击 Token、数值或运算节点检查详情</span>`;
  const finished=state.lessonStep===stepNames().length;
  if(state.stage===4){byId('stage-title').textContent='Attention';byId('stage-intro').querySelector('.stage-description').textContent='用「你叫什么名字」完成六个环节，按需自由探索。';}
  byId('next').textContent=finished?(state.stage===11?'学习完成':'下一阶段 →'):'下一步 →';
  if(state.stage===4&&finished){byId('next').textContent='进入 FFN →';byId('next').disabled=busy;}
  if(state.stage===4){byId('stage-content').dataset.animationStatus='settled';byId('stage-content').dataset.animationProgress='1';byId('previous').disabled=state.lessonStep<=1;}
  if(state.stage===2){
    byId('stage-content').dataset.animationStatus='settled';byId('stage-content').dataset.animationProgress='1';byId('previous').disabled=state.lessonStep<=1;
    if(finished)byId('next').textContent='进入 Attention →';
  }
  if(state.stage===7){byId('stage-content').dataset.animationStatus='settled';byId('stage-content').dataset.animationProgress='1';byId('previous').disabled=state.lessonStep<=1&&!state.attentionPage;if(finished)byId('next').textContent='进入 SwiGLU FFN →';}
  if(state.stage===8){byId('stage-content').dataset.animationStatus='settled';byId('stage-content').dataset.animationProgress='1';byId('previous').disabled=false;byId('next').disabled=busy||!swigluLesson.ready;if(finished)byId('next').textContent='进入 Final RMSNorm →';}
  if(state.stage===11){byId('stage-content').dataset.animationStatus='settled';byId('stage-content').dataset.animationProgress='1';byId('previous').disabled=false;byId('next').disabled=busy||!autoregressiveLesson.ready||Boolean(state.lessonStep===4&&state.autoregressiveFinished);if(finished){const cursor=state.autoregressiveCursor??state.history.length;byId('next').textContent=state.autoregressiveFinished?'学习完成 ✓':cursor<state.history.length?'下一轮（回放） →':state.done?'完成本节 ✓':'下一轮（真实生成） →';}}
  if(state.stage===10){byId('stage-content').dataset.animationStatus='settled';byId('stage-content').dataset.animationProgress='1';byId('previous').disabled=false;byId('next').disabled=busy||!probabilityReady;if(finished)byId('next').textContent='进入 Autoregressive Generation →';}
  if(state.stage===9){byId('stage-content').dataset.animationStatus='settled';byId('stage-content').dataset.animationProgress='1';byId('previous').disabled=false;byId('next').disabled=busy||!finalLogitsLesson.ready;if(finished)byId('next').textContent='进入 Probability & Sampling →';}
  if(state.stage===0){
    byId('stage-content').dataset.animationStatus='settled';byId('stage-content').dataset.animationProgress='1';
    byId('previous').disabled=state.lessonStep<=1;
    byId('next').disabled=!tokenizer;
    if(finished)byId('next').textContent='进入 Embedding →';
  }
  if(embeddingIntroStep(state.stage,state.lessonStep)){
    byId('stage-content').dataset.animationStatus='settled';byId('stage-content').dataset.animationProgress='1';byId('previous').disabled=true;
  }
  if(state.stage===1&&state.lessonStep>=4){
    byId('stage-content').dataset.animationStatus='settled';byId('stage-content').dataset.animationProgress='1';
    if(state.lessonStep===6){byId('next').textContent='进入 RMSNorm →';byId('next').disabled=busy||!embeddingRope||embeddingRope.pending||Boolean(embeddingRope.error);}
  }
  renderLearning();
}

function learningOptions() {
  if(layerActive()&&prefillRecord){const v=activeLayerView(),record=decodeActive()?decodeRecord(state,generationState().index):prefillRecord;if(record){const lesson=decodeActive()?{...questionLesson,tokens:[{position:record.ids.length-1,id:record.ids.at(-1),label:label(record.ids.at(-1))}]}:questionLesson;return sharedLayerOptions(record,v,lesson);}}
  const round = selectedRound();
  return { workbench: true, inspectorOpen: state.inspectorOpen, inspectorTab: state.inspectorTab, inspectorTool: state.inspectorTool, selection: state.selection, inputHTML: templateDetails(round), stage: state.stage, depth: state.learningDepth, derivationStep: state.derivations[state.stage] ?? 0,
    symbol: state.symbols[state.stage], tensorScope: state.tensorScope, tensorComponent: state.tensorComponent,
    projectionComponent: state.projectionComponent, projectionInspection: state.projectionInspection, embeddingId: state.embeddingId, embeddingInspection: state.embeddingInspection,
    projectionName: state.projectionName, explorer: state.explorer, linearInspection: state.linearInspection,
    tensorBaseline: state.tensorBaseline, tensorRowStart: state.tensorRowStart, cacheReport: state.cacheReport, cacheInspection: state.cacheInspection, history: state.history, savedRuns,
    lab: state.experiments[state.stage] ?? {}, quizAnswer: state.quizAnswers[state.stage],
    layerIndex: state.layer, row: state.row, head: state.head, rows: state.activations, norms, round,
    roundIndex: state.round, lesson: questionLesson, tokenById: showToken, modelConfig:tensorConfig,
    trace: round.logits ? composeTrace(round) : { ids: state.ids.slice(0, round.length) },
  };
}
function renderLearning() {
  const attentionContext=attentionLesson.active&&(layerActive()&&activeLayerView()?.module==='attention'||!inferenceActive()&&state.stage===4);
  const view=renderLearningPanel(attentionContext?attentionLesson.context(learningOptions()):learningOptions());
  if((state.selection?.kind==='matrix'||!state.selection&&matrixWorkbench.active)&&state.inspectorTab==='details'){
    const detail=matrixWorkbench.inspector();
    if(detail){view.title=detail.title;view.panel=detail.body;}
  }
  if(attentionContext&&['details','math'].includes(state.inspectorTab)){const detail=attentionLesson.inspector(state.inspectorTab);if(detail){view.title=detail.title;view.panel=detail.body;}}
  if(state.selection?.kind==='cache-matrix'&&state.inspectorTab==='details'&&domLesson.detail){view.title=domLesson.detail.title;view.panel=domLesson.detail.body;}
  byId('learning-controls').innerHTML=view.controls;
  byId('inspector-title').textContent=view.title??'当前对象';
  byId('learning-panel').hidden=state.inspectorTab==='sampling';
  byId('sampling-controls').hidden=state.inspectorTab!=='sampling';
  if(state.inspectorOpen)preserveDetails(byId('learning-panel'),view.panel);
  document.querySelectorAll('[data-inspector-tab]').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.inspectorTab===state.inspectorTab)));
  byId('stage-content').hidden=false;
  renderTransport();

}

// Teaching reads the same forward records as the contextual inspector.
function paintCalculation(html) {
  // Reuse the existing numerical views. Step timing stays in the transport;
  // the main surface no longer nests a second, identical process graph.
  if(plainSceneHTML===html&&byId('stage-content').querySelector('.workbench-visual'))return;
  plainSceneHTML=html;preserveDetails(byId('stage-content'),html);
}

function render() {
  document.documentElement?.classList.toggle('static-inference',state.reducedMotion);
  renderNav();
  renderConsole();
  renderStage();
}


function go(stage, scroll = false) {
  if(inferenceActive())leaveInference();
  if(state.stage===11)state.autoregressivePage=state.lessonStep||1;
  if(stage===11)generationContinue=false;
  if(state.stage===10)state.probabilityPage=state.lessonStep||1;
  if(state.stage===9)state.finalPage=state.lessonStep||1;
  if(state.stage===8)state.swigluPage=state.lessonStep||1;
  if(state.stage===7)state.ffnRmsPage=state.lessonStep||1;
  if(state.stage===4){
    state.attentionPage=state.lessonStep||1;
    if(attentionLesson.active){const context=attentionLesson.context({});state.row=context.row;state.head=context.head;}
  }
  stopPlayback();
  if (stage !== state.stage) {state.lessonStep = 0;state.selection=null;state.inspectorTab='details';state.inspectorOpen=false;}
  state.stage = stage;
  if(stage===4)state.lessonStep=state.attentionPage??1;
  if (usesIntroLesson() && questionLesson && !visiblePositions().includes(state.row)) state.row = questionLesson.tokens[state.lessonToken].position;
  render();
  if (scroll && matchMedia('(max-width: 570px)').matches) byId('stage-intro').scrollIntoView({ block: 'start' });
}

function setLayer(layer) {
  if(state.stage!==4)state.lessonStep = 0;
  state.layer = layer;
  if (usesIntroLesson() && questionLesson && !visiblePositions().includes(state.row)) state.row = questionLesson.tokens[state.lessonToken].position;
}

async function showLessonStep(step,{replay=false}={}) {
  if(busy&&state.stage>0||step<0||step>stepNames().length||!replay&&step>state.lessonStep+1)return false;
  if(state.stage===2){
    if(step<1)return false;
    stopPlayback({keepLesson:true});state.lessonStep=step;currentLessonPlan=null;
    if(step===3)state.completedStages[2]=true;
    renderNav();renderStage();return true;
  }
  if(state.stage===7){if(step<1)return false;stopPlayback({keepLesson:true});state.lessonStep=step;state.ffnRmsPage=step;currentLessonPlan=null;if(step===3)state.completedStages[7]=true;renderNav();renderStage();return true;}
  if(state.stage===8){if(step<1)return false;stopPlayback({keepLesson:true});state.lessonStep=step;state.swigluPage=step;currentLessonPlan=null;if(step===4)state.completedStages[8]=true;renderNav();renderStage();return true;}
  if(state.stage===11){if(step<1)return false;stopPlayback({keepLesson:true});state.lessonStep=step;state.autoregressivePage=step;currentLessonPlan=null;renderNav();renderStage();return true;}
  if(state.stage===10){if(step<1)return false;stopPlayback({keepLesson:true});state.lessonStep=step;state.probabilityPage=step;currentLessonPlan=null;if(step===4)state.completedStages[10]=true;renderNav();renderStage();return true;}
  if(state.stage===9){if(step<1)return false;stopPlayback({keepLesson:true});state.lessonStep=step;state.finalPage=step;currentLessonPlan=null;if(step===3)state.completedStages[9]=true;renderNav();renderStage();return true;}
  if(embeddingIntroStep(state.stage,step)){
    stopPlayback({keepLesson:true});state.lessonStep=1;currentLessonPlan=lessonStep(1,1);renderNav();renderStage();return true;
  }
  if(state.stage===1){
    stopPlayback({keepLesson:true});state.lessonStep=step;currentLessonPlan=null;
    if(step===6)state.completedStages[1]=true;
    renderNav();renderStage();return true;
  }
  if(state.stage===0){
    if(step<1)return false;
    stopPlayback({keepLesson:true});state.lessonStep=step;currentLessonPlan=currentPlan();
    if(step===6)state.completedStages[0]=true;
    renderNav();renderStage();return true;
  }
  const revision=++lessonRevision;lessonMotion.cancel();matrixWorkbench.clearTeaching(false);domLesson.clear();lessonPaused=false;
  state.lessonStep=step;currentLessonPlan=currentPlan();currentLessonData=null;
  const plan=currentLessonPlan;renderNav();renderStage();byId('stage-content').dataset.animationStatus='preparing';
  try{
    const opts=learningOptions();
    if(state.stage>0&&state.stage<10&&!(state.stage===4?attentionLesson.active:matrixWorkbench.active))throw new Error('当前矩阵的真实前向记录尚未就绪');
    const data=state.stage===4?await attentionLesson.prepare(plan):matrixWorkbench.active?await matrixWorkbench.prepareTeaching(plan):domLesson.prepare(plan,opts);
    if(revision!==lessonRevision||state.stage!==plan.stage)return false;
    currentLessonData=data;renderTransport();
    if(state.stage===4){
      // No timeline, timer, automatic phase changes, or automatic navigation for Attention.
      const surface=byId('stage-content');surface.dataset.animationStatus='settled';surface.dataset.animationProgress='1';
      state.attentionPage=step;state.attentionReached=Math.max(state.attentionReached??1,step);
      if(step===stepNames().length){state.completedStages[4]=true;renderNav();}
      else renderNav();
      motionDone=Promise.resolve('settled');return true;
    }
    const context=`${state.stage}:${state.layer}:${state.head}:${state.row}:${state.round}`;
    const reduced=state.reducedMotion||matchMedia('(prefers-reduced-motion: reduce)').matches;
    motionDone=lessonMotion.start({stage:state.stage,step,context,selection:{row:state.row,head:state.head,layer:state.layer,matrix:matrixWorkbench.ui?.focused,element:matrixWorkbench.ui&&[matrixWorkbench.ui.row,matrixWorkbench.ui.col]},duration:Math.max(600,Math.min(3000,state.playbackDelay*.9)),reduced,
      onFrame(p){
        if(revision!==lessonRevision)return;
        if(state.stage===4)attentionLesson.paint(plan,p);else if(matrixWorkbench.active)matrixWorkbench.paintTeaching(plan,p);else domLesson.paint(plan,p);
        byId('stage-content').dataset.animationProgress=String(p);byId('stage-content').dataset.lessonStep=String(step);byId('stage-content').dataset.lessonStage=String(state.stage);
        const progress=document.querySelector?.('[data-animation-progress]');if(progress)progress.value=p;
      },
      onFinish(){if(revision===lessonRevision&&step===stepNames().length){state.completedStages[state.stage]=true;renderNav();}renderTransport();},
      onError(error){if(revision===lessonRevision){currentLessonData={detail:`动画读取未完成：${error.message}。可重播本步或重新选择对象重试。`};renderTransport();}}
    });
    return await motionDone==='settled';
  }catch(error){
    if(revision===lessonRevision){byId('stage-content').dataset.animationStatus='error';currentLessonData={detail:`真实数据读取未完成：${error.message}。未使用模拟数值补齐，可重播本步重试。`};renderTransport();}
    return false;
  }
}
function navigate(direction){
  if(inferenceActive()){
   if(generationActive())return navigateGeneration(direction);
   if(pilotActive()){
    const v=state.prefillPilot,course=prefillCourse(),page=prefillPage();
    if(v.module==='attention-summary'){if(direction<0)collapsePrefill();else openPrefillModule('attention');return;}
    if(course){if(direction<0&&page===1||direction>0&&page===course.pages){if(v.module){collapsePrefill();return;}const next=PREFILL_FLOW[PREFILL_FLOW.indexOf(prefillStep(v))+direction];if(next)selectPrefillStep(next.id);else enterInference(direction>0?'first':'input');return;}savePrefillSelection();if(v.module==='attention')v.page=page+direction;else if(v.module)prefillModuleState().page=page+direction;else prefillFlowState().page=page+direction;renderStage();return;}
    const step=PREFILL_FLOW[PREFILL_FLOW.indexOf(prefillStep(v))+direction];if(step){selectPrefillStep(step.id);return;}
   }
   const index=INFERENCE_PHASES.findIndex(p=>p.id===state.inferencePhase),next=INFERENCE_PHASES[index+direction];if(next)enterInference(next.id);return;
  }
  if(busy&&state.stage>0)return;
  if(embeddingIntroStep(state.stage,state.lessonStep)){
    if(direction>0){
      state.transportMode='lesson';
      if(matrixWorkbench.o?.stage===1&&matrixWorkbench.ui)matrixWorkbench.ui.embeddingId=questionLesson.tokens[state.lessonToken].id;
      return showLessonStep(4,{replay:true});
    }
    return;
  }
  if(state.stage===1&&state.lessonStep===4&&direction<0)return showLessonStep(1,{replay:true});
  if(state.stage===0){
    if(!tokenizer)return;
    if(state.lessonStep===6&&direction>0){state.row=questionLesson.tokens[state.lessonToken].position;go(1);return;}
    if(state.lessonStep>1||direction>0)return showLessonStep(state.lessonStep+direction);
    return;
  }
  if(playbackMode){playbackEpoch++;clearTimeout(playbackTimer);playbackMode=null;}
  if(state.stage===11&&direction<0&&state.lessonStep<=1){go(10);return;}
  if(state.stage===11&&direction>0&&state.lessonStep===4){const cursor=state.autoregressiveCursor??state.history.length;if(state.done&&cursor===state.history.length){state.autoregressiveFinished=true;state.completedStages[11]=true;render();return;}return advanceAutoregressive();}
  if(state.stage===10&&direction<0&&state.lessonStep<=1){go(9);return;}
  if(state.stage===9&&direction<0&&state.lessonStep<=1){go(8);return;}
  if(state.stage===8&&direction<0&&state.lessonStep<=1){go(7);return;}
  if(state.stage===7&&direction<0&&state.lessonStep<=1&&state.attentionPage){go(4);return;}
  if(state.stage===4&&direction>0&&state.lessonStep===stepNames().length){
    // The final Attention page already includes aggregation, output projection and residual.
    const context=attentionLesson.context({});state.row=context.row;state.head=context.head;
    go(7);return; // Enter the existing FFN RMSNorm stage only on the user's click.
  }
  if(state.stage===2&&direction>0&&state.lessonStep===stepNames().length){go(4);return;}
  if(direction>0&&state.lessonStep===stepNames().length&&state.stage<11){go(state.stage+1);return;}
  if(state.stage===4&&direction<0&&state.lessonStep<=1)return;
  if(state.stage===2&&direction<0&&state.lessonStep<=1)return;
  if(state.stage===7&&direction<0&&state.lessonStep<=1)return;
  return showLessonStep(state.lessonStep+direction);
}

async function advanceAutoregressive(){
  if(state.stage!==11||busy||!autoregressiveLesson.ready)return;
  const cursor=state.autoregressiveCursor??state.history.length;
  if(pendingSelection(state)&&cursor>=state.history.length-1){await generate(false);state.autoregressiveCursor=state.history.length;}
  else if(cursor<state.history.length)state.autoregressiveCursor=cursor+1;
  else if(!state.done){await generate(false);if(state.stage!==11)return;state.autoregressiveCursor=state.history.length;}
  state.round=Math.min(state.autoregressiveCursor??state.history.length,state.done?Math.max(0,state.history.length-1):state.history.length);
  state.autoregressiveFinished=false;render();
}
function reviewAutoregressive(cursor){
  if(busy)return;state.autoregressiveCursor=Math.max(0,Math.min(state.history.length,cursor));state.round=Math.min(state.autoregressiveCursor,state.done?Math.max(0,state.history.length-1):state.history.length);state.autoregressiveFinished=false;render();
}

function selectRound(index, fromPlayback = false) {
  if (!fromPlayback) stopPlayback();
  if (busy) return;
  state.round = Math.max(0,Math.min(Number.isInteger(index)?index:0, state.done ? Math.max(0,state.history.length-1) : state.history.length));
  const chosen=selectedRound().chosen;
  state.selection=chosen===undefined?null:{kind:'candidate',id:chosen};
  state.lessonStep = 0;
  render();
}

async function emitToken() {
  if (state.done) return;
  const config = { ...state.config };
  const random = randomAt(config.seed, state.history.length);
  const rows = rankedFor(state.logits, config);
  const chosen = choose(rows, random);
  const done = chosen === EOS || chosen === END_OF_TEXT || state.history.length + 1 >= MAX_NEW;
  const result = done ? null : await askWorker('append', [chosen]);
  state.history.push({ length: state.ids.length, logits: state.logits, config, chosen, random, cache: state.cacheReport });
  state.round = state.history.length - 1;
  state.done = done;
  if (result) {
    state.ids.push(chosen);
    state.activations.push(...result.rows);
    state.logits = result.logits;
    state.cacheReport = result.cache ?? null;
  }
}

function applySetting(key, value) {
  if (busy) return;
  stopPlayback();
  state.config[key] = value;
  delete state.explorer.sampling;

  if (!state.done && state.round !== state.history.length) {
    state.round = state.history.length;
  }
  render();
}

function restoreFocus(button) {
  const key = Object.keys(button.dataset)[0];
  [...document.querySelectorAll('button')].find(item => item.dataset[key] === button.dataset[key])?.focus({ preventScroll: true });
}

function openInspector(tab='details',selection=state.selection){
  state.inspectorOpen=true;state.inspectorTab=tab;state.selection=selection;
  renderLearning();renderTransport();
}

document.addEventListener('click', event => {
  if(generationActive()){
    const g=generationState(),b=event.target.closest('button'),d=b?.dataset??{};
    if(d.genExecute!==undefined){executeGenerationDecode();return;}
    if(d.genStep!==undefined&&decodeActive()){savePrefillSelection();decodeView().module=null;g.module=null;g.step=d.genStep;renderStage();return;}
    if(d.genClose!==undefined){g.module=null;renderStage();return;}
    if(d.genOpen!==undefined){g.module=d.genOpen;g.modulePage=1;renderStage();return;}
    if(d.genShowSampling!==undefined){g.firstResult=false;renderStage();return;}
    if(d.genResume!==undefined){resumeGeneration();return;}
    if(d.genEvent!==undefined){g.review=Number(d.genEvent);renderStage();return;}
    if(d.genReviewCourse!==undefined){g.module=d.genReviewCourse;g.modulePage=1;renderStage();return;}
    if(d.genReviewDecode!==undefined){g.index=g.review;g.step='layers';g.module=null;decodeView().module=null;enterInference('decode');return;}
    if(generationModule()==='autoregressive'&&(d.arAdvance!==undefined||d.arBack!==undefined||d.arCheckpoint!==undefined)){const max=state.history.length-(pendingSelection(state)?1:0),cursor=Math.min(g.arCursor??max,max);if(d.arAdvance!==undefined&&cursor===max){resumeGeneration();return;}g.arCursor=d.arCheckpoint!==undefined?Number(d.arCheckpoint):Math.max(0,Math.min(max,cursor+(d.arAdvance!==undefined?1:-1)));g.arPosition=undefined;renderStage();return;}
    if(d.flCandidate!==undefined){g.candidate=Number(d.flCandidate);renderStage();return;}
    if(d.psCandidate!==undefined||d.psReset!==undefined||d.psDraw!==undefined){if(d.psReset!==undefined){g.demo={};g.draw=0;}else if(d.psDraw!==undefined)g.draw++;else g.candidate=Number(d.psCandidate);renderStage();return;}
    const course=event.target.closest('.independent-navigation button[data-nav-main]');if(course){const id=+course.dataset.stage,name=({2:'rms',4:'attention',7:'ffnRms',8:'swiglu'})[id];if(decodeActive()&&name){if(decodeRecord(state,g.index))openPrefillModule(name);else{g.step='layers';renderStage();}return;}if(id>=9){g.module=({9:'final',10:'probability',11:'autoregressive'})[id];g.modulePage=1;g.review=Math.max(0,state.history.length-1);renderStage();return;}}
  }
  const pfStepButton=event.target.closest('button[data-pf-step],button[data-pf-layer-start],button[data-pf-summary]');
  if(pfStepButton&&decodeActive()&&LAYER_MODULES[pfStepButton.dataset.pfSummary]){decodeView().summary=pfStepButton.dataset.pfSummary;renderStage();return;}
  if(pfStepButton&&pilotActive()){const d=pfStepButton.dataset,v=state.prefillPilot;if(d.pfStep!==undefined)selectPrefillStep(d.pfStep);else if(d.pfLayerStart!==undefined){v.layer=0;selectPrefillStep('layers');}else if(LAYER_MODULES[d.pfSummary]){v.summary=d.pfSummary;renderStage();}return;}
  const flowModule=event.target.closest('.independent-navigation button[data-nav-main]');
  if(flowModule&&pilotActive()){const name=({0:'tokenization',1:'embedding',2:'rms',4:'attention',7:'ffnRms',8:'swiglu'})[flowModule.dataset.stage];if(name){openPrefillModule(name);return;}}
  const courseLink=event.target.closest('button[data-open-course]');if(courseLink){go(Number(courseLink.dataset.openCourse));return;}
  const phaseButton=event.target.closest('button[data-inference-phase]');if(phaseButton){enterInference(phaseButton.dataset.inferencePhase);return;}
  const residual=event.target.closest('button[data-pl-residual]');if(residual&&layerActive()){const v=activeLayerView();savePrefillSelection();const name=residual.dataset.plResidual;if(name==='attention')v.page=Number(residual.dataset.plPage);else(v.modules.swiglu??={page:1,dimension:0,feature:0,output:0}).page=Number(residual.dataset.plPage);openPrefillModule(name);return;}
  const pfButton=event.target.closest('button[data-prefill-entry],button[data-pf-token],button[data-pf-key],button[data-pf-dimension-pick],button[data-pf-expand],button[data-pf-collapse],button[data-pf-home],button[data-pf-module],button[data-pf-layer]');
  if(pfButton){
    const d=pfButton.dataset;if(d.prefillEntry!==undefined){enterPrefillPilot();return;}
    if(layerActive()){
      const v=activeLayerView();
      if(d.pfCollapse!==undefined||d.pfHome!==undefined){collapsePrefill();return;}
      if(d.pfModule!==undefined){openPrefillModule(d.pfModule);return;}
      if(d.pfLayer!==undefined){savePrefillSelection();v.layer=Number(d.pfLayer);renderStage();return;}
      if(d.pfExpand!==undefined){openPrefillModule('attention');return;}
      if(d.pfToken!==undefined){savePrefillSelection();if(decodeActive())v.kvReadKey=Number(d.pfToken);else v.row=Number(d.pfToken);v.key=undefined;}
      if(d.pfKey!==undefined)v.key=Number(d.pfKey);
      if(d.pfDimensionPick!==undefined)v.dim=Number(d.pfDimensionPick);
      renderStage();return;
    }
  }
  if(layerActive()){
    const v=activeLayerView(),local=pilotActive()?prefillFlowState():{},tk=event.target.closest('button[data-tk-token],button[data-tk-id],button[data-tk-char]'),emb=event.target.closest('button[data-embedding-token],button[data-embedding-vector]'),cell=event.target.closest('button[data-kv-select-position]');
    if(cell){if(decodeActive())v.kvReadKey=Number(cell.dataset.kvSelectPosition);else v.row=Number(cell.dataset.kvSelectPosition);v.kvDim=Number(cell.dataset.kvSelectDim);renderStage();return;}
    if(tk&&pilotActive()&&prefillStep(v).id==='prompt'){if(tk.dataset.tkChar!==undefined)local.charIndex=Number(tk.dataset.tkChar);else{local.selected=Number(tk.dataset.tkToken??tk.dataset.tkId);v.row=questionLesson.tokens[local.selected].position;v.key=undefined;}renderStage();return;}
    if(emb&&decodeActive())return;
    if(emb&&prefillStep(v).id==='embedding'){if(emb.dataset.embeddingVector!==undefined)local.vector=emb.dataset.embeddingVector;else{const ctx=prefillEmbeddingContext({record:prefillRecord,lesson:questionLesson,view:v,tokenById:label});v.row=ctx.lesson.tokens[Number(emb.dataset.embeddingToken)].position;v.key=undefined;}renderStage();return;}
    const t=event.target.closest('[data-rms-dimension],button[data-rms-token],button[data-sg-feature],button[data-sg-output],button[data-sg-token]');
    if(t){const local=prefillModuleState(),d=t.dataset;if(d.rmsDimension!==undefined)local.dimension=Number(d.rmsDimension);if(d.sgFeature!==undefined)local.feature=Number(d.sgFeature);if(d.sgOutput!==undefined)local.output=Number(d.sgOutput);const token=d.rmsToken??d.sgToken;if(token!==undefined&&pilotActive()){v.row=questionLesson.tokens[+token].position;v.key=undefined;}renderStage();return;}
  }
  if(state.stage===11){const target=event.target.closest('button[data-ar-advance],button[data-ar-back],button[data-ar-checkpoint]');if(target){if(target.hasAttribute('data-ar-advance'))advanceAutoregressive();else reviewAutoregressive(target.hasAttribute('data-ar-back')?(state.autoregressiveCursor??state.history.length)-1:Number(target.dataset.arCheckpoint));return;}}
  if(state.stage===10){const target=event.target.closest('button[data-ps-candidate],button[data-ps-reset],button[data-ps-draw]');if(target){if(target.hasAttribute('data-ps-reset')){delete state.probabilityDemo;state.probabilityDraw=0;}else if(target.hasAttribute('data-ps-draw'))state.probabilityDraw=(state.probabilityDraw??0)+1;else state.probabilityCandidate=Number(target.dataset.psCandidate);renderStage();return;}}
  if(state.stage===9){const target=event.target.closest('button[data-fl-candidate],button[data-fl-token]');if(target){if(target.dataset.flToken!==undefined){selectPosition(questionLesson.tokens[+target.dataset.flToken].position);state.finalScope='tracking';}else state.finalCandidate=Number(target.dataset.flCandidate);renderStage();return;}}
  if(state.stage===8){const target=event.target.closest('button[data-sg-feature],button[data-sg-output],button[data-sg-token]');if(target){if(target.dataset.sgToken!==undefined)selectPosition(questionLesson.tokens[+target.dataset.sgToken].position);else if(target.dataset.sgFeature!==undefined)state.swigluFeature=Number(target.dataset.sgFeature);else state.swigluOutput=Number(target.dataset.sgOutput);renderStage();return;}}
  const ffnDim=state.stage===7&&event.target.closest('[data-rms-dimension]');if(ffnDim){state.ffnRmsDimension=Number(ffnDim.dataset.rmsDimension);renderStage();return;}
  const rmsDimension=state.stage===2&&event.target.closest('[data-rms-dimension]');
  if(rmsDimension){state.rmsDimension=Number(rmsDimension.dataset.rmsDimension);renderStage();return;}
  const button = event.target.closest('button');
  if (!button) return;
  const data = button.dataset;
  if(state.stage===1&&data.embeddingVector!==undefined){state.embeddingRopeVector=data.embeddingVector;renderStage();return;}
  if(state.stage===1&&data.embeddingToken!==undefined){
    selectPosition(questionLesson.tokens[+data.embeddingToken].position);renderStage();
    byId('stage-content').querySelector(`[data-embedding-token="${data.embeddingToken}"]`)?.focus({preventScroll:true});return;
  }
  if(state.stage===2&&data.rmsToken!==undefined){
    selectPosition(questionLesson.tokens[+data.rmsToken].position);renderStage();
    byId('stage-content').querySelector(`[data-rms-token="${data.rmsToken}"]`)?.focus({preventScroll:true});return;
  }
  if(state.stage===7&&data.rmsToken!==undefined){selectPosition(questionLesson.tokens[+data.rmsToken].position);renderStage();byId('stage-content').querySelector(`[data-rms-token="${data.rmsToken}"]`)?.focus({preventScroll:true});return;}
  if(data.attentionPage!==undefined){
    const page=+data.attentionPage;
    if(page<1||page>(state.attentionReached??1)||busy)return;
    if(state.stage!==4)go(4);
    showLessonStep(page,{replay:true});return;
  }
  if(state.stage===0&&(data.tkToken!==undefined||data.tkId!==undefined||data.tkChar!==undefined)){
    if(data.tkChar!==undefined)state.tokenizationChar=+data.tkChar;
    else {state.lessonToken=+(data.tkToken??data.tkId);state.row=questionLesson.tokens[state.lessonToken].position;}
    renderStage();
    byId('stage-content').querySelector(`[${data.tkChar!==undefined?'data-tk-char':data.tkId!==undefined?'data-tk-id':'data-tk-token'}="${data.tkChar??data.tkId??data.tkToken}"]`)?.focus({preventScroll:true});
    return;
  }
  if (button.id === 'replay-play') return;
  if(data.playbackToggle!==undefined){startPlayback('lesson');return;}
  if(playbackMode&&data.learningDepth===undefined){stopPlayback();renderTransport();renderConsole();}
  if(['lessonToken','candidate','pickHead','selectTensor','round'].some(key=>data[key]!==undefined)&&['playing','paused'].includes(lessonMotion.state.status)){stopPlayback();state.lessonStep=0;}
  if(data.inspectorTab!==undefined){openInspector(data.inspectorTab);return;}
  if(data.inspectorClose!==undefined){state.inspectorOpen=false;renderTransport();byId('stage-content').focus({preventScroll:true});return;}
  if(data.inspectorToggle!==undefined){state.inspectorOpen=!state.inspectorOpen;renderLearning();renderTransport();return;}
  if(data.navToggle!==undefined){state.navCollapsed=!state.navCollapsed;renderTransport();return;}
  if(data.inspectToken!==undefined){openInspector('details',{kind:'token'});return;}
  if(data.candidate!==undefined){state.embeddingId=Number(data.candidate);openInspector('details',{kind:'candidate',id:Number(data.candidate)});return;}
  if(data.selectTensor!==undefined){state.symbols[state.stage]=data.selectTensor;selectComponent(Number(data.dimension));state.inspectorOpen=true;state.inspectorTab='details';state.selection={kind:'tensor',title:data.selectTensor};renderStage();return;}
  if(data.pickHead!==undefined){stopPlayback();state.head=Number(data.pickHead);state.selection={kind:'head',title:`Q${state.head+1} → KV${Math.floor(state.head/7)+1}`};state.symbols[state.stage]=state.stage===3?'qRaw':state.stage===6?'H':'A';state.inspectorOpen=true;state.inspectorTab='details';renderStage();return;}
  if(data.attentionView!==undefined){state.explorer.attentionView=data.attentionView;if(state.stage===5&&data.attentionView!=='actual'){go(4);}else renderStage();return;}
  if(data.inspectNode!==undefined){
    const key=data.inspectNode,map={norm:state.stage===7?'y':state.stage===9?'h':'y',y:'y',Wq:'Wq',Wk:'Wk',Wv:'Wv',g:'g',u:'u',D:'D',Y:'Y',R:'R',H:'H',O:'O',E:'E',chosen:'chosen'};
    if(map[key])state.symbols[state.stage]=map[key];
    openInspector(key==='rope'?'experiment':key==='cache'?'advanced':key==='sample'?'sampling':'details',{kind:'node',id:key,title:({norm:'RMSNorm',rope:'RoPE 旋转',cache:'KV Cache',product:'逐元素门控',silu:'SiLU 激活'}[key]??key)});
    if(key==='cache'){state.inspectorTool='source';renderLearning();}return;
  }
  if(['projectionCell','attentionCell','attentionKey','cachePosition','tensorPick','tensorComponent','lessonToken'].some(key=>data[key]!==undefined)){
    state.inspectorOpen=true;state.inspectorTab='details';state.selection={kind:data.attentionCell!==undefined||data.attentionKey!==undefined?'attention':data.lessonToken!==undefined?'token':'tensor'};
  }
  if(data.stepRestart!==undefined){if(!busy){stopPlayback({keepLesson:true});showLessonStep(state.lessonStep,{replay:true});}return;}
  if (data.stageRestart !== undefined) { if(!busy){stopPlayback({keepLesson:true});state.lessonStep=0;render();showLessonStep(1);} return; }
  if (data.projectionCell !== undefined) {
    const [name, component] = data.projectionCell.split(':');
    state.projectionName=name;state.projectionComponent=Number(component);state.tensorComponent=Number(component);
    state.symbols[state.stage]={Q:'qRaw',K:'kRaw',V:'v'}[name];
    renderStage(); readProjection(); return;
  }
  if (data.attentionCell !== undefined) { const [q,k]=data.attentionCell.split(':').map(Number);selectPosition(q);state.explorer.keyPosition=k;state.tensorComponent=k;state.symbols[state.stage]=state.stage===4?'s':'A';renderStage();return; }
  if (data.attentionKey !== undefined) { state.explorer.keyPosition=Number(data.attentionKey);state.tensorComponent=Number(data.attentionKey);state.symbols[state.stage]=state.stage===4?'s':'A';renderLearning();return; }
  if (data.cachePosition !== undefined) { state.explorer.cachePosition=Number(data.cachePosition);renderLearning();return; }
  if (data.readCache !== undefined) { readCache();return; }
  if (data.readLinear !== undefined) { readLinear(data.readLinear);return; }
  if (data.saveRun !== undefined && state.history.length) {
    savedRuns.push({text:decode(state.history.map(r=>r.chosen),!state.done),count:state.history.length,done:state.done,configurations:state.history.map(r=>({...r.config})),ids:state.history.map(r=>r.chosen)});
    if(savedRuns.length>4)savedRuns.shift();renderLearning();return;
  }
  if (data.clearRuns !== undefined) {savedRuns.length=0;renderLearning();return;}
  if (data.repeatSample !== undefined) { state.explorer.sampleCount=Math.min(64,(state.explorer.sampleCount??0)+1);renderStage();return; }
  if (data.samplingReset !== undefined) { delete state.explorer.sampling;state.explorer.sampleCount=0;renderStage();return; }
  if (data.captureTensor !== undefined) { const opts=learningOptions(),t=tensorDefinitions(opts).find(t=>t.key===state.symbols[state.stage])??tensorDefinitions(opts)[0];state.tensorBaseline={label:t.label,values:t.values.slice(),round:state.round,layer:state.layer,row:state.row,head:state.head};renderLearning();return; }
  if (data.clearTensor !== undefined) { state.tensorBaseline=null;renderLearning();return; }
  if (data.tensorPick !== undefined) { const [row,dim]=data.tensorPick.split(':').map(Number);if(state.stage<9)selectPosition(row);selectComponent(dim);renderStage();return; }
  if (data.learningDepth !== undefined) { state.learningDepth = data.learningDepth;if(data.learningDepth==='derivation'){state.inspectorOpen=true;state.inspectorTab='math';}else if(state.inspectorTab==='math')state.inspectorTab='details';renderNav(); renderStage(); restoreFocus(button); }
  if (data.deriveDir !== undefined) { state.derivations[state.stage] = Math.max(0, Math.min(LEARNING_CONTENT[state.stage].derivation.length - 1, (state.derivations[state.stage] ?? 0) + Number(data.deriveDir))); renderLearning(); restoreFocus(button); }
  if (data.symbolKey !== undefined) {
    state.symbols[state.stage] = data.symbolKey;
    openInspector('details',{kind:'tensor',title:data.symbolKey});
  }
  if (data.tensorScope !== undefined) { state.tensorScope = data.tensorScope; renderLearning(); restoreFocus(button); }
  if (data.tensorComponent !== undefined) { selectComponent(Number(data.tensorComponent)); state.tensorScope = 'component'; renderLearning(); }
  if (data.labReset !== undefined) { delete state.experiments[state.stage]; renderLearning(); }
  if (data.quizAnswer !== undefined) { state.quizAnswers[state.stage] = Number(data.quizAnswer); renderLearning(); }
  if (data.readProjection !== undefined) readProjection();
  if (data.readEmbedding !== undefined) readEmbedding();
  if (data.learningMode !== undefined) { state.viewMode = data.learningMode; state.lessonStep = 0; render(); restoreFocus(button); }
  if (data.finalLayer !== undefined) { setLayer(LAYERS - 1); go(8); }
  if (data.stage !== undefined) {
    go(+data.stage, true);
  }
  if (data.lessonStep !== undefined) { showLessonStep(+data.lessonStep); restoreFocus(button); }
  if (data.lessonToken !== undefined) {
    state.lessonToken = +data.lessonToken;
    state.row = questionLesson.tokens[state.lessonToken].position;
    renderStage();
      restoreFocus(button);
  }
  if (data.inputPosition !== undefined) {
    if (state.stage >= 9) return;
    selectPosition(+data.inputPosition);
    state.lessonStep = 0;
    renderStage();
      restoreFocus(button);
  }
  if (data.round !== undefined) { selectRound(+data.round); restoreFocus(button); }
  if (data.view !== undefined) { state.tabs[state.stage] = +data.view; renderStage(); restoreFocus(button); }
  if (data.load !== undefined) loadModel();
  if (data.listPrev || data.listNext) {
    const key = data.listPrev || data.listNext;
    state.pages[key] = (state.pages[key] ?? 0) + (data.listNext ? 1 : -1);
    renderStage();
    restoreFocus(button);
  }
  if (data.cell !== undefined) {
    if(data.column!==undefined && data.row!==undefined){
      const column=Number(data.column);
      if(data.sequenceColumn==='true')state.explorer.keyPosition=column;
      else if(state.stage===3){
        const part=state.tabs[3]??0,head=Math.floor(column/64);
        state.head=part===0?head:head*7+state.head%7;
        state.projectionName=['Q','K','V'][part];state.projectionComponent=state.tensorComponent=column%64;
        state.symbols[3]=['q','k','v'][part];
      } else selectComponent(column);
    }
    const card = button.closest('.matrix-card');
    const detail = card.querySelector('.cell-detail');
    if (detail) detail.textContent = data.cell;
    if (data.row !== undefined) {
      selectPosition(+data.row);
      if (!usesIntroLesson()) {
        renderStage();
              return;
      }
      byId('stage-input-context').innerHTML = inputContext(selectedRound());
      const position = byId('position');
      if (position) position.value = state.row;
      card.querySelector('.active-row')?.classList.remove('active-row');
      button.closest('tr').classList.add('active-row');
        }
  }
});

async function readProjection() {
  if (busy || !worker || !norms) return;
  busy = true; renderNav();
  try {
    const response = await askWorker('inspectProjection', [state.layer, state.head, state.projectionComponent]);
    state.projectionInspection = response.inspection;
    if(state.stage===3)state.symbols[3] = ['Wq','Wk','Wv','qRaw','kRaw','v'].includes(state.symbols[3]) ? state.symbols[3] : 'Wq';
  } catch (error) { byId('model-message').textContent = `权重检视未完成：${error.message}`; }
  finally { busy = false; renderNav(); renderStage(); }
}

function selectComponent(value) {
  state.tensorComponent=value;
  if(state.stage===3 && ['qRaw','kRaw','q','k','v'].includes(state.symbols[3])) state.projectionComponent=Math.min(63,value);
  if(state.stage===3 && ['Wq','Wk','Wv'].includes(state.symbols[3])) state.explorer.inputDimension=value;
  if([4,5].includes(state.stage) && ['s','A','mask'].includes(state.symbols[state.stage]))state.explorer.keyPosition=value;
  if(state.stage===8 && ['g','u'].includes(state.symbols[8]))state.explorer.featureDimension=value;
  if(state.stage===8&&['D','Y','R'].includes(state.symbols[8])||state.stage===5&&state.symbols[5]==='H')state.explorer.outputDimension=value;
}

async function readLinear(name) {
  if (busy || !worker || !norms) return;
  const component=name==='down_proj'?Math.min(895,state.explorer.outputDimension??state.tensorComponent):Math.min(4863,state.explorer.featureDimension??state.tensorComponent);
  busy=true;renderConsole();renderTransport();
  try { state.linearInspection=(await askWorker('inspectLinear',[state.layer,name,component])).linear; }
  catch(error) { status(`线性权重检视未完成：${error.message}`); }
  finally { busy=false;render(); }
}

async function readCache() {
  if (busy || !worker || !norms) return;
  const position=Math.max(0,Math.min(selectedRound().length-1,state.explorer.cachePosition??selectedRound().length-1));
  busy=true;renderConsole();renderTransport();
  try { state.cacheInspection=(await askWorker('inspectCache',[state.layer,Math.floor(state.head/7),position])).cacheInspection; }
  catch(error) { status(`缓存检视未完成：${error.message}`); }
  finally { busy=false;render(); }
}

byId('execution-controls').addEventListener('change',({target})=>{
  if(target.hasAttribute('data-playback-speed')) state.playbackDelay=Number(target.value);
  if(target.hasAttribute('data-reduced-motion')) {state.reducedMotion=target.checked;render();}
});
async function readEmbedding() {
  if (busy || !worker || !norms) return;
  const last = selectedRound().length - 1;
  const id = state.embeddingId ?? state.activations[last]?.logitExamples?.[0]?.id;
  if (id === undefined) return;
  busy = true; renderNav();
  try { state.embeddingInspection = (await askWorker('inspectEmbedding', [id])).embedding; state.symbols[state.stage] = 'E';state.selection={kind:'tensor',title:'候选词向量'}; }
  catch (error) { byId('model-message').textContent = `词向量检视未完成：${error.message}`; }
  finally { busy = false; renderNav(); renderLearning(); }
}
byId('learning-panel').addEventListener('input', ({ target }) => {
  const key = target.dataset.labParam;
  if (!key) return;
  const value = target.type === 'checkbox' ? target.checked : Number(target.value);
  (state.experiments[state.stage] ??= {})[key] = value;
  const root = byId('learning-panel');
  const output = root.querySelector(`[data-lab-value="${key}"]`);
  if (output) output.textContent = String(value);
  root.querySelector('[data-experiment-output]').innerHTML = renderLabOutput(learningOptions());
  if(state.stage===3)renderStage();
});
byId('learning-panel').addEventListener('change', ({ target }) => {
  if(target.hasAttribute('data-inspector-tool')){state.inspectorTool=target.value;renderLearning();return;}
  if(target.dataset.explorerField){
    const key=target.dataset.explorerField;
    if(key==='dimension'){
      const value=Math.max(0,Math.min(Number(target.max),Math.trunc(Number(target.value)||0)));
      state.tensorComponent=value;state.explorer.outputDimension=value;
      const symbols={2:'y',3:{Q:'qRaw',K:'kRaw',V:'v'}[state.projectionName],4:'q',5:'H',6:'R',7:'y',8:'D',9:'h'};
      if(symbols[state.stage])state.symbols[state.stage]=symbols[state.stage];
      if(state.stage===3)state.projectionComponent=value;
    }
    else state.explorer[key]=key==='attentionView'?target.value:Math.max(0,Math.min(Number(target.max),Math.trunc(Number(target.value)||0)));
    if(key==='keyPosition'&&[4,5].includes(state.stage)){state.tensorComponent=state.explorer.keyPosition;state.symbols[state.stage]=state.stage===4?'s':'A';}
    if(key==='featureDimension'&&state.stage===8){state.tensorComponent=state.explorer.featureDimension;state.symbols[8]='g';}
    if(key==='inputDimension'&&state.stage===3){state.tensorComponent=state.explorer.inputDimension;state.symbols[3]={Q:'Wq',K:'Wk',V:'Wv'}[state.projectionName];}
    renderStage();return;
  }
  if(target.dataset.samplingParam){
    const key=target.dataset.samplingParam;
    (state.explorer.sampling??={})[key]=key==='method'?target.value:Math.max(Number(target.min),Math.min(Number(target.max),Number(target.value)||Number(target.min)));
    if(key==='k')state.explorer.sampling.k=Math.trunc(state.explorer.sampling.k);
    state.explorer.sampleCount=0;renderStage();return;
  }
  if(target.hasAttribute('data-tensor-row-start')) {state.tensorRowStart=Math.max(0,Math.min(Number(target.max),Math.trunc(Number(target.value)||0)));renderLearning();return;}
  if (target.hasAttribute('data-tensor-index')) {
    selectComponent(Math.max(0, Math.min(Number(target.max), Math.trunc(Number(target.value) || 0))));
    renderStage();
  }
  if (target.hasAttribute('data-embedding-id')) { state.embeddingId = Math.max(0, Math.min(151664, Math.trunc(Number(target.value) || 0))); renderLearning(); }
  if (target.hasAttribute('data-projection-component')) { state.tensorComponent=state.projectionComponent = Math.max(0, Math.min(63, Math.trunc(Number(target.value) || 0))); renderStage(); }
});

byId('stage-content').addEventListener('change', ({ target }) => {
  const field = ['matrixPage', 'listPage'].find(key => target.dataset[key]);
  if (!field) return;
  const key = target.dataset[field];
  state.pages[key] = Math.max(0, Math.trunc(Number(target.value)) - (field === 'listPage' ? 1 : 0));
  renderStage();
  [...byId('stage-content').querySelectorAll('input,select')].find(input => input.dataset[field] === key)?.focus({ preventScroll: true });
});
byId('stage-content').addEventListener('toggle',({target})=>{
  const stage=target.dataset.completeMatrices;
  if(stage===undefined || Number(stage)!==state.stage || Boolean(state.completeMatrices?.[stage])===target.open)return;
  (state.completeMatrices??={})[stage]=target.open;
  renderStage();
},true);

let tokenizerPromise;
let modelPersisted = false;
function ensureTokenizer() {
  if (tokenizer) return Promise.resolve();
  if (!tokenizerPromise) tokenizerPromise = (async () => {
    const loaded = new Qwen2Tokenizer(await modelJSON(new URL('./qwen2.5/tokenizer.json', import.meta.url)));
    questionLesson = prepareQuestion(QUESTION, loaded, SYSTEM_PROMPT);
    tokenizationData = prepareTokenization(QUESTION, questionLesson, loaded);
    tokenizer = loaded;
    promptIds = questionLesson.promptIds;
    state.ids = promptIds.slice();
    state.row = questionLesson.tokens[state.lessonToken].position;
    render();
  })().catch(error => {
    tokenizerPromise = undefined;
    throw error;
  });
  return tokenizerPromise;
}

function status(message, fraction = null) {
  byId('model-message').textContent = message;
  const progress = byId('model-progress');
  progress.hidden = fraction === null;
  if (fraction !== null) progress.value = fraction;
  document.documentElement.dataset.modelState = norms&&state.logits?'ready':fraction!==null?'loading':'pending';
}

function showProgress(progress) {
  if (progress.phase === 'ready') {
    modelPersisted = progress.persisted;
  } else if (progress.phase === 'download' || progress.phase === 'restore') {
    const megabytes = amount => (amount / 1e6).toFixed(1);
    const action = progress.phase === 'restore' ? '正在读取浏览器缓存' : localPreview ? '正在读取本地权重' : '正在下载并保存权重';
    status(`${action} · ${megabytes(progress.loaded)} / ${megabytes(progress.total)} MB`, progress.loaded / progress.total);
  } else {
    status(`正在处理输入 · ${progress.done} / ${progress.total} 个 token`, progress.done / progress.total);
  }
}

function startWorker() {
  worker = new Worker(new URL('./qwen2-worker.js', import.meta.url), { type: 'module' });
  worker.addEventListener('message', ({ data }) => {
    if (data.progress) showProgress(data.progress);
    if (!workerPending || data.request !== workerPending.request) return;
    const { resolve, reject } = workerPending;
    workerPending = undefined;
    if (data.error) reject(new Error(data.error));
    else resolve(data);
  });
  worker.addEventListener('error', error => {
    const failure=new Error(error.message || '浏览器无法启动推理进程');
    workerPending?.reject(failure);
    workerPending = undefined;
    worker?.terminate();worker=undefined;
    const queued=workerJobs;workerJobs=[];for(const job of queued)job.reject(failure);
  });
}

function askWorker(action, ids) {
  if(!worker)return Promise.reject(new Error('模型会话尚未就绪，请加载模型后重试'));
  const request = ++workerRequest;
  return new Promise((resolve, reject) => {
    const finish=callback=>value=>{if(workerPending?.request===request)workerPending=undefined;callback(value);Promise.resolve().then(pumpWorker);};
    workerJobs.push({request,action,ids,resolve:finish(resolve),reject:finish(reject)});
    pumpWorker();
  });
}
function pumpWorker(){
  if(workerPending||!worker||!workerJobs.length)return;
  workerPending=workerJobs.shift();
  const {request,action,ids}=workerPending;
  worker.postMessage({request,action,ids});
}

function modelError(error) {
  prefillRecord=undefined;
  worker?.terminate();
  worker = undefined;
  for(const job of workerJobs)job.reject(new Error('模型会话已结束'));
  workerJobs=[];
  tensorConfig=undefined;matrixWorkbench.dispose();
  norms = undefined;
  const { stage, config, lessonStep, lessonToken, surface, inferencePhase } = state;
  state = { ...startState(), stage, config, lessonStep, lessonToken, surface, inferencePhase, row: questionLesson?.tokens[lessonToken].position ?? 0 };
  byId('load-model').hidden = false;
  status(`${error.message}。可重新加载 Qwen2.5。`);
  document.documentElement.dataset.modelState='error';
}

async function prefill() {
  const result = await askWorker('prefill', promptIds);
  prefillRecord={id:++prefillSerial,ids:[...promptIds],rows:result.rows.slice(),logits:result.logits,cache:result.cache};
  state.activations = result.rows;
  state.logits = result.logits;
  state.cacheReport = result.cache ?? null;
  status(localPreview ? '本地模型已就绪，可以生成回答。' : modelPersisted ? '模型已就绪并保存到本机，后续打开将自动恢复。' : '模型已就绪。浏览器未能保存完整缓存，下次打开可再次加载。');
}

async function loadModel() {
  if (busy || norms) return;
  busy = true;
  byId('load-model').disabled = true;
  status('正在读取 Qwen2.5 模型配置…', 0);
  render();
  try {
    await ensureTokenizer();
    startWorker();
    const loaded = await askWorker('load');
    norms = loaded.norms;tensorConfig=loaded.tensorConfig;
    await prefill();
    byId('load-model').hidden = true;
  } catch (error) {
    modelError(error);
  } finally {
    busy = false;
    byId('load-model').disabled = false;
    render();
  }
}

async function resetModel() {
  if (busy) return;
  stopPlayback();
  state = startState();
  if (!norms) {
    render();
    return;
  }
  busy = true;
  status('正在恢复初始输入…', 0);
  render();
  try {
    await prefill();
  } catch (error) {
    modelError(error);
  } finally {
    busy = false;
    render();
  }
}

async function generate(all) {
  if (generationRunning) { generationContinue=false;renderConsole();return; }
  if (busy || state.done || !state.logits) return;
  stopPlayback();
  generationRunning=true;generationContinue=all;
  busy = true;
  renderConsole();
  renderTransport();renderNav();
  status('Qwen2.5 正在生成回答…');
  try {
    do {
      if(pendingSelection(state))await generationFlow.decode();else await emitToken();
      renderConsole();
      if(state.stage===11)renderStage();
    } while (all && generationContinue && !state.done);
    state.lessonStep = 0;
    status(state.done ? '回答已结束，可逐轮回放。' : '权重已加载，下一轮可以继续生成。');
  } catch (error) {
    modelError(error);
  } finally {
    generationRunning=false;generationContinue=false;
    busy = false;
    render();
  }
}

byId('previous').addEventListener('click', () => navigate(-1));
byId('next').addEventListener('click', () => navigate(1));
byId('reset').addEventListener('click', resetModel);
byId('load-model').addEventListener('click', loadModel);
byId('generate').addEventListener('click', () => {if(!inferenceActive())generate(false);});
byId('run').addEventListener('click', () => {if(state.stage!==11&&!inferenceActive())generate(true);});
byId('round').addEventListener('change', event => selectRound(+event.target.value));
byId('method').addEventListener('change', event => applySetting('method', event.target.value));
byId('temperature').addEventListener('input', event => applySetting('temperature', +event.target.value));
byId('threshold').addEventListener('input', event => applySetting(state.config.method.includes('k') ? 'k' : 'p', +event.target.value));
byId('combined-p').addEventListener('change', event => applySetting('p', Math.max(.01,Math.min(1,Number(event.target.value)||.8))));
byId('replay-previous').addEventListener('click',()=>selectRound(state.round-1));
byId('replay-next').addEventListener('click',()=>selectRound(Math.min(state.history.length-1,state.round+1)));
byId('replay-play').addEventListener('click',()=>startPlayback('history'));
byId('seed').addEventListener('change', event => {
  const seed = Math.max(0, Math.min(4294967295, Math.trunc(+event.target.value || 0)));
  event.target.value = seed;
  applySetting('seed', seed);
});
byId('sample-link').addEventListener('click', event => { event.preventDefault();go(10);openInspector('sampling'); });

byId('transport-mode').addEventListener('change',({target})=>{
  const mode=target.value;stopPlayback();state.transportMode=mode;
  render();
});
document.addEventListener('change',({target})=>{
  if(generationActive()&&target.matches('[data-gen-review],[data-ps-param],[data-fl-candidate-input],[data-fl-view],[data-ar-layer],[data-ar-kv-head],[data-ar-position]')){const g=generationState();if(target.hasAttribute('data-gen-review'))g.review=Number(target.value);if(target.hasAttribute('data-fl-candidate-input'))g.candidate=Math.max(0,Math.min(tokenizer.labels.length-1,Math.trunc(Number(target.value)||0)));if(target.hasAttribute('data-ps-param')){const key=target.dataset.psParam;g.demo[key]=key==='method'?target.value:Math.max(Number(target.min),Math.min(Number(target.max),Number(target.value)||Number(target.min)));if(key==='k')g.demo.k=Math.trunc(g.demo.k);g.draw=0;}if(target.hasAttribute('data-ar-layer'))g.arLayer=Number(target.value);if(target.hasAttribute('data-ar-kv-head'))g.arHead=Number(target.value);if(target.hasAttribute('data-ar-position'))g.arPosition=Number(target.value);renderStage();return;}
  if(layerActive()&&target.matches('[data-kv-head],[data-kv-dimension],[data-kv-read-key],[data-embedding-head],[data-embedding-pair],[data-embedding-layer]')){const v=activeLayerView(),n=Math.trunc(Number(target.value)||0);savePrefillSelection();if(target.hasAttribute('data-kv-head'))v.head=Math.max(0,Math.min(tensorConfig.kvHeads-1,n))*(tensorConfig.heads/tensorConfig.kvHeads)+v.head%(tensorConfig.heads/tensorConfig.kvHeads);if(target.hasAttribute('data-kv-dimension'))v.kvDim=Math.max(0,Math.min(tensorConfig.headDim-1,n));if(target.hasAttribute('data-kv-read-key'))v.kvReadKey=Math.max(0,Math.min(v.row,n));if(target.hasAttribute('data-embedding-head'))v.head=n;if(target.hasAttribute('data-embedding-layer'))v.layer=n;if(target.hasAttribute('data-embedding-pair'))prefillFlowState().pair=n;renderStage();return;}
  if(layerActive()&&target.matches('[data-pf-position],[data-pf-head],[data-pf-dimension],[data-pf-layer-select],[data-rms-layer],[data-sg-layer],[data-rms-dimension-input],[data-sg-dimension]')){
    if(renderingPrefill)return;
    savePrefillSelection();const v=activeLayerView();
    if(target.hasAttribute('data-pf-position')){v.row=Math.max(0,Math.min(prefillRecord.ids.length-1,Number(target.value)||0));v.key=undefined;}
    if(target.matches('[data-pf-layer-select],[data-rms-layer],[data-sg-layer]'))v.layer=Math.max(0,Math.min(tensorConfig.layers-1,Math.trunc(Number(target.value)||0)));
    if(target.hasAttribute('data-rms-dimension-input'))prefillModuleState().dimension=Math.max(0,Math.min(tensorConfig.width-1,Math.trunc(Number(target.value)||0)));
    if(target.hasAttribute('data-sg-dimension')){const local=prefillModuleState(),isOutput=local.page===4;local[isOutput?'output':'feature']=Math.max(0,Math.min((isOutput?tensorConfig.width:tensorConfig.intermediate)-1,Math.trunc(Number(target.value)||0)));}
    if(target.hasAttribute('data-pf-head'))v.head=Math.max(0,Math.min(tensorConfig.heads-1,Number(target.value)||0));
    if(target.hasAttribute('data-pf-dimension'))v.dim=Math.max(0,Math.min(tensorConfig.headDim-1,Math.trunc(Number(target.value)||0)));
    renderStage();return;
  }
  if(state.stage===11&&target.matches('[data-ar-layer],[data-ar-kv-head],[data-ar-position]')){const value=Math.max(0,Math.min(Number(target.max)||Infinity,Math.trunc(Number(target.value)||0)));if(target.hasAttribute('data-ar-layer'))state.layer=Math.min(tensorConfig.layers-1,value);else if(target.hasAttribute('data-ar-kv-head'))state.autoregressiveKvHead=Math.min(tensorConfig.kvHeads-1,value);else state.autoregressivePosition=value;renderStage();return;}
  if(state.stage===10&&target.matches('[data-ps-param]')){const key=target.dataset.psParam;let value=key==='method'?target.value:Math.max(Number(target.min),Math.min(Number(target.max),Number(target.value)||Number(target.min)));if(key==='k')value=Math.trunc(value);(state.probabilityDemo??={})[key]=value;state.probabilityDraw=0;renderStage();return;}
  if(state.stage===9&&target.matches('[data-fl-view],[data-fl-candidate-input]')){if(target.hasAttribute('data-fl-view'))state.finalScope=target.value;else state.finalCandidate=Math.max(0,Math.min(tokenizer.labels.length-1,Math.trunc(Number(target.value)||0)));renderStage();return;}
  if(state.stage===8&&target.matches('[data-sg-layer],[data-sg-dimension]')){if(target.hasAttribute('data-sg-layer'))state.layer=Math.max(0,Math.min(tensorConfig.layers-1,Math.trunc(Number(target.value)||0)));else if(state.lessonStep===4)state.swigluOutput=Math.max(0,Math.min(tensorConfig.width-1,Math.trunc(Number(target.value)||0)));else state.swigluFeature=Math.max(0,Math.min(tensorConfig.intermediate-1,Math.trunc(Number(target.value)||0)));renderStage();return;}
  if(state.stage===7&&target.matches('[data-rms-layer],[data-rms-dimension-input]')){if(target.hasAttribute('data-rms-layer'))state.layer=Math.max(0,Math.min(tensorConfig.layers-1,Math.trunc(Number(target.value)||0)));else state.ffnRmsDimension=Math.max(0,Math.min(tensorConfig.width-1,Math.trunc(Number(target.value)||0)));renderStage();return;}
  if(state.stage===2&&target.matches('[data-rms-layer],[data-rms-dimension-input]')){
    if(target.hasAttribute('data-rms-layer'))state.layer=Math.max(0,Math.min(tensorConfig.layers-1,Math.trunc(Number(target.value)||0)));
    else state.rmsDimension=Math.max(0,Math.min(tensorConfig.width-1,Math.trunc(Number(target.value)||0)));
    renderStage();return;
  }
  if(state.stage===1&&target.matches('[data-embedding-head],[data-embedding-pair],[data-embedding-layer]')){
    if(target.hasAttribute('data-embedding-head'))state.head=Number(target.value);
    if(target.hasAttribute('data-embedding-pair'))state.embeddingPair=Number(target.value);
    if(target.hasAttribute('data-embedding-layer'))state.layer=Number(target.value);
    renderStage();return;
  }
  if(target.id==='layer'){stopPlayback();setLayer(Number(target.value));state.selection=null;render();byId('layer').focus({preventScroll:true});return;}
  if(target.id==='position'){stopPlayback();selectPosition(Number(target.value));state.lessonStep=0;state.selection={kind:'token'};render();byId('position').focus({preventScroll:true});return;}
  if(target.hasAttribute('data-head-select')){stopPlayback();state.head=Number(target.value);state.selection={kind:'head'};state.lessonStep=0;render();byId('stage-tools').querySelector('select')?.focus({preventScroll:true});return;}
  if(target.hasAttribute('data-key-window')){state.explorer.keyPosition=Math.max(0,Math.min(selectedRound().length-1,Number(target.value)||0));renderStage();return;}
  if(target.hasAttribute('data-feature-dimension')){state.explorer.featureDimension=Math.max(0,Math.min(4863,Number(target.value)||0));state.tensorComponent=state.explorer.featureDimension;state.symbols[8]='g';openInspector('details',{kind:'tensor',title:'gate 特征'});renderStage();return;}
  if(target.hasAttribute('data-playback-speed'))state.playbackDelay=Number(target.value);
  if(target.hasAttribute('data-reduced-motion')){state.reducedMotion=target.checked;if(target.checked&&['playing','paused'].includes(lessonMotion.state.status)){lessonMotion.settle();lessonPaused=false;}render();}
  if(target.hasAttribute('data-explore-mode')){state.viewMode=target.checked?'explore':'guided';render();}
});
document.addEventListener('keydown',event=>{if(event.key==='Escape'&&state.inspectorOpen){state.inspectorOpen=false;renderTransport();byId('stage-content').focus({preventScroll:true});}});

render();
ensureTokenizer().then(() => loadModel()).catch(error => status(`${error.message}。可点击「加载 Qwen2.5」重试。`));
