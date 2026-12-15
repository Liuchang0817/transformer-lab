// A focused presentation over read-only runtime matrices; no model inference.
import {matrix,dotTrace,integer} from './tensor-data.js';
import {createAttentionComparison,COMPARISON_CSS} from './attention-comparison.js';
import {slideFormula,slideDiagram,slideExample,SLIDE_CSS} from './attention-slides.js';
import {QKV_CSS} from './attention-qkv.js';
import {SCORE_CSS,SCORE_CAPTION} from './attention-score.js';
import {createSoftmaxLesson,SOFTMAX_CSS,SOFTMAX_CAPTION,softmaxFormula,softmaxNotes} from './attention-softmax.js';
import {createValueLesson,VALUE_CSS,VALUE_CAPTION,valueFormula,valueNotes,valueShape} from './attention-value.js';
import {VectorView,matrixMarkup,escapeHTML as esc,numberLabel as num} from './matrix-view.js';

const BASE_GUIDED_CSS=`
body:has(.attention-lesson) .header-context label:has(#position),body:has(.attention-lesson) .header-context [data-inspect-token]{display:none}
.central-workspace:has(.attention-lesson) .stage-overline,.central-workspace:has(.attention-lesson) .stage-description,.central-workspace:has(.attention-lesson) .workspace-options,.central-workspace:has(.attention-lesson) #stage-input-context,.central-workspace:has(.attention-lesson) .scene-footnote,.central-workspace:has(.attention-lesson) .stage-guidance{display:none}
.central-workspace:has(.attention-lesson) .workspace-heading{padding:12px 24px 8px;min-height:52px}.central-workspace:has(.attention-lesson) #stage-title{font-size:24px;margin:0}
.central-workspace:has(.attention-lesson) .visualization-scroll{padding:12px 24px;overflow:hidden;display:flex;min-height:0}.central-workspace:has(.attention-lesson) #stage-content{height:100%;width:100%;min-height:0}
.attention-lesson{height:100%;display:flex;flex-direction:column;gap:10px;min-height:0}.attention-lesson .attention-context{margin:0;flex-shrink:0;gap:8px}.attention-lesson .attention-context label{font-size:13px}.attention-lesson .attention-context select{max-width:170px}.attention-lesson .attention-context button{margin-left:auto}
.attention-lesson[data-mode=guided]>.attention-meaning,.attention-lesson[data-mode=guided]>.attention-fact,.attention-lesson[data-mode=guided]>.attention-explore,.attention-lesson[data-mode=guided]>.attention-review,.attention-lesson[data-mode=guided]>h2{display:none}
.attention-lesson[data-mode=explore]>.attention-meaning,.attention-lesson[data-mode=explore]>.attention-fact,.attention-lesson[data-mode=explore]>.attention-review{display:none}.attention-lesson .attention-native{flex:1;min-height:0;overflow:auto}.attention-lesson[data-mode=guided] .attention-native{overflow:hidden}
.attention-guide{height:100%;min-height:0;display:grid;grid-template-rows:auto auto auto minmax(130px,1fr) auto auto;gap:8px}.attention-guide h2{font-size:20px;line-height:1.4;margin:0}.attention-guide .guide-formula{font:18px/1.5 Cambria,serif;color:#493e79;overflow-wrap:anywhere}.attention-guide .guide-caption{font-size:15px;line-height:1.6;margin:0}.attention-guide .guide-visual{min-height:0;display:flex;flex-direction:column;justify-content:center;overflow:hidden}.attention-guide .guide-tools{display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:14px}.attention-guide button,.attention-guide input,.attention-guide select{min-height:34px;font-size:14px}.attention-guide button{border:1px solid #d9dfe8;background:white;border-radius:4px;padding:5px 10px}.attention-guide button[aria-pressed=true]{background:#eeeafb;color:#4937a0}.attention-guide input[type=number]{width:65px}.attention-guide input[type=range]{min-width:90px;flex:1}.attention-guide .guide-result{font:14px/1.6 Consolas,monospace;color:#40536b;overflow-wrap:anywhere;min-height:24px}
.attention-guide .matrix-header{min-height:0;margin:0}.attention-guide .matrix-header strong{font-size:15px}.attention-guide .matrix-header small,.attention-guide .matrix-controls,.attention-guide .matrix-legend{display:none}.attention-guide .matrix-scroll{height:64px;min-height:64px;max-height:64px;margin:0}.attention-guide .matrix-range{font-size:12px;margin:4px 0 0}.attention-guide .matrix-view{padding:0;border:0;min-width:0}.attention-guide .guide-tabs{display:flex;gap:6px;margin-bottom:8px}.attention-guide .guide-note{font-size:13px;color:#657187;line-height:1.6}
.inference-workbench:has(.attention-lesson)[data-inspector=open]{grid-template-columns:240px minmax(0,1fr)}.inference-workbench:has(.attention-lesson)[data-inspector=open][data-nav=collapsed]{grid-template-columns:58px minmax(0,1fr)}.inference-workbench:has(.attention-lesson) .context-inspector{position:fixed;inset:85px 0 0 auto;width:360px;max-width:calc(100vw - 24px);z-index:25;background:#fbfcfe;box-shadow:-12px 0 40px #18233325}
@media(min-width:761px) and (max-width:1150px){.inference-workbench:has(.attention-lesson),.inference-workbench:has(.attention-lesson)[data-inspector=open]{grid-template-columns:210px minmax(0,1fr)}}
@media(max-width:760px){.central-workspace:has(.attention-lesson) .workspace-heading{padding:8px 16px;min-height:44px}.central-workspace:has(.attention-lesson) #stage-title{font-size:23px}.central-workspace:has(.attention-lesson) .visualization-scroll{padding:10px 16px;overflow:auto}.inference-workbench:has(.attention-lesson)[data-inspector=open],.inference-workbench:has(.attention-lesson)[data-inspector=open][data-nav=collapsed]{grid-template-columns:minmax(0,1fr)}.attention-lesson .attention-context select{max-width:142px}.attention-lesson .attention-context button{margin-left:0}.attention-guide{grid-template-rows:auto auto auto minmax(130px,1fr) auto auto;height:auto;min-height:100%}.attention-guide h2{font-size:19px}.attention-guide .guide-caption{font-size:15px}.attention-lesson[data-mode=guided] .attention-native{overflow:auto}.attention-lesson .attention-context small{display:none}.attention-lesson .context-inspector{inset:0 0 0 auto}}
`;

export const GUIDED_CSS=BASE_GUIDED_CSS+SLIDE_CSS+COMPARISON_CSS+QKV_CSS+SCORE_CSS+SOFTMAX_CSS+VALUE_CSS;

export function createGuidedAttention({root,onSelect,onInterrupt}){
 let view,comparison,model,kind='Q',scaled=true,selectedKey=0,dimension=0,term=0,detail,maskRow=0,lastInfoKey;
 const disposeViews=()=>{view?.dispose();comparison?.dispose();view=null;comparison=null;};
 const trace=()=>model.plan.lesson===5?dotTrace(model.a.actual,model.a.V,model.query,dimension,{actual:model.a.H.get(model.query,dimension)}):dotTrace(model.a.Q,model.a.KT,model.query,selectedKey,{actual:model.a.raw.get(model.query,selectedKey)});
 function selectionDetail(row,col){
  const {a,plan}=model,r=a.row(row);
  if(plan.lesson===3)return {title:`Query ${row} / Key ${col} · ${col>row?'未来位置':'允许访问'}`,body:`<div class="component-value"><small>缩放 Score → Mask 后</small><b>${num(r.scaled[col])} → ${num(r.masked[col])}</b></div><p>M[${row},${col}] = ${col>row?'−∞':'0'}；行是 Query，列是 Key。蓝框始终追踪 Query ${model.query}。</p>`};
  if(plan.lesson===4)return {title:`Query ${row} / Key ${col} · Softmax`,body:`<div class="component-value"><small>真实 Attention Weight</small><b>${num(r.actual[col]??0)}</b></div><p>Masked Score ${num(r.masked[col])}，减最大值 ${num(r.max)} → 指数 ${num(r.exp[col])} → 除以完整分母 ${num(r.denominator)}。本行独立归一化。</p>`};
  const t=trace();return {title:`${plan.lesson===2?'QKᵀ':'Attention × V'} · 局部计算`,body:`<p>${plan.lesson===2?`Q[${row},k] × K[${col},k]`:`A[${row},k] × V[k,${dimension}]`}；完整 ${t.n} 项。</p><div class="component-value"><small>完整局部复算 / 原始结果</small><b>${num(t.result)} / ${num(t.actual)}</b></div><p>只读查看，不改变模型输出。</p>`};
 }
 function info(){
  if(!model)return;
  const step=model.plan.lesson,key=[step,kind,scaled,selectedKey,dimension,term,maskRow,view?.state.col??0].join(':');
  if(key===lastInfoKey)return;lastInfoKey=key;
  root.querySelector('.guide-formula').innerHTML=step===5?valueFormula():step===4?softmaxFormula():slideFormula(step,scaled);
  if(![3,4,5].includes(step))root.querySelector('.guide-diagram').innerHTML=slideDiagram(model,{selectedKey,term,dimension,kind,scaled});
  if(step===2){const row=root.querySelector('.score-row'),item=row.querySelector('[aria-pressed=true]');row.scrollLeft=item.offsetLeft-row.offsetLeft-(row.clientWidth-item.offsetWidth)/2;}
  comparison?.update(selectedKey,step===3?maskRow:step===5?dimension:model.query);
  root.querySelector('.guide-result').innerHTML=step===5?valueNotes(model):step===4?softmaxNotes():slideExample(step===3?{...model,query:maskRow}:model,{trace,selectedKey,term,dimension,scaled,feature:view?.state.col??0});
 }
 function pick(row,col){
  onInterrupt();selectedKey=col;maskRow=row;detail=selectionDetail(row,col);info();
 }
 function draw(){
  disposeViews();lastInfoKey=null;
  const {a,query:q,plan}=model;
  if(plan.lesson===3)comparison=createAttentionComparison({root:root.querySelector('.guide-comparison'),model,key:selectedKey,onPick:({row,col})=>pick(row,col)});
  if(plan.lesson===4)comparison=createSoftmaxLesson({root:root.querySelector('.guide-comparison'),model,key:selectedKey,onPick:({row,col})=>pick(row,col)});
  if(plan.lesson===5)comparison=createValueLesson({root:root.querySelector('.guide-diagram'),model});
  if(plan.lesson===6){
   const source=matrix({id:'attention-output',name:`Attention Output · 位置 ${q} · 单头 H`,shape:[1,a.H.shape[1]],dtype:'真实运行时单头输出',get:(_,d)=>a.H.get(q,d)}),box=root.querySelector('.guide-canvas');
   box.innerHTML=matrixMarkup('guided-output',source,{vector:true});
   view=new VectorView(box.querySelector('.matrix-view'),source,{row:0,col:dimension},v=>{onInterrupt();dimension=v.state.col;detail={title:`Output[${q},${dimension}]`,body:`<div class="component-value"><small>真实单头输出分量</small><b>${num(a.H.get(q,dimension))}</b></div><p>完整 ${model.c.headDim} 维；之后经多头拼接、输出投影和残差进入后续计算。</p>`};info();onSelect();});
  }
  info();
 }
 return {
  get formula(){return root.querySelector('.guide-formula')?.textContent??'';},get detail(){return detail;},get selectedKey(){return selectedKey;},get dimension(){return dimension;},
  mount(args){
   disposeViews();model=args;const T=args.a.K.shape[0],{plan,c}=args;
   selectedKey=integer(args.key??args.query,0,T-1);dimension=integer(args.dim??dimension,0,c.headDim-1);term=0;scaled=true;detail=null;lastInfoKey=null;maskRow=args.query;
   if(plan.lesson===3)selectedKey=Math.min(T-1,args.query+1);
   if(plan.lesson===4)selectedKey=args.query;
   if(plan.lesson===5)term=selectedKey;
   root.innerHTML=`<div class="attention-guide" data-guide-step="${plan.lesson}"><h2>Attention · ${plan.lesson}/6 · ${esc(plan.title)}</h2><div class="guide-rule"><div class="guide-formula"></div><p class="guide-caption">${plan.lesson===5?VALUE_CAPTION+valueShape(args):plan.lesson===4?SOFTMAX_CAPTION:plan.lesson===2?SCORE_CAPTION:esc(plan.why)}${[1,2,4,5].includes(plan.lesson)?'':`<span class="slide-summary">${esc(plan.result)}</span>`}</p></div><div class="guide-visual"><div class="guide-diagram"></div><div class="guide-comparison"></div><div class="guide-canvas"></div>${plan.lesson===6?'<div class="attention-flow" aria-label="Attention 完整数据流"><span>Q/K/V</span> → <span>Score</span> → <span>Mask</span> → <span>Softmax</span> → <span>Weight × V</span> → <strong>Output</strong></div>':''}</div><output class="guide-result" aria-live="polite"></output></div>`;
   root.onclick=event=>{
    const b=event.target.closest('button');if(!b)return;event.stopPropagation();onInterrupt();
    if(b.dataset.slideKind){kind=b.dataset.slideKind;info();}
    if(b.dataset.slideKey!==undefined){selectedKey=+b.dataset.slideKey;detail=selectionDetail(args.query,selectedKey);info();}
    if(b.dataset.slideTerm!==undefined){term=+b.dataset.slideTerm;selectedKey=term;detail=selectionDetail(args.query,selectedKey);info();}
    if(b.dataset.valueDim!==undefined){dimension=integer(b.dataset.valueDim,0,c.headDim-1);info();}
    if(b.dataset.maskKey!==undefined)pick(args.query,+b.dataset.maskKey);
    if(b.hasAttribute('data-guide-scale')){scaled=!scaled;info();}
    if(b.hasAttribute('data-guide-dimensions')){detail={title:'完整投影与单头切片',body:`<p>完整 Q：[T,${c.tensors.q_proj[0]}] = ${c.heads}×${c.headDim}；完整 K/V：[T,${c.tensors.k_proj[0]}] / [T,${c.tensors.v_proj[0]}] = ${c.kvHeads}×${c.headDim}。当前选定头的一条 ${c.headDim} 维向量；GQA 让多组 Query 共享 KV。</p>`};onSelect();}
   };
   root.onchange=event=>{
    const t=event.target;
    if(t.matches('[data-guide-key],[data-softmax-key]'))pick(args.query,integer(t.value,0,T-1));
    if(t.matches('[data-guide-dim]')){onInterrupt();dimension=integer(t.value,0,c.headDim-1);info();}
   };
   draw();
  },
  // Attention has no animation timeline; navigation and selections render static data.
  paint(){},clear(){},
  dispose(){disposeViews();model=null;root.onclick=null;root.onchange=null;},
 };
}
