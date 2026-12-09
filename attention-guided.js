// A focused presentation over read-only runtime matrices; no model inference.
import {matrix,dotTrace,integer} from './tensor-data.js';
import {slideFormula,slideDiagram,slideExample,SLIDE_CSS} from './attention-slides.js';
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

export const GUIDED_CSS=BASE_GUIDED_CSS+SLIDE_CSS;

export function createGuidedAttention({root,onSelect,onInterrupt}){
  let view,model,kind='Q',phase='weight',scaled=true,masked=true,selectedKey=0,dimension=0,term=0,detail,lastInfoKey=null;
  const phaseNames={masked:'Masked Score',center:'稳定分数 s−max',exp:'指数 exp(s−max)',weight:'Attention Weight'};
  const disposeView=()=>{view?.dispose();view=null;};
  const data=()=>{const {a,query:q,plan}=model,r=a.row(q),d=dimension;
    if(plan.lesson===1)return {name:`${kind} · 位置 ${q} · 单头向量`,n:a[kind].shape[1],get:j=>a[kind].get(q,j)};
    if(plan.lesson===2)return {name:`Query ${q} 的一行 ${scaled?'Scaled Score':'Score'} · 列 = Key 位置`,n:a.raw.shape[1],get:j=>(scaled?r.scaled:r.raw)[j]};
    if(plan.lesson===3)return {name:`Query ${q} · ${masked?'Mask 后（未来为 −∞）':'Mask 前缩放分数'}`,n:r.masked.length,get:j=>(masked?r.masked:r.scaled)[j]};
    if(plan.lesson===4)return {name:`Query ${q} · ${phaseNames[phase]} · 同一行数据`,n:r.masked.length,probability:phase==='weight',get:j=>phase==='center'?r.masked[j]-r.max:phase==='exp'?r.exp[j]:phase==='weight'?(r.actual[j]??0):r.masked[j]};
    if(plan.lesson===5)return {name:`Query ${q} 的 Attention Weight · 输出维度 d=${d}`,n:r.masked.length,probability:true,get:j=>r.actual[j]??0};
    return {name:`Attention Output · 位置 ${q} · 单头 H`,n:a.H.shape[1],get:j=>a.H.get(q,j)};
  };
  const trace=()=>model.plan.lesson===5?dotTrace(model.a.actual,model.a.V,model.query,dimension,{actual:model.a.H.get(model.query,dimension)}):dotTrace(model.a.Q,model.a.KT,model.query,selectedKey,{actual:model.a.raw.get(model.query,selectedKey)});
  function info(){
    if(!model)return;const {plan,query:q,c,a}=model,r=a.row(q),j=integer(selectedKey,0,r.masked.length-1),result=root.querySelector('.guide-result');
    const infoKey=[plan.lesson,kind,phase,scaled,masked,selectedKey,dimension,term,view?.state.col??0].join(':');if(infoKey===lastInfoKey)return;lastInfoKey=infoKey;
    root.querySelector('.guide-formula').innerHTML=slideFormula(plan.lesson,scaled);
    root.querySelector('.guide-diagram').innerHTML=slideDiagram(model,{selectedKey,term,dimension,kind,scaled});
    result.innerHTML=slideExample(model,{trace,selectedKey,term,dimension,scaled,feature:view?.state.col??0});
    const range=root.querySelector('[data-guide-term]');if(range)range.value=term;const input=root.querySelector('[data-guide-key]');if(input)input.value=selectedKey;
    root.querySelectorAll('[data-guide-kind]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.guideKind===kind)));root.querySelectorAll('[data-guide-phase]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.guidePhase===phase)));
    if(view)root.querySelector('.guide-visual').dataset.sourceShape=JSON.stringify(view.source.shape);
  }
  function draw(){
    disposeView();const record=data(),source=matrix({id:'guided-row',name:record.name,shape:[1,record.n],probability:record.probability,dtype:'真实前向记录 / 明确标注的局部复算',get:(_,j)=>record.get(j)}),box=root.querySelector('.guide-canvas');
    box.innerHTML=matrixMarkup('guided',source,{vector:true});view=new VectorView(box.querySelector('.matrix-view'),source,{row:0,col:model.plan.lesson===1?0:model.plan.lesson===6?dimension:selectedKey},v=>{
      onInterrupt();if([2,3,4,5].includes(model.plan.lesson))selectedKey=v.state.col;
      const j=v.state.col;if(model.plan.lesson===5)term=j;if(model.plan.lesson===6)dimension=j;detail={title:`${source.name}[${j}]`,body:`<div class="component-value"><small>真实索引 ${j}</small><b>${num(source.get(0,j))}</b></div><p>${esc(record.name)}；完整维度 ${record.n}。${[2,3,4,5].includes(model.plan.lesson)?`Query 位置 ${model.query}，Key 位置 ${j}。`:''}</p>`};
      if(model.plan.lesson===2||model.plan.lesson===5){const t=trace();detail.body+=`<p>${model.plan.lesson===2?'Q[i,k] × K[j,k]':'A[i,k] × V[k,d]'} · 全部 ${t.n} 项 · 完整局部复算 ${num(t.result)} · 真实结果 ${num(t.actual)} · 差 ${num(t.difference)}</p>`;}
      info();onSelect();
    });const baseDraw=view.draw.bind(view);view.draw=()=>{baseDraw();if([2,3,4,5].includes(model.plan.lesson)){const range=box.querySelector('.matrix-range');range.textContent=range.textContent.replace('分量','Key 位置');}};view.draw();info();
  }
  return {
    get formula(){return root.querySelector('.guide-formula')?.textContent??'';},get detail(){return detail;},get selectedKey(){return selectedKey;},get dimension(){return dimension;},
    mount(args){disposeView();model=args;selectedKey=integer(args.key??selectedKey,0,args.a.raw.shape[1]-1);dimension=integer(args.dim??dimension,0,args.c.headDim-1);term=0;phase='weight';masked=true;scaled=true;detail=null;lastInfoKey=null;
      const {plan,c}=model;
      root.innerHTML=`<div class="attention-guide" data-guide-step="${plan.lesson}"><h2>Attention · ${plan.lesson}/6 · ${esc(plan.title)}</h2><div class="guide-rule"><div class="guide-formula"></div><p class="guide-caption">${esc(plan.why)}<span class="slide-summary">${esc(plan.result)}</span></p></div><div class="guide-visual">${plan.lesson===1?'<div class="guide-tabs"><button data-guide-kind="Q">Q 查询</button><button data-guide-kind="K">K 匹配</button><button data-guide-kind="V">V 内容</button></div>':''}<div class="guide-diagram"></div><div class="guide-canvas"></div></div><div class="guide-tools">${plan.lesson===1||plan.lesson===2||plan.lesson===5?'':plan.lesson===3?'<button data-guide-mask>对照 Mask 前 / 后</button>':plan.lesson===4?'<button data-guide-phase="masked">分数</button><button data-guide-phase="center">稳定化</button><button data-guide-phase="exp">指数</button><button data-guide-phase="weight">权重</button>':'<span class="guide-note">原始输入是当前 Token 已有表示；这个输出加入了上下文信息。</span>'}</div><output class="guide-result" aria-live="polite"></output><p class="guide-summary">${esc(plan.result)}</p></div>`;
      root.onclick=event=>{const b=event.target.closest('button');if(!b)return;event.stopPropagation();onInterrupt();if(b.dataset.guideKind||b.dataset.slideKind){kind=b.dataset.guideKind??b.dataset.slideKind;draw();}if(b.dataset.slideKey!==undefined){selectedKey=+b.dataset.slideKey;view.focusCell(0,selectedKey);info();}if(b.dataset.slideTerm!==undefined){term=+b.dataset.slideTerm;selectedKey=term;view.focusCell(0,term);info();}if(b.hasAttribute('data-guide-scale')){scaled=!scaled;draw();}if(b.hasAttribute('data-guide-mask')){masked=!masked;draw();}if(b.dataset.guidePhase){phase=b.dataset.guidePhase;draw();}if(b.hasAttribute('data-guide-dimensions')){detail={title:'完整投影与单头切片',body:`<p>完整 Q：[T,${c.tensors.q_proj[0]}] = ${c.heads}×${c.headDim}；完整 K/V：[T,${c.tensors.k_proj[0]}] / [T,${c.tensors.v_proj[0]}] = ${c.kvHeads}×${c.headDim}。当前只看选定头的一条 ${c.headDim} 维向量；GQA 让多组 Query 共享 KV。</p>`};onSelect();}};
      const change=event=>{const t=event.target;if(t.matches('[data-guide-key]')){onInterrupt();selectedKey=integer(t.value,0,model.a.raw.shape[1]-1);view.focusCell(0,selectedKey);info();}if(t.matches('[data-guide-dim]')){onInterrupt();dimension=integer(t.value,0,c.headDim-1);draw();}if(t.matches('[data-guide-term]')){onInterrupt();term=integer(t.value,0,trace().n-1);if(plan.lesson===5){selectedKey=term;view.focusCell(0,term);}info();}};root.onchange=change;root.oninput=e=>{if(e.target.matches('[data-guide-term]'))change(e);};draw();
    },
    paint(p){if(!view)return;const {plan,query:q}=model;
      if(plan.lesson===4){const next=['masked','center','exp','weight'][Math.min(3,Math.floor(p*4))];if(next!==phase){phase=next;draw();}}
      if(plan.lesson===2||plan.lesson===5){term=Math.min(trace().n-1,Math.floor(p*3));if(plan.lesson===5){selectedKey=term;view.focusCell(0,term);}info();}
      view.teaching=p===1?null:{row:0,col:view.state.col,progress:p,rowSweep:true,note:'真实数据的局部教学展示'};view.draw();
    },
    clear(){if(view){view.teaching=null;view.draw();}},
    dispose(){disposeView();model=null;root.onclick=null;root.onchange=null;root.oninput=null;},
  };
}
