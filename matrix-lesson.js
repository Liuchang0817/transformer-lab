// Teaching adapters over the existing MatrixView/MatrixMultiplication instances.
// All temporary values are explicit rendering overlays; sources stay read-only.
import {integer} from './tensor-data.js';
import {escapeHTML as esc,numberLabel as num} from './matrix-view.js';
import {rankedFor} from './computation-lesson.js';

export async function prepareMatrixLesson(plan){
  if(!this.active)throw new Error('当前阶段没有真实矩阵记录');
  const o=this.o,c=this.config;
  this.lessonAnchor??={row:o.stage===9?0:this.ui.row,col:this.ui.col,k:this.ui.k,position:o.row,embeddingId:this.ui.embeddingId,tab:this.ui.tab};
  const anchor=this.lessonAnchor;this.lessonPlan=plan;
  const targetTab=plan.tab==='aggregate'?'aggregate':plan.tab??this.ui.tab;
  let col=anchor.col,row=anchor.row;
  if(o.stage===3){const d=anchor.col%c.headDim;col=targetTab==='rope'?d:(targetTab==='Q'?o.head:Math.floor(o.head/(c.heads/c.kvHeads)))*c.headDim+d;if(targetTab==='rope')row=0;}
  if(o.stage===5&&targetTab==='softmax')col=integer(anchor.k,0,o.trace.ids.length-1);
  if(o.stage===1||o.stage===2||o.stage===7||o.stage===9||o.stage===3&&targetTab==='rope')row=0;
  const changed=this.ui.tab!==targetTab||o.stage===5&&(targetTab==='softmax'?this.scene.kind!=='softmax':this.scene.kind==='softmax');
  this.ui.tab=targetTab;this.ui.row=row;this.ui.col=col;this.ui.k=anchor.k;
  if(changed)this.mount();
  else {this.align();this.views.get('C').focusCell(this.ui.row,this.ui.col);this.traceReady=this.calculate(this.generation);}
  const generation=this.generation;
  if(this.scene.kind==='multiplication')await this.traceReady;
  if(this.scene.kind==='embedding')await this.scene.C.overview();
  if(!this.active||generation!==this.generation||this.lessonPlan!==plan)throw new Error('教学上下文已切换');
  if(this.traceError)throw new Error(this.traceError);
  if(['norm','rope','elementwise','softmax'].includes(this.scene.kind))for(const view of this.views.values())view.focusCell(this.ui.row,this.ui.col);
  if(this.scene.kind==='transpose'){this.views.get('A').focusCell(this.ui.col,this.ui.row);this.views.get('C').focusCell(this.ui.row,this.ui.col);}
  if(plan.effect==='pair'||plan.effect==='rotate'){
    const pair=this.ui.col%(c.headDim/2);
    this.lessonRope=await this.requestRope(anchor.position,pair);
    if(!this.active||generation!==this.generation||this.lessonPlan!==plan)throw new Error('教学上下文已切换');
  }
  const old=this.root.querySelector('.matrix-lesson-readout');
  if(!old){const el=this.root.ownerDocument.createElement('div');el.className='matrix-lesson-readout';el.setAttribute('aria-live','off');this.root.querySelector('.matrix-focus').after(el);}
  this.root.querySelector('.matrix-workbench').dataset.lessonStep=plan.step;
  this.lessonFrameKey=null;
  if(this.scene.record){
    const prefix=new Float64Array(this.scene.A.shape[1]+1);
    for(let d=0;d<prefix.length-1;d++){const x=this.scene.A.get(0,d);prefix[d+1]=prefix[d]+x*x;}
    this.lessonNormPrefix=prefix;
  }
  if(['pair','rotate'].includes(plan.effect)){
    this.root.querySelector('.matrix-calculation').innerHTML=`<div class="rope-lesson"><canvas width="400" height="220" class="rope-lesson-plane" aria-label="真实 Q/K 配对分量旋转"></canvas><p data-rope-lesson-values></p></div>`;
  }
  if(plan.effect==='silu'){
    this.root.querySelector('.matrix-calculation').insertAdjacentHTML('beforeend','<canvas width="400" height="180" class="silu-lesson-curve" aria-label="真实 Gate 值沿 SiLU 曲线变化"></canvas>');
  }
  if(o.stage===9&&['candidates','rank'].includes(plan.effect)){
    const candidates=rankedFor(o.trace.logits,o.round.config).slice(0,10),byId=[...candidates].sort((a,b)=>a.id-b.id);
    this.lessonRanking={candidates,byId};
    this.root.querySelector('.matrix-calculation').innerHTML=`<p class="learning-note">实际 Logits 最高的 10 个候选；完整词表仍在上方矩阵中。先按 ID 展示，再按真实分数排序。</p><div class="lesson-logit-ranking">${byId.map(r=>`<div data-ranked-id="${r.id}"><span>${o.tokenById(r.id)}</span><code>ID ${r.id}</code><b>${num(r.logit)}</b></div>`).join('')}</div>`;
  }
  const focusKey=['input','row','square','mean','rms','heads','concat'].includes(plan.effect)?'A':['weights','column'].includes(plan.effect)?'B':'C';
  this.emphasize(focusKey);
  // Keep the operation itself in the existing scroll viewport, including phones.
  const focus=['products','accumulate','pair','rotate','silu','candidates','rank'].includes(plan.effect)?this.root.querySelector('.matrix-calculation'):this.views.get(focusKey)?.full;
  const viewport=this.root.closest?.('.visualization-scroll');
  if(viewport&&focus){const v=viewport.getBoundingClientRect(),r=focus.getBoundingClientRect();if(r.top<v.top||r.bottom>v.bottom)viewport.scrollTop+=r.top-v.top-14;}
  const value=this.scene.C.get(this.ui.row,this.ui.col),trace=this.trace;
  const data={name:this.scene.name,row:this.ui.row,col:this.ui.col,actual:value,shape:this.scene.C.shape,n:trace?.n,trace,anchor};
  this.lessonData=data;return data;
}

export function paintMatrixLesson(plan,progress){
  if(!this.active||this.lessonPlan!==plan)return;
  const {scene:s,ui,lessonAnchor:anchor,trace:t}=this,phase=plan.effect;
  const start=integer(anchor.k,0,(t?.n??1)-1),last=Math.min((t?.n??1)-1,start+3),float=start+progress*(last-start+.999),k=integer(float,start,last);
  const computing=['products','accumulate'].includes(phase)&&t;
  const readout=this.root.querySelector('.matrix-lesson-readout');
  const revealed=Math.min(s.C.shape[1],Math.floor(progress*s.C.shape[1]));
  const frameKey=`${phase}:${computing?k:['mean','rms','denominator'].includes(phase)?revealed:''}:${progress===1}`;
  if(this.lessonFrameKey!==frameKey){
    this.lessonFrameKey=frameKey;
    if(computing){ui.k=k;this.paintTrace();}
    let text=`${plan.action} · ${s.name}`;
    if(computing)text=`局部计算演示 · k=${k}/${t.n-1}：${num(t.left[k])} × ${num(t.right[k])} = ${num(t.products[k])}；Σ₀…${k}=${num(t.prefix[k+1])}。窗口演示 ${start}–${last}，完整 ${t.n} 项可核对。`;
    if(phase==='result')text=`真实输出 [${ui.row},${ui.col}] = ${num(s.C.get(ui.row,ui.col))}；保留完整矩阵与计算来源。`;
    if(phase==='heads'||phase==='concat')text=`实际 ${this.config.heads} 个 Query Head、${this.config.kvHeads} 个 KV Head；每头 ${this.config.headDim} 维，隐藏宽度 ${this.config.width}。`;
    if(['square','mean','rms','normalize','gamma'].includes(phase)&&s.record){const d=ui.col,x=s.A.get(0,d);text=`局部计算演示 · x[${d}]=${num(x)}；x²=${num(x*x)}；完整均方=${num(s.record.meanSquare)}；除数=${num(s.record.divisor)}；γ[${d}]=${num(s.gamma[d])}；真实 y=${num(s.C.get(0,d))}`;}
    if(s.record&&phase==='mean')text=`局部计算演示 · 已累计完整向量的 ${revealed}/${s.A.shape[1]} 个平方项：Σ x²=${num(this.lessonNormPrefix[revealed])}；完整均方=${num(s.record.meanSquare)}。`;
    if(s.record&&phase==='rms')text=`局部计算演示 · 均方 ${num(s.record.meanSquare)} → RMS ${num(s.record.rms)} → 实际含 ε 除数 ${num(s.record.divisor)}；此步骤不会把 ε 加在根号外。`;
    if(s.attention&&['center','exponent','denominator','probability'].includes(phase)){const r=s.attention.row(ui.row),j=ui.col;text=`局部计算演示 · Query ${ui.row} / Key ${j}：s=${num(r.masked[j])}，max=${num(r.max)}，exp(s−max)=${num(r.exp[j])}，完整分母=${num(r.denominator)}，实际权重=${num(r.actual[j]??0)}`;}
    if(s.attention&&phase==='denominator'){const r=s.attention.row(ui.row),partial=r.exp.slice(0,revealed).reduce((a,b)=>a+b,0);text+=`；累加到 Key ${revealed-1}，当前指数和=${num(partial)}。`;}
    readout.textContent=text;
  }
  for(const [key,view] of this.views){
    const isA=key==='A',isB=key==='B',isC=key==='C';
    view.root.dataset.lessonActive=String(phase==='weights'?isB:phase==='input'||phase==='row'?isA:phase==='column'?isB:true);
    view.highlight=phase==='row'&&isA?{row:s.kind==='embedding'?s.embeddingId:ui.row}:phase==='column'&&isB?{col:ui.col}:computing?isA?{row:ui.row}:isB?{col:ui.col}:null:null;
    let valueAt;
    if(isA&&['square','mean','rms'].includes(phase))valueAt=(i,j,x)=>i===0&&(phase!=='square'||j<revealed)?x*x:x;
    if(isC&&s.record&&['normalize','gamma'].includes(phase))valueAt=(i,j,x)=>i===0?phase==='normalize'?j<revealed?s.A.get(0,j)/s.record.divisor:s.A.get(0,j):j<revealed?x:s.A.get(0,j)/s.record.divisor:x;
    if(isC&&computing)valueAt=(i,j,x)=>i===ui.row&&j===ui.col?(phase==='accumulate'?t.prefix[k+1]:t.products[k]):x;
    if(isC&&s.attention&&phase==='center')valueAt=(i,j,x)=>i===ui.row?s.attention.row(i).masked[j]-(j<revealed?s.attention.row(i).max:0):x;
    if(isC&&s.attention&&['exponent','denominator','probability'].includes(phase))valueAt=(i,j,x)=>i===ui.row?phase==='probability'?j<revealed?x:s.attention.row(i).exp[j]:phase==='denominator'||j<revealed?s.attention.row(i).exp[j]:s.attention.row(i).masked[j]-s.attention.row(i).max:x;
    if(isC&&phase==='scale')valueAt=(i,j,x)=>progress===1?x:s.A.get(i,j)/(1+(Math.sqrt(this.config.headDim)-1)*progress);
    if(isC&&phase==='mask')valueAt=(i,j,x)=>j>i&&j/s.C.shape[1]>progress?s.A.get(i,j):x;
    if(isC&&['merge','add','multiply'].includes(phase)&&progress<.65)valueAt=(i,j,x)=>i===ui.row&&j===ui.col?s.A.get(i,j):x;
    if(isC&&phase==='extract'&&progress<.65)valueAt=()=>NaN;
    view.teaching={progress,phase,row:isA&&s.kind==='embedding'?s.embeddingId:view.state.row,col:view.state.col,valueAt,
      note:valueAt?'局部计算演示覆盖层 · 原始张量不变':`教学：${plan.action}`,rowSweep:['row','matrix','input','extract','target','result','future','transpose','position','square','mean','rms','normalize','gamma','center','exponent','probability','denominator'].includes(phase),columnSweep:['column','weights'].includes(phase),travel:computing};
    if(this.lessonRope&&['pair','rotate'].includes(phase))view.teaching.pair=[this.lessonRope.pair,this.lessonRope.pair+this.config.headDim/2];
    if(isC&&phase==='mask')view.teaching.maskBefore=this.views.get('A').overviewData;
    view.draw();
  }
  if(phase==='keys'&&s.attention){const key=integer(progress*(s.attention.K.shape[0]-1),0,s.attention.K.shape[0]-1);this.views.get('B').teaching.row=key;this.views.get('B').highlight={col:key};this.views.get('B').draw();}
  if(phase==='heads'||phase==='concat'){
    const view=this.views.get('A');view.teaching.head=integer(progress*(this.config.heads-.001),0,this.config.heads-1);view.teaching.headDim=this.config.headDim;view.draw();
  }
  if(this.lessonRope&&['pair','rotate'].includes(phase))drawRope(this,phase==='rotate'?progress:0);
  if(phase==='silu')drawSilu(this,progress);
  if(this.lessonRanking&&['candidates','rank'].includes(phase)){
    for(const [i,r] of this.lessonRanking.byId.entries()){
      const rank=this.lessonRanking.candidates.findIndex(c=>c.id===r.id),el=this.root.querySelector(`[data-ranked-id="${r.id}"]`);
      el.style.transform=`translateY(${(rank-i)*32*(phase==='rank'?progress:0)}px)`;
    }
  }
  const root=this.root.querySelector('.matrix-workbench');root.dataset.lessonProgress=String(progress);root.dataset.lessonEffect=phase;
}
function drawRope(workbench,p){
  const {scene:s,lessonRope:r}=workbench,canvas=workbench.root.querySelector('.rope-lesson-plane');if(!canvas)return;
  const d=r.pair,half=workbench.config.headDim/2,q=[s.A.get(0,d),s.A.get(0,d+half)],k=[s.B.get(0,d),s.B.get(0,d+half)],theta=r.angle;
  const rotate=v=>p===1?null:[v[0]*Math.cos(theta*p)-v[1]*Math.sin(theta*p),v[0]*Math.sin(theta*p)+v[1]*Math.cos(theta*p)];
  const qq=rotate(q)??[s.C.get(0,d),s.C.get(0,d+half)],kk=rotate(k)??[s.D.get(0,d),s.D.get(0,d+half)];
  const ctx=canvas.getContext('2d');ctx.clearRect(0,0,400,220);
  // Separate labelled coordinate scales keep a small Q visible beside a large K.
  for(const [origin,input,output,color,label] of [[100,q,qq,'#6842ad','Q 紫 · 独立尺度'],[300,k,kk,'#b15b20','K 橙 · 独立尺度']]){
    const scale=76/Math.max(1e-9,Math.hypot(...input));
    ctx.strokeStyle='#d9dfe8';ctx.lineWidth=1;ctx.setLineDash([]);ctx.beginPath();ctx.moveTo(origin-88,110);ctx.lineTo(origin+88,110);ctx.moveTo(origin,24);ctx.lineTo(origin,202);ctx.stroke();
    const line=(v,color,dashed=false)=>{ctx.strokeStyle=color;ctx.lineWidth=dashed?1:3;ctx.setLineDash(dashed?[4,3]:[]);ctx.beginPath();ctx.moveTo(origin,110);ctx.lineTo(origin+v[0]*scale,110-v[1]*scale);ctx.stroke();};
    line(input,'#939baa',true);line(output,color);ctx.setLineDash([]);ctx.fillStyle=color;ctx.font='12px sans-serif';ctx.fillText(label,origin-86,16);
  }
  workbench.root.querySelector('[data-rope-lesson-values]').textContent=`位置 ${r.position} · 配对 [${d},${d+half}] · 等效旋转角 θ=${num(theta)} rad（mod 2π）；Q (${q.map(num)}) → (${qq.map(num)})；K (${k.map(num)}) → (${kk.map(num)})。Q/K 各用独立坐标尺度；中间轨迹为局部旋转演示，终点取真实 Q/K。`;
  canvas.dataset.progress=String(p);canvas.dataset.angle=String(theta);canvas.dataset.q=JSON.stringify(qq);canvas.dataset.k=JSON.stringify(kk);
}
function drawSilu(workbench,p){
  const canvas=workbench.root.querySelector('.silu-lesson-curve');if(!canvas)return;
  const g=workbench.scene.A.get(workbench.ui.row,workbench.ui.col),silu=x=>x/(1+Math.exp(-x)),lo=Math.min(-5,g),hi=Math.max(5,g),max=Math.max(5,silu(g));
  const point=x=>[(x-lo)/(hi-lo)*370+15,150-(silu(x)+1)/(max+1)*130],ctx=canvas.getContext('2d');ctx.clearRect(0,0,400,180);ctx.strokeStyle='#6842ad';ctx.lineWidth=2;ctx.beginPath();
  for(let i=0;i<=120;i++){const [x,y]=point(lo+(hi-lo)*i/120);i?ctx.lineTo(x,y):ctx.moveTo(x,y);}ctx.stroke();const [x,y]=point(g*p);ctx.fillStyle='#21765b';ctx.beginPath();ctx.arc(x,y,5,0,2*Math.PI);ctx.fill();canvas.dataset.progress=String(p);canvas.dataset.input=String(g*p);canvas.dataset.output=String(silu(g*p));
}
export function clearMatrixLesson(reset=false){
  for(const view of this.views.values()){view.teaching=null;delete view.root.dataset.lessonActive;view.draw();}
  this.root.querySelector?.('.matrix-lesson-readout')?.remove();
  const root=this.root.querySelector?.('.matrix-workbench');if(root){delete root.dataset.lessonStep;delete root.dataset.lessonProgress;delete root.dataset.lessonEffect;}
  this.lessonPlan=null;if(reset){this.lessonAnchor=null;this.lessonRope=null;this.lessonRanking=null;}
}
