// Page 4 only: present the existing complete-row Softmax record without changing tensors.
import {escapeHTML as esc} from './matrix-view.js';

const fmt=x=>Number.isFinite(x)?Math.abs(x)>0&&(Math.abs(x)<.01||Math.abs(x)>=10000)?x.toExponential(2):String(Number(x.toPrecision(5))):x===-Infinity?'−∞':'∞';
const math=body=>`<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">${body}</math>`;
const sub=(name,index)=>`<msub><mi>${name}</mi><mi>${index}</mi></msub>`;
const score=index=>`<mover>${sub('s',index)}<mo>~</mo></mover>`;
const value=(x,role,j,tag='span')=>`<${tag} data-comparison-value="${x}" data-role="${role}" data-position="${j}" title="真实值 ${x}">${fmt(x)}</${tag}>`;
const scalar=x=>`<mn>${fmt(x)}</mn>`;
const token=(model,j)=>model.lesson?.tokens.find(t=>t.position===j)?.label;

export const SOFTMAX_CAPTION='<span>Softmax 将当前 Query 的一行匹配分数转换为注意力权重。</span><span>有效位置的权重之和为 1，被 Mask 的未来位置权重为 0。</span>';
export const softmaxFormula=()=>math(`<mrow>${sub('A','i')}<mo>=</mo><mi mathvariant="normal">Softmax</mi><mo>(</mo><mover>${sub('S','i')}<mo>~</mo></mover><mo>)</mo></mrow>`);

export function softmaxRowsMarkup(model,key){
 const {a,query:q}=model,r=a.row(q),T=a.K.shape[0],weights=Array.from({length:T},(_,j)=>r.actual[j]??0),peak=Math.max(...weights);
 const stages=[
  ['Masked','① Mask 后的 Score',math(score('i,j')),j=>r.masked[j]],
  ['Centered','② 减去本行最大值',math(`<mrow>${sub('x','i,j')}<mo>=</mo>${score('i,j')}<mo>−</mo>${sub('m','i')}</mrow>`),j=>r.masked[j]-r.max],
  ['Exp','③ 指数运算',math(`<mrow>${sub('e','i,j')}<mo>=</mo><mi mathvariant="normal">exp</mi><mo>(</mo>${sub('x','i,j')}<mo>)</mo></mrow>`),j=>r.exp[j]],
  ['A','④ 归一化 → 权重',math(`<mrow>${sub('a','i,j')}<mo>=</mo><mfrac>${sub('e','i,j')}<mrow><msub><mo>∑</mo><mi>k</mi></msub>${sub('e','i,k')}</mrow></mfrac></mrow>`),j=>weights[j]],
 ];
 return `<table class="softmax-stages" style="--key-count:${T}" aria-label="同一批 Key 的四阶段转换，完整 Query ${q} 行的局部窗口"><thead><tr><th scope="col">Query ${q} · Key 位置 →</th>${Array.from({length:T},(_,j)=>`<th scope="col"><button type="button" data-softmax-cell="${j}" aria-pressed="${j===key}" title="Key ${j}${token(model,j)?' · '+esc(token(model,j)):''}${j>q?' · 未来位置':''}">${j}</button></th>`).join('')}</tr></thead><tbody>${stages.map(([role,title,formula,get])=>`<tr data-softmax-stage="${role}"><th scope="row"><strong>${title}</strong>${formula.replace('display="block"','display="block" displaystyle="false"')}</th>${Array.from({length:T},(_,j)=>`<td><button type="button" data-softmax-cell="${j}" aria-pressed="${j===key}" aria-label="${esc(title)} · Key ${j}：${fmt(get(j))}" class="${j>q?'is-future':''}" ${role==='A'?`style="background-color:rgba(54,158,106,${.06+.32*(peak?weights[j]/peak:0)})"`:''}>${value(get(j),role,j)}</button></td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

export function softmaxKeyMarkup(model,key){
 const {a,query:q}=model,r=a.row(q),s=r.masked[key],center=s-r.max,weight=r.actual[key]??0;
 return `<h3>以当前选中的 Key 为例</h3><p class="softmax-key-context">Key ${key}${token(model,key)?' ·「'+esc(token(model,key))+'」':''}${key>q?' · 未来位置':''}</p><ol class="softmax-key-steps"><li><strong>原始分数 <small>（Mask 后）</small></strong>${math(`<mrow>${score('i,j')}<mo>${Number.isFinite(s)?'≈':'='}</mo>${value(s,'Masked',key,'mn')}</mrow>`)}</li><li><strong>减去最大值</strong><small class="softmax-row-maximum">mᵢ = maxⱼ s̃ᵢⱼ ≈ <span data-softmax-max="${r.max}">${fmt(r.max)}</span></small>${math(`<mrow>${scalar(s)}<mo>−</mo>${scalar(r.max)}<mo>${Number.isFinite(s)?'≈':'='}</mo>${value(center,'Centered',key,'mn')}</mrow>`)}</li><li><strong>指数运算</strong>${math(`<mrow><mi mathvariant="normal">exp</mi><mo>(</mo>${scalar(center)}<mo>)</mo><mo>${Number.isFinite(center)?'≈':'='}</mo>${value(r.exp[key],'Exp',key,'mn')}</mrow>`)}</li><li class="softmax-key-final"><strong>归一化 · 最终权重</strong>${math(`<mrow>${sub('a','i,j')}<mo>≈</mo><mfrac>${scalar(r.exp[key])}<mn data-softmax-denominator="${r.denominator}">${fmt(r.denominator)}</mn></mfrac><mo>≈</mo><mstyle mathbackground="#ede4fb">${value(weight,'A',key,'mn')}</mstyle></mrow>`)}</li></ol>`;
}

export function softmaxNotes(model){
 if(model?.embeddedAttention)return '<p class="pf-compact-note">减去最大值不改变分布，并避免指数溢出；归一化使用全部有效位置的指数和。Score 可为负、无须和为 1；Weight 非负且完整行和为 1，表示信息贡献比例。</p>';
 return `<div class="softmax-notes"><section><h3>为什么减去最大值？</h3><p>减去本行最大值不改变 Softmax 结果，但能避免指数运算时数值溢出。</p></section><section><h3>为什么要归一化？</h3><p>将所有有效位置的指数结果除以总和，使最终权重之和为 1。</p></section><section><h3>Score 与 Weight 有何不同？</h3><p><b>Score</b> 表示匹配分数，可为负，不要求和为 1。<br><b>Weight</b> 非负，表示信息贡献比例，有效位置之和为 1。</p></section></div><p class="softmax-meaning-note">Attention Weight 是信息贡献比例，不代表模型对某个词语语义重要性的绝对判断。</p>`;
}

export function createSoftmaxLesson({root,model,key,onPick}){
 const {a,query:q}=model,r=a.row(q),T=a.K.shape[0],sum=Array.from({length:T},(_,j)=>r.actual[j]??0).reduce((s,x)=>s+x,0);
 root.innerHTML=`<div class="softmax-lesson"><section class="softmax-row-lesson" aria-label="同一行的四个阶段"><div class="softmax-row-scroll" tabindex="0" aria-label="横向查看全部 Key，四阶段始终对齐">${softmaxRowsMarkup(model,key)}</div><p class="softmax-window-note"><span class="softmax-window-range"></span><span>完整分母：全部 ${Math.min(q+1,T)} 个有效位置的指数和 · 权重和 ≈ <b data-softmax-sum="${sum}">${sum.toFixed(6)}</b>；局部窗口不重新归一化。</span></p></section><aside class="softmax-key-example" aria-label="选中 Key 的完整 Softmax 计算"></aside></div>`;
 const scroll=root.querySelector('.softmax-row-scroll'),table=root.querySelector('.softmax-stages');
 function describeWindow(){
  const label=table.querySelector('th').getBoundingClientRect().width,w=table.querySelector('td').getBoundingClientRect().width;
  const first=Math.min(T-1,Math.floor(scroll.scrollLeft/w)),last=Math.min(T-1,Math.max(first,Math.ceil((scroll.scrollLeft+scroll.clientWidth-label)/w)-1));
  root.querySelector('.softmax-window-range').textContent=`完整 Query ${q} 行的局部窗口：Key ${first}–${last} / 共 ${T} 项（含模板）；可横向查看。`;
 }
 function update(col){
  for(const button of root.querySelectorAll('[data-softmax-cell]'))button.setAttribute('aria-pressed',String(+button.dataset.softmaxCell===col));
  root.querySelector('.softmax-key-example').innerHTML=softmaxKeyMarkup(model,col);
  const label=table.querySelector('th').getBoundingClientRect().width,w=table.querySelector('td').getBoundingClientRect().width;
  const visible=Math.max(1,Math.floor((scroll.clientWidth-label)/w));scroll.scrollLeft=Math.max(0,Math.min(T-visible,col-visible+3))*w;describeWindow();
 }
 const click=event=>{const b=event.target.closest('button[data-softmax-cell]');if(!b)return;event.stopPropagation();onPick({row:q,col:+b.dataset.softmaxCell});};
 scroll.addEventListener('scroll',describeWindow);root.addEventListener('click',click);
 const resize=new ResizeObserver(describeWindow);resize.observe(scroll);update(key);
 return {update,dispose(){resize.disconnect();scroll.removeEventListener('scroll',describeWindow);root.removeEventListener('click',click);}};
}

export const SOFTMAX_CSS=`
/* All layout changes below belong exclusively to guided Attention page 4. */
body:has(.attention-guide[data-guide-step="4"]) .generation-dock{display:none}
.attention-lesson:has(.attention-guide[data-guide-step="4"]){gap:8px}
.attention-lesson:has(.attention-guide[data-guide-step="4"]) .attention-context{gap:8px 12px}
.attention-lesson:has(.attention-guide[data-guide-step="4"]) .attention-context>h2{flex-basis:100%;margin:0 0 2px;font-size:26px;line-height:1.35;color:#182238}
.attention-lesson:has(.attention-guide[data-guide-step="4"]) .attention-context .attention-case{display:inline;font-size:14px;color:#526078}
.attention-lesson:has(.attention-guide[data-guide-step="4"]) .attention-context>label:not(.attention-token-select){margin-left:auto}
.attention-lesson:has(.attention-guide[data-guide-step="4"]) [data-attention-inspect]{display:none}
.attention-lesson:has(.attention-guide[data-guide-step="4"]) [data-attention-mode]{margin-left:0;border:0;background:transparent;color:#7b6a91}
.attention-lesson:has(.attention-guide[data-guide-step="4"]) .attention-token-strip button[aria-pressed=true]{background:#ede5ff;color:#6638c3;border-color:#9d7be2;outline:2px solid #b39aea;font-weight:700}
.attention-guide[data-guide-step="4"]{grid-template-rows:auto minmax(0,1fr) auto;gap:12px}
.attention-guide[data-guide-step="4"]>h2{display:none}
.attention-guide[data-guide-step="4"] .guide-rule{grid-template-columns:minmax(250px,.9fr) minmax(0,1.2fr);gap:24px;border-radius:10px;background:#f7f5fc;padding:16px 20px}
.attention-guide[data-guide-step="4"] .guide-formula{font-size:36px}
.attention-guide[data-guide-step="4"] .guide-caption{display:grid;gap:6px;font-size:15px;line-height:1.55}
.attention-guide[data-guide-step="4"] .guide-visual{justify-content:center}
.attention-guide[data-guide-step="4"] .softmax-lesson{display:grid;grid-template-columns:minmax(0,1fr) 280px;gap:18px;align-items:start}
.attention-guide[data-guide-step="4"] .softmax-row-lesson{min-width:0}
.attention-guide[data-guide-step="4"] .softmax-row-scroll{max-width:100%;overflow-x:auto;scrollbar-width:thin;--softmax-label-width:168px;--softmax-cell-width:72px}
.attention-guide[data-guide-step="4"] .softmax-stages{border-collapse:separate;border-spacing:0;table-layout:fixed;width:calc(var(--softmax-label-width) + var(--key-count)*var(--softmax-cell-width));margin:0}
.attention-guide[data-guide-step="4"] .softmax-stages th:first-child{position:sticky;left:0;z-index:2;width:var(--softmax-label-width);background:white;text-align:left;padding:3px 8px 3px 0}
.attention-guide[data-guide-step="4"] .softmax-stages td,.attention-guide[data-guide-step="4"] .softmax-stages th{width:var(--softmax-cell-width);padding:4px 2px;vertical-align:middle;text-align:center;border:0}
.attention-guide[data-guide-step="4"] .softmax-stages thead th{font-size:12px;color:#657187;font-weight:400}
.attention-guide[data-guide-step="4"] .softmax-stages th strong{display:block;color:#51357e;font-size:15px;line-height:1.4}
.attention-guide[data-guide-step="4"] .softmax-stages th math{font-size:17px;margin:2px 0 0;text-align:left;color:#695681}
.attention-guide[data-guide-step="4"] .softmax-stages th button{min-height:26px;padding:2px 4px;font-size:13px;border:0;background:white;width:100%;color:#647087}
.attention-guide[data-guide-step="4"] .softmax-stages td button{display:block;width:100%;min-height:43px;padding:7px 2px;background:#f5f2fa;border:0;border-radius:4px;font:14px/1.6 Consolas,monospace;color:#352c4b;white-space:nowrap}
.attention-guide[data-guide-step="4"] .softmax-stages td button.is-future{color:#7b8290}
.attention-guide[data-guide-step="4"] .softmax-stages button[aria-pressed=true]{box-shadow:inset 0 0 0 2px #9867d7;color:#6333a2}
.attention-guide[data-guide-step="4"] .softmax-stages th button[aria-pressed=true]{font-weight:700;box-shadow:none}
.attention-guide[data-guide-step="4"] .softmax-window-note{display:grid;gap:3px;margin:8px 0 0;color:#657187;font-size:12px;line-height:1.5}
.attention-guide[data-guide-step="4"] .softmax-window-note b{font-weight:500;color:#523a7b}
.attention-guide[data-guide-step="4"] .softmax-key-example{min-width:0;padding:12px 14px;border-radius:8px;background:#f8f6fc;border-top:3px solid #ab8cd8}
.attention-guide[data-guide-step="4"] .softmax-key-example h3{margin:0;font-size:16px;color:#3e2e63;line-height:1.5}
.attention-guide[data-guide-step="4"] .softmax-key-context{margin:2px 0 10px;color:#7b638e;font-size:13px}
.attention-guide[data-guide-step="4"] .softmax-key-steps{margin:0;padding-left:20px;display:grid;gap:9px}
.attention-guide[data-guide-step="4"] .softmax-key-steps li::marker{color:#8863b5;font-weight:600}
.attention-guide[data-guide-step="4"] .softmax-key-steps strong{font-size:14px;line-height:1.5;color:#433454}
.attention-guide[data-guide-step="4"] .softmax-key-steps small{font-size:12px;font-weight:400;color:#7d7389}
.attention-guide[data-guide-step="4"] .softmax-row-maximum{display:block;line-height:1.4;margin-top:2px}
.attention-guide[data-guide-step="4"] .softmax-key-steps math{font-size:18px;margin:4px 0 0;max-width:100%;overflow-x:auto;color:#514164}
.attention-guide[data-guide-step="4"] .softmax-key-final math{font-size:20px;color:#61349c}
.attention-guide[data-guide-step="4"] .softmax-key-final [data-role=A]{font-weight:700}
.attention-guide[data-guide-step="4"] .guide-result{display:grid;grid-template-columns:minmax(0,1fr);gap:6px;background:none;border:0;padding:0;font-family:inherit}
.attention-guide[data-guide-step="4"] .softmax-notes{display:grid;grid-template-columns:1fr 1fr 1.45fr;gap:16px}
.attention-guide[data-guide-step="4"] .softmax-notes section{padding:9px 12px;background:#f8f6fc;border-radius:6px;border-left:2px solid #c1a7e3}
.attention-guide[data-guide-step="4"] .softmax-notes h3{margin:0 0 5px;font-size:15px;line-height:1.4;color:#493365}
.attention-guide[data-guide-step="4"] .softmax-notes p{margin:0;font-size:14px;line-height:1.55;color:#566077}
.attention-guide[data-guide-step="4"] .softmax-meaning-note{margin:0;color:#706780;font-size:13px;line-height:1.5}
@media(min-width:761px) and (max-height:800px){
 .attention-lesson:has(.attention-guide[data-guide-step="4"]) .attention-context>h2{font-size:24px}
 .attention-guide[data-guide-step="4"]{gap:8px}
 .attention-guide[data-guide-step="4"] .guide-rule{padding:10px 16px}
 .attention-guide[data-guide-step="4"] .guide-caption{line-height:1.5;gap:4px}
 .attention-guide[data-guide-step="4"] .softmax-key-example{padding:8px 12px}
 .attention-guide[data-guide-step="4"] .softmax-key-context{margin-bottom:6px}
 .attention-guide[data-guide-step="4"] .softmax-key-steps{gap:5px}
 .attention-guide[data-guide-step="4"] .softmax-key-steps math{margin-top:2px}
 .attention-guide[data-guide-step="4"] .softmax-notes section{padding:7px 10px}
}
@media(min-width:761px) and (max-width:1150px){
 .attention-lesson:has(.attention-guide[data-guide-step="4"]) .attention-native{overflow:auto}
 .attention-guide[data-guide-step="4"]{height:auto;min-height:100%;grid-template-rows:auto auto auto}
 .attention-guide[data-guide-step="4"] .softmax-lesson{grid-template-columns:minmax(0,1fr) 250px;gap:12px}
 .attention-guide[data-guide-step="4"] .softmax-row-scroll{--softmax-label-width:156px}
 .attention-guide[data-guide-step="4"] .softmax-notes{gap:10px}
 .attention-guide[data-guide-step="4"] .guide-rule{grid-template-columns:minmax(200px,.8fr) minmax(0,1.2fr);gap:14px}
}
@media(max-width:760px){
 .attention-lesson:has(.attention-guide[data-guide-step="4"]) .attention-context>h2{font-size:22px}
 .attention-guide[data-guide-step="4"]{height:auto;grid-template-rows:auto auto auto}
 .attention-guide[data-guide-step="4"] .guide-rule{grid-template-columns:1fr;gap:12px;padding:14px}
 .attention-guide[data-guide-step="4"] .guide-formula{font-size:32px}
 .attention-guide[data-guide-step="4"] .guide-caption{border:0;padding:0}
 .attention-guide[data-guide-step="4"] .softmax-lesson{grid-template-columns:minmax(0,1fr)}
 .attention-guide[data-guide-step="4"] .softmax-row-scroll{--softmax-label-width:148px}
 .attention-guide[data-guide-step="4"] .softmax-notes{grid-template-columns:minmax(0,1fr);gap:8px}
 .attention-guide[data-guide-step="4"] .softmax-key-steps{grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px 18px}
 .attention-guide[data-guide-step="4"] .softmax-key-steps math{font-size:17px}
}
`;
