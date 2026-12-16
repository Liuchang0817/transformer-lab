// Guided page 5 only. Reuse the existing read-only A, V, H and dot-product trace.
import {dotTrace} from './tensor-data.js';
import {escapeHTML as esc} from './matrix-view.js';

const math=body=>`<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">${body}</math>`;
const sub=(name,index)=>`<msub><mi>${name}</mi><mi>${index}</mi></msub>`;
const fmt=(x,p=4)=>x!==0&&(Math.abs(x)<.001||Math.abs(x)>=10000)?x.toExponential(2):String(Number(x.toPrecision(p)));
const scalar=x=>`<mn>${fmt(x)}</mn>`;
const value=(x,role,position,dim=0,tag='span',precision=4)=>`<${tag} data-raw-value="${x}" data-role="${role}" data-position="${position}" data-dim="${dim}" title="真实值 ${x}">${fmt(x,precision)}</${tag}>`;
const label=(model,k)=>model.lesson?.tokens.find(t=>t.position===k)?.label??`位置 ${k}`;

export const VALUE_CAPTION='<span>Attention Weight 决定取多少，Value 提供取什么内容；所有可访问位置的 Value 按权重逐维相加，形成当前 Token 的新表示。</span>';
export const valueFormula=()=>`<div class="av-formulas">${math(`<mrow>${sub('o','i')}<mo>=</mo><munder><mo>∑</mo><mi>k</mi></munder>${sub('A','i,k')}${sub('V','k')}</mrow>`)}${math('<mrow><mi>O</mi><mo>=</mo><mi>A</mi><mi>V</mi></mrow>')}</div>`;
export const valueTrace=(model,dimension)=>dotTrace(model.a.actual,model.a.V,model.query,dimension,{actual:model.a.H.get(model.query,dimension)});

export function valueShape(model){const {a,c}=model,T=a.V.shape[0],D=c.headDim;return `<span class="av-caption-shape">${math(`<mrow>${sub('A','i,:')}<mo>[</mo><mn>1</mn><mo>×</mo><mn>${T}</mn><mo>]</mo><mo>×</mo><mi>V</mi><mo>[</mo><mn>${T}</mn><mo>×</mo><mn>${D}</mn><mo>]</mo><mo>=</mo>${sub('o','i')}<mo>[</mo><mn>1</mn><mo>×</mo><mn>${D}</mn><mo>]</mo></mrow>`)}</span>`;}

function vectorFlow(model,key,weights){
 const {a,c}=model,T=a.V.shape[0],start=Math.max(0,Math.min(T-3,key-1)),positions=Array.from({length:Math.min(3,T)},(_,i)=>start+i);
 return `<div class="av-vector-flow" aria-label="多个来源的 Value 分别乘权重，再汇总；此处仅示意部分来源和前三个分量">${positions.map(k=>{
  const dims=Array.from({length:Math.min(3,c.headDim)},(_,d)=>d),peak=Math.max(...dims.map(d=>Math.abs(a.V.get(k,d))));
  return `<div class="av-vector-source ${weights[k]===0?'av-flow-zero':''}"><span>${esc(label(model,k))}</span><div class="av-mini-vector" aria-label="来源 ${k} 的 Value 前三维">${dims.map(d=>`<span data-raw-value="${a.V.get(k,d)}" data-role="V" data-position="${k}" data-dim="${d}" title="V[${k},${d}] = ${a.V.get(k,d)}" style="background-color:rgba(52,153,111,${.1+.6*(peak?Math.abs(a.V.get(k,d))/peak:0)})"></span>`).join('')}</div><b>× ${fmt(weights[k])}</b></div>`;
 }).join('')}<small class="av-flow-rest">… 全部 ${T} 项逐维相加 ↓</small></div>`;
}

export function valueDiagram(model,key,dimension){
 const {a,c,query:q,head=0}=model,T=a.V.shape[0],D=c.headDim,t=valueTrace(model,dimension),dims=Array.from({length:Math.min(3,D)},(_,d)=>d);
 if(!dims.includes(dimension))dims.push(dimension);
 const weights=Array.from(t.left),peak=Math.max(...weights),color=k=>`rgba(136,91,196,${.06+.25*(peak?weights[k]/peak:0)})`;
 return `
 <div class="av-weight-band"><strong>Attention Weight <small>一行 · 取多少</small></strong><div class="av-weight-row" role="group" aria-label="当前 Query 的完整 Attention Weight 行，共 ${T} 项">${weights.map((w,k)=>`<button type="button" data-slide-term="${k}" aria-pressed="${k===key}" style="background-color:${color(k)}" title="来源位置 ${k}${k>q?' · 未来位置，权重为 0':''}"><small>${esc(label(model,k))}</small>${value(w,'A',k)}</button>`).join('')}</div></div>
 <div class="av-aggregation"><section class="av-source-matrix"><div class="av-table-scroll" tabindex="0" aria-label="按来源展开全部 ${T} 个位置的权重、Value 和贡献"><table class="av-source-table"><thead><tr><th rowspan="2">来源 Token</th><th rowspan="2">权重 Aᵢₖ</th><th colspan="${dims.length}" class="av-v-heading">× Value V · [${T}, ${D}]<small>KV${a.kv+1} · 每行是一个内容向量</small></th><th rowspan="2" class="av-product-heading">→ 加权贡献<small>Aᵢₖ × Vₖ,${dimension}</small></th></tr><tr>${dims.map(d=>`<th class="${d===dimension?'av-selected-dim':''}"><button type="button" data-value-dim="${d}" aria-pressed="${d===dimension}">d${d}</button></th>`).join('')}</tr></thead><tbody>${weights.map((w,k)=>`<tr data-value-row="${k}" class="${k===key?'av-selected-row ':''}${k>q?'av-future-row':''}"><th><button type="button" data-slide-term="${k}" aria-pressed="${k===key}" title="来源位置 ${k}">${esc(label(model,k))}${k===q?'<small>追踪</small>':k>q?'<small>未来</small>':''}</button></th><td class="av-weight-cell" style="background-color:${color(k)}">${value(w,'A',k)}</td>${dims.map(d=>`<td class="av-value-cell ${d===dimension?'av-selected-dim':''}">${value(a.V.get(k,d),'V',k,d)}</td>`).join('')}<td class="av-product-cell">${value(t.products[k],'Contribution',k,dimension)}</td></tr>`).join('')}</tbody></table></div><p class="av-window-note">完整 A[${T},${T}] × V[${T},${D}] → O[${T},${D}]。表内为局部 V 列；可滚动查看全部 ${T} 个来源位置，未来权重为 0。</p></section><div class="av-sum-arrow" aria-hidden="true">∑<small>全部位置</small>→</div><section class="av-output">${vectorFlow(model,key,weights)}<strong>单头 Output <i>oᵢ</i><small>[1, ${D}]</small></strong><div class="av-output-prefix" aria-label="真实单头输出的前五个分量">${Array.from({length:Math.min(5,D)},(_,d)=>`<button type="button" data-value-dim="${d}" aria-pressed="${d===dimension}">${value(a.H.get(q,d),'H',q,d,'span',3)}</button>`).join('')}<span title="当前选择 d${dimension}；完整计算见下方">…${dimension>=5?' d'+dimension:''}</span></div><p>前五个分量 · 完整输出 ${D} 维。</p></section></div>`;
}

export function valueCalculation(model,key,dimension){
 const t=valueTrace(model,dimension),D=model.c.headDim,q=model.query,indices=[...new Set([Math.max(0,key-1),key,Math.min(t.n-1,key+1)])].sort((a,b)=>a-b).slice(0,2);
 const terms=indices.map(k=>`<mrow><mo>(</mo>${scalar(t.left[k])}<mo>×</mo>${scalar(t.right[k])}<mo>)</mo></mrow>`).join('<mo>+</mo>');
 return `<div class="av-calculation"><label class="av-dimension-choice">输出维度 d <input data-guide-dim type="number" min="0" max="${D-1}" value="${dimension}" aria-label="选择输出维度"> 的加权和</label>${math(`<mrow>${sub('o',`i,${dimension}`)}<mo>=</mo>${indices[0]>0?'<mo>⋯</mo><mo>+</mo>':''}${terms}${indices.at(-1)<t.n-1?'<mo>+</mo><mo>⋯</mo>':''}<mo>≈</mo><mn data-raw-value="${t.actual}" data-role="SelectedOutput" data-position="${q}" data-dim="${dimension}">${fmt(t.actual,6)}</mn></mrow>`)}<small><span data-value-sum="${t.result}" data-value-output="${t.actual}" data-value-error="${t.difference}">仅展开来源位置 ${indices.join('、')}；完整 ${t.n} 项参与加权求和（未来权重为 0）。显示值已舍入，终点使用真实运行时输出。</span></small></div>`;
}

export function valueNotes(model){
 const D=model.c.headDim;
 if(model.embeddedAttention)return `<p class="pf-compact-note">每个输出维度都计算 A 的完整一行与 V 的一列；本头得到 ${D} 维上下文表示，交给多头拼接，不直接生成新 Token。</p>`;
 return `<div class="av-notes"><p><strong>为什么乘 Value？</strong>权重决定取多少，Value 提供实际内容。</p><p><strong>为什么得到向量？</strong>每个输出维度都做一次完整加权和，共 ${D} 维。</p><p><strong>这个输出是什么？</strong>它是当前 Token 融合上下文后的单头表示，之后进入多头拼接、Output Projection、Residual 和 FFN，并非生成的 Token。</p></div>`;
}

export function createValueLesson({root,model}){
 return {
  update(key,dimension){
   root.innerHTML=`<div class="av-lesson">${valueDiagram(model,key,dimension)}${valueCalculation(model,key,dimension)}</div>`;
   const weights=root.querySelector('.av-weight-row'),item=weights.querySelector('[aria-pressed=true]');
   const stride=item.offsetWidth+parseFloat(getComputedStyle(weights).columnGap||0);
   weights.scrollLeft=Math.max(0,Math.round((item.offsetLeft-weights.offsetLeft-(weights.clientWidth-item.offsetWidth)/2)/stride)*stride);
   const viewport=root.querySelector('.av-table-scroll'),row=viewport.querySelector(`[data-value-row="${key}"]`),head=viewport.querySelector('thead');
   viewport.scrollTop=Math.max(0,row.offsetTop-head.offsetHeight-row.offsetHeight);
  },
  dispose(){},
 };
}

export const VALUE_CSS=`
/* Every rule belongs to guided page 5; other pages and free exploration retain their layout. */
body:has(.attention-guide[data-guide-step="5"]) .generation-dock{display:none}
.attention-lesson:has(.attention-guide[data-guide-step="5"]){gap:8px}
.attention-lesson:has(.attention-guide[data-guide-step="5"]) .attention-context{gap:8px 12px}
.attention-lesson:has(.attention-guide[data-guide-step="5"]) .attention-context>h2{flex-basis:100%;margin:0 0 2px;font-size:26px;line-height:1.35;color:#182238}
.attention-lesson:has(.attention-guide[data-guide-step="5"]) .attention-context .attention-case{display:inline;font-size:14px;color:#526078}
.attention-lesson:has(.attention-guide[data-guide-step="5"]) .attention-context>label:not(.attention-token-select){margin-left:auto}
.attention-lesson:has(.attention-guide[data-guide-step="5"]) [data-attention-inspect]{display:none}
.attention-lesson:has(.attention-guide[data-guide-step="5"]) [data-attention-mode]{margin-left:0;border:0;background:transparent;color:#7b6a91}
.attention-lesson:has(.attention-guide[data-guide-step="5"]) .attention-token-strip button[aria-pressed=true]{background:#ede5ff;color:#6638c3;border-color:#9d7be2;outline:2px solid #b39aea;font-weight:700}
.attention-guide[data-guide-step="5"]{grid-template-rows:auto minmax(0,1fr) auto;gap:12px}
.attention-guide[data-guide-step="5"]>h2{display:none}
.attention-guide[data-guide-step="5"] .guide-rule{grid-template-columns:minmax(300px,.95fr) minmax(0,1.1fr);gap:24px;border-radius:10px;background:#f7f5fc;padding:10px 18px}
.attention-guide[data-guide-step="5"] .guide-formula{font-size:32px}
.attention-guide[data-guide-step="5"] .av-formulas{display:flex;justify-content:center;align-items:center;gap:22px}
.attention-guide[data-guide-step="5"] .av-formulas>math:last-child{font-size:26px;padding-left:18px;border-left:1px solid #dcd1ef}
.attention-guide[data-guide-step="5"] .guide-caption{font-size:15px;line-height:1.6}
.attention-guide[data-guide-step="5"] .av-caption-shape{display:block;margin-top:5px}
.attention-guide[data-guide-step="5"] .av-caption-shape math{font-size:19px;margin:0;color:#685280}
.attention-guide[data-guide-step="5"] .av-lesson{width:100%;min-width:0;display:grid;gap:9px}
.attention-guide[data-guide-step="5"] .av-shape-relation{display:flex;justify-content:space-between;align-items:center;gap:14px;color:#685280}
.attention-guide[data-guide-step="5"] .av-shape-relation math{font-size:20px;margin:0}
.attention-guide[data-guide-step="5"] .av-shape-relation small{font-size:12px;color:#657187}
.attention-guide[data-guide-step="5"] .av-weight-band{display:flex;align-items:center;gap:12px;min-width:0}
.attention-guide[data-guide-step="5"] .av-weight-band>strong{flex:0 0 156px;font-size:15px;color:#694395}
.attention-guide[data-guide-step="5"] .av-weight-band>strong small{display:block;font-size:12px;color:#7d718c;font-weight:400}
.attention-guide[data-guide-step="5"] .av-weight-row{display:flex;gap:5px;overflow-x:auto;scrollbar-width:thin;min-width:0;padding:2px 1px 5px}
.attention-guide[data-guide-step="5"] .av-weight-row button{flex:0 0 74px;border:0;padding:4px;border-radius:4px;display:flex;flex-direction:column;align-items:center;gap:3px;color:#614280}
.attention-guide[data-guide-step="5"] .av-weight-row small{font-size:12px;line-height:1.2;white-space:nowrap}
.attention-guide[data-guide-step="5"] [data-raw-value]{font:13px/1.5 Consolas,monospace;white-space:nowrap}
.attention-guide[data-guide-step="5"] .av-weight-row button[aria-pressed=true]{box-shadow:inset 0 0 0 2px #a17ad2}
.attention-guide[data-guide-step="5"] .av-aggregation{display:grid;grid-template-columns:minmax(0,1fr) 46px 224px;align-items:center;gap:12px}
.attention-guide[data-guide-step="5"] .av-source-matrix{min-width:0}
.attention-guide[data-guide-step="5"] .av-table-scroll{height:174px;overflow:auto;scrollbar-width:thin;position:relative}
.attention-guide[data-guide-step="5"] .av-source-table{width:100%;border-collapse:separate;border-spacing:0;text-align:center;white-space:nowrap}
.attention-guide[data-guide-step="5"] .av-source-table thead{position:sticky;top:0;z-index:2;background:white}
.attention-guide[data-guide-step="5"] .av-source-table th,.attention-guide[data-guide-step="5"] .av-source-table td{padding:2px 5px;border-bottom:1px solid #eceaf2;text-align:center;font-size:13px;line-height:1.4}
.attention-guide[data-guide-step="5"] .av-source-table th{color:#6b617c;font-weight:400}
.attention-guide[data-guide-step="5"] .av-source-table button{min-height:22px;padding:1px 4px;border:0;background:transparent;font-size:13px;color:#4f4164}
.attention-guide[data-guide-step="5"] .av-source-table tbody th button{display:flex;gap:5px;align-items:center;justify-content:center;width:100%}
.attention-guide[data-guide-step="5"] .av-source-table small{display:block;font-size:11px;font-weight:400;color:#7a8492}
.attention-guide[data-guide-step="5"] .av-source-table tbody th small{display:inline;font-size:10px;color:#8a6aa8}
.attention-guide[data-guide-step="5"] .av-v-heading{font-size:14px!important;background:#eef7f2;color:#387657!important;border-inline:1px solid #b7d2c5}
.attention-guide[data-guide-step="5"] .av-value-cell{background:#f4faf6;color:#315c48}
.attention-guide[data-guide-step="5"] .av-product-heading,.attention-guide[data-guide-step="5"] .av-product-cell{background:#f4effb;color:#6c4795}
.attention-guide[data-guide-step="5"] .av-selected-dim{background:#e4f1e9;box-shadow:inset 1px 0 #9bbda9,inset -1px 0 #9bbda9}
.attention-guide[data-guide-step="5"] .av-selected-row>th,.attention-guide[data-guide-step="5"] .av-selected-row>td{box-shadow:inset 0 1px #a486ce,inset 0 -1px #a486ce}
.attention-guide[data-guide-step="5"] .av-selected-row>th{color:#7042a4;background:#f1eafb}
.attention-guide[data-guide-step="5"] .av-future-row{color:#89929d}
.attention-guide[data-guide-step="5"] .av-window-note{font-size:12px;line-height:1.5;color:#6e7889;margin:5px 0 0}
.attention-guide[data-guide-step="5"] .av-sum-arrow{text-align:center;font-size:29px;line-height:1.2;color:#9376b3}
.attention-guide[data-guide-step="5"] .av-sum-arrow small{display:block;font-size:11px;line-height:1.6}
.attention-guide[data-guide-step="5"] .av-output{border-radius:8px;border-top:3px solid #ab8ad6;padding:10px 12px;background:#f6f1fc;min-width:0}
.attention-guide[data-guide-step="5"] .av-vector-flow{position:relative;padding-right:9px;margin-bottom:3px}
.attention-guide[data-guide-step="5"] .av-vector-flow:after{content:'';position:absolute;right:1px;top:9px;bottom:17px;width:6px;border:1px solid #ab91cf;border-left:0;border-radius:0 4px 4px 0}
.attention-guide[data-guide-step="5"] .av-vector-source{display:grid;grid-template-columns:49px minmax(0,1fr) auto;gap:4px;align-items:center;min-height:20px;margin-bottom:1px;font-size:12px;color:#667485}
.attention-guide[data-guide-step="5"] .av-vector-source>b{font:12px/1.5 Consolas,monospace;font-weight:400;color:#70528f}
.attention-guide[data-guide-step="5"] .av-mini-vector{display:flex;gap:2px;min-width:0;height:12px}
.attention-guide[data-guide-step="5"] .av-mini-vector>span{flex:1;border-radius:2px;min-width:0}
.attention-guide[data-guide-step="5"] .av-flow-zero{opacity:.55}
.attention-guide[data-guide-step="5"] .av-flow-rest{display:block;text-align:center;font-size:10px;line-height:1.3;color:#92849f}
.attention-guide[data-guide-step="5"] .av-output>strong{display:block;font-size:16px;color:#5a3b83;line-height:1.4}
.attention-guide[data-guide-step="5"] .av-output>strong small{font-size:12px;font-weight:400;display:inline;margin-left:6px;color:#7b6b8f}
.attention-guide[data-guide-step="5"] .av-output label{display:flex;align-items:center;justify-content:space-between;font-size:13px;color:#77628e;margin:4px 0}
.attention-guide[data-guide-step="5"] .av-output input{min-height:28px;width:56px;font-size:14px}
.attention-guide[data-guide-step="5"] .av-output-prefix{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:3px;margin-top:4px}
.attention-guide[data-guide-step="5"] .av-output-prefix button{display:flex;flex-direction:row;justify-content:center;gap:4px;align-items:center;min-height:26px;padding:2px;border:0;background:#eee7f7;color:#5c4a73}
.attention-guide[data-guide-step="5"] .av-output-prefix button small{font-size:10px;line-height:1.2;color:#8e80a0}
.attention-guide[data-guide-step="5"] .av-output-prefix button[aria-pressed=true]{box-shadow:inset 0 0 0 2px #9f78d1;background:#e8dcf8;color:#5f2e9b}
.attention-guide[data-guide-step="5"] .av-output-prefix>span{align-self:center;text-align:center;color:#a18bb8}
.attention-guide[data-guide-step="5"] .av-output-prefix .av-extra-dimension{display:flex;justify-content:center;align-items:center;gap:3px;font-size:12px;line-height:1.3;margin:0;color:#6a459a}
.attention-guide[data-guide-step="5"] .av-extra-dimension small{font-size:10px}
.attention-guide[data-guide-step="5"] .av-output p,.attention-guide[data-guide-step="5"] .av-extra-dimension{font-size:12px;line-height:1.5;color:#806b94;margin:6px 0 0}
.attention-guide[data-guide-step="5"] .av-calculation{display:grid;grid-template-columns:auto minmax(0,1fr);align-items:center;gap:3px 14px;padding:9px 12px;background:#f7f5fc;border-radius:6px;color:#645174}
.attention-guide[data-guide-step="5"] .av-calculation>strong{font-size:14px}
.attention-guide[data-guide-step="5"] .av-dimension-choice{display:flex;align-items:center;gap:5px;font-size:14px;color:#62487e;white-space:nowrap}
.attention-guide[data-guide-step="5"] .av-dimension-choice input{height:28px;min-height:28px;width:54px;font-size:14px;line-height:1.2;padding:2px 5px;box-sizing:border-box}
.attention-guide[data-guide-step="5"] .av-calculation math{font-size:19px;margin:0;max-width:100%;overflow-x:auto}
.attention-guide[data-guide-step="5"] .av-calculation [data-role=SelectedOutput]{font:inherit;font-weight:600}
.attention-guide[data-guide-step="5"] .av-calculation>small{grid-column:1/-1;font-size:12px;line-height:1.5;color:#7b7186}
.attention-guide[data-guide-step="5"] .guide-result{display:block;background:none;border:0;padding:0;font-family:inherit}
.attention-guide[data-guide-step="5"] .av-notes{display:grid;grid-template-columns:1fr 1fr 1.55fr;gap:16px}
.attention-guide[data-guide-step="5"] .av-notes p{font-size:14px;line-height:1.5;margin:0;color:#626b7d;padding:7px 10px;border-left:2px solid #c3ace1;background:#faf8fd;border-radius:4px}
.attention-guide[data-guide-step="5"] .av-notes strong{display:block;color:#644a83;font-size:15px;margin-bottom:3px}
@media(min-width:761px) and (max-height:800px){
 .attention-lesson:has(.attention-guide[data-guide-step="5"]) .attention-context>h2{font-size:24px}
 .attention-guide[data-guide-step="5"]{gap:8px}
 .attention-guide[data-guide-step="5"] .guide-rule{padding:6px 14px}
 .attention-guide[data-guide-step="5"] .guide-formula{font-size:30px}
 .attention-guide[data-guide-step="5"] .av-lesson{gap:6px}
 .attention-guide[data-guide-step="5"] .av-table-scroll{height:158px}
 .attention-guide[data-guide-step="5"] .av-output{padding:7px 10px}
 .attention-guide[data-guide-step="5"] .av-output-prefix button{min-height:26px}
 .attention-guide[data-guide-step="5"] .av-calculation{padding:5px 10px}
 .attention-guide[data-guide-step="5"] .av-weight-row button{padding:3px}
}
@media(min-width:761px) and (max-width:1150px){
 .attention-lesson:has(.attention-guide[data-guide-step="5"]) .attention-native{overflow:auto}
 .attention-guide[data-guide-step="5"]{height:auto;min-height:100%;grid-template-rows:auto auto auto}
 .attention-guide[data-guide-step="5"] .av-aggregation{grid-template-columns:minmax(0,1fr) 28px 190px;gap:8px}
 .attention-guide[data-guide-step="5"] .guide-rule{grid-template-columns:minmax(300px,.95fr) minmax(0,1fr);gap:16px}
 .attention-guide[data-guide-step="5"] .av-shape-relation{flex-wrap:wrap;gap:4px}
}
@media(max-width:760px){
 .attention-lesson:has(.attention-guide[data-guide-step="5"]) .attention-context>h2{font-size:22px}
 .attention-guide[data-guide-step="5"]{height:auto;grid-template-rows:auto auto auto}
 .attention-guide[data-guide-step="5"] .guide-rule{grid-template-columns:1fr;gap:10px;padding:12px}
 .attention-guide[data-guide-step="5"] .guide-caption{border:0;padding:0}
 .attention-guide[data-guide-step="5"] .av-shape-relation{flex-wrap:wrap;gap:5px}
 .attention-guide[data-guide-step="5"] .av-shape-relation math{font-size:18px;max-width:100%;overflow-x:auto}
 .attention-guide[data-guide-step="5"] .av-weight-band{flex-direction:column;align-items:stretch;gap:4px}
 .attention-guide[data-guide-step="5"] .av-weight-band>strong{flex-basis:auto}
 .attention-guide[data-guide-step="5"] .av-weight-band>strong small{display:inline;margin-left:8px}
 .attention-guide[data-guide-step="5"] .av-aggregation{grid-template-columns:minmax(0,1fr)}
 .attention-guide[data-guide-step="5"] .av-table-scroll{height:190px}
 .attention-guide[data-guide-step="5"] .av-sum-arrow{display:none}
 .attention-guide[data-guide-step="5"] .av-calculation{grid-template-columns:minmax(0,1fr)}
 .attention-guide[data-guide-step="5"] .av-output-prefix{grid-template-columns:repeat(3,minmax(0,1fr))}
 .attention-guide[data-guide-step="5"] .av-notes{grid-template-columns:minmax(0,1fr);gap:6px}
}
`;
