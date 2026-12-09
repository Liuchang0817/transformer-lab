// Page 2 presentation only. Values come from the existing read-only attention matrices.
import {escapeHTML as esc} from './matrix-view.js';

const math=body=>`<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">${body}</math>`;
const number=x=>Number(x.toPrecision(4));
const mn=x=>`<mn>${number(x)}</mn>`;
const cell=(x,role,position,dim)=>`<span data-raw-value="${x}" data-role="${role}" data-position="${position}" data-dim="${dim}" title="真实值 ${x}">${number(x)}</span>`;
const tokenLabel=(model,j)=>model.lesson?.tokens.find(t=>t.position===j)?.label??`位置 ${j}`;

export const SCORE_CAPTION=`<span>当前 Query 与所有 Key 做点积，得到一行匹配分数。</span><span>K 每个 Token 一行特征；用 Kᵀ 对齐特征维。界面保留 Key 行，便于阅读。</span><span>dₖ 项累加放大数值波动；除以 √dₖ 稳定尺度，避免后续 Softmax 过于尖锐。</span>`;

export function scoreDiagram(model,selectedKey){
 const {a,c,query:q,head=0}=model,T=a.K.shape[0],dims=Array.from({length:Math.min(6,c.headDim)},(_,d)=>d),scores=a.row(q).scaled;
 const rows=[...new Set([selectedKey,...(model.lesson?.tokens.map(t=>t.position)??[]),0])].filter(j=>j>=0&&j<T).slice(0,5).sort((x,y)=>x-y);
 return `<div class="score-layout slide-operation" aria-label="一个 Query 与所有 Key 匹配，得到一行 Score">
  <section class="score-query score-panel"><strong>Query <i>qᵢ</i></strong><span class="score-token">「${esc(tokenLabel(model,q))}」· 位置 ${q}</span><small>Q${head+1} · RoPE 后</small><div class="score-query-values">${dims.map(d=>cell(a.Q.get(q,d),'Q',q,d)).join('')}<span aria-hidden="true">…</span></div><p>这里只展示前 ${dims.length} 个分量，完整向量维度为 ${c.headDim}。</p></section>
  <span class="score-arrow" aria-hidden="true">→</span>
  <section class="score-keys score-panel"><strong>Key 矩阵 <i>K</i> <small>共享 KV${a.kv+1} · RoPE 后</small></strong><div class="score-key-scroll"><table><thead><tr><th>Key</th>${dims.map(d=>`<th>d${d}</th>`).join('')}</tr></thead><tbody>${rows.map(j=>`<tr class="${j===selectedKey?'is-selected':''}"><th><button type="button" data-slide-key="${j}" aria-pressed="${j===selectedKey}" title="Key 位置 ${j}">${esc(tokenLabel(model,j))}</button></th>${dims.map(d=>`<td>${cell(a.K.get(j,d),'K',j,d)}</td>`).join('')}</tr>`).join('')}</tbody></table></div><p>运算使用 Kᵀ · ${rows.length}/${T} 行，前 ${dims.length}/${c.headDim} 维。</p></section>
  <span class="score-arrow" aria-hidden="true">→</span>
  <section class="score-output score-panel"><strong>Score <i>sᵢ</i> <small>1 × ${T}</small></strong><p>全部 ${T} 个 Key</p><div class="score-row" role="group" aria-label="完整的一行缩放后 Score，共 ${T} 项">${Array.from(scores,(s,j)=>`<button type="button" data-slide-key="${j}" aria-pressed="${j===selectedKey}" title="Query ${q} / Key ${j}"><span>${esc(tokenLabel(model,j))}</span>${cell(s,'Score',j,0)}</button>`).join('')}</div><p>横向查看全部 ${T} 项（含模板）。</p></section>
 </div>`;
}

export function scoreExample(model,selectedKey){
 const {a,query:q,c}=model,{raw,scaled}=a.row(q),j=selectedKey,token=model.lesson?.tokens.find(t=>t.position===j)?.label;
 const prefix=Array.from({length:Math.min(2,c.headDim)},(_,d)=>`<mrow><mo>(</mo>${mn(a.Q.get(q,d))}<mo>×</mo>${mn(a.K.get(j,d))}<mo>)</mo></mrow>`).join('<mo>+</mo>');
 return `<div class="score-example"><strong>与 Key ${j}${token?`「${esc(token)}」`:""} 的匹配</strong><div class="score-arithmetic">${math(`<mrow>${prefix}${c.headDim>2?'<mo>+</mo><mo>⋯</mo>':''}<mo>≈</mo>${mn(raw[j])}</mrow>`)}</div><div class="score-scale-results"><span>未缩放 · 原始点积 <b data-raw-value="${raw[j]}" data-role="RawScore" data-position="${j}">≈ ${number(raw[j])}</b></span><span aria-hidden="true">→</span><span>缩放后</span>${math(`<mrow><msub><mi>s</mi><mi>i,j</mi></msub><mo>≈</mo><mfrac>${mn(raw[j])}<msqrt><mn>${c.headDim}</mn></msqrt></mfrac><mo>≈</mo><mn data-raw-value="${scaled[j]}" data-role="Score" data-position="${j}">${number(scaled[j])}</mn></mrow>`)}</div><small>上式仅展开前两项，完整 ${c.headDim} 项参与；显示值已舍入。不缩放时分数幅度更大，后续 Softmax 更易过于尖锐。</small></div><div class="score-bottom"><p><strong>为什么这里只看一行？</strong>只追踪一个 Query；它与所有 Key 的匹配结果，构成完整 T × T Score 矩阵中的一行。</p><p><strong>接下来：</strong>加入 Causal Mask，理解哪些位置允许被关注。</p></div>`;
}

export const SCORE_CSS=`
body:has(.attention-guide[data-guide-step="2"]) .generation-dock{display:none}
.attention-lesson:has(.attention-guide[data-guide-step="2"]){gap:8px}
.attention-lesson:has(.attention-guide[data-guide-step="2"]) .attention-context{column-gap:12px;row-gap:8px}
.attention-lesson:has(.attention-guide[data-guide-step="2"]) .attention-context>h2{flex-basis:100%;margin:0 0 2px;font-size:26px;line-height:1.35;color:#182238}
.attention-lesson:has(.attention-guide[data-guide-step="2"]) .attention-case{display:inline;font-size:14px;color:#526078}
.attention-lesson:has(.attention-guide[data-guide-step="2"]) .attention-context>label:not(.attention-token-select){margin-left:auto}
.attention-lesson:has(.attention-guide[data-guide-step="2"]) [data-attention-inspect],.attention-lesson:has(.attention-guide[data-guide-step="2"]) [data-attention-mode]{display:none}
.attention-lesson:has(.attention-guide[data-guide-step="2"]) .attention-token-strip button[aria-pressed=true]{background:#ede5ff;color:#6638c3;border-color:#9d7be2;outline:2px solid #b39aea;font-weight:700}
.attention-guide[data-guide-step="2"]{grid-template-rows:auto minmax(0,1fr) auto;gap:12px}
.attention-guide[data-guide-step="2"]>h2{display:none}
.attention-guide[data-guide-step="2"] .guide-rule{grid-template-columns:220px minmax(0,1fr);gap:22px;padding:12px 18px;border-radius:10px;background:#f7f5fc}
.attention-guide[data-guide-step="2"] .guide-formula{font-size:36px}
.attention-guide[data-guide-step="2"] .guide-caption{font-size:15px;line-height:1.5;display:grid;gap:6px}
.attention-guide[data-guide-step="2"] .guide-caption>span{display:block;position:relative;padding-left:12px}
.attention-guide[data-guide-step="2"] .guide-caption>span:before{content:'•';position:absolute;left:0;color:#8860c7}
.attention-guide[data-guide-step="2"] .score-layout{display:grid;grid-template-columns:minmax(0,.8fr) 16px minmax(0,1.95fr) 16px minmax(0,1fr);align-items:center;gap:10px}
.attention-guide[data-guide-step="2"] .score-panel{min-width:0;border-radius:8px;padding:12px 10px;background:#faf9fd;border-top:3px solid #d7cdea}
.attention-guide[data-guide-step="2"] .score-panel>strong{display:block;font-size:16px;color:#4b3384;line-height:1.5}
.attention-guide[data-guide-step="2"] .score-panel small{font-size:12px;color:#657187;font-weight:400}
.attention-guide[data-guide-step="2"] .score-panel p{margin:8px 0 0;font-size:13px;line-height:1.5;color:#657187}
.attention-guide[data-guide-step="2"] .score-query{background:#f5f0fc;border-top-color:#8a62c7}
.attention-guide[data-guide-step="2"] .score-token{display:block;font-size:14px;margin:4px 0}
.attention-guide[data-guide-step="2"] .score-query-values{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px;margin:12px 0;font:13px/1.6 Consolas,monospace;color:#49367c}
.attention-guide[data-guide-step="2"] .score-query-values>span{white-space:nowrap;text-align:center}
.attention-guide[data-guide-step="2"] .score-query-values>span:last-child{grid-column:1/-1;line-height:1}
.attention-guide[data-guide-step="2"] .score-arrow{font-size:20px;color:#8e72bd;text-align:center}
.attention-guide[data-guide-step="2"] .score-keys{background:#f7faff;border-top-color:#5c91bd}
.attention-guide[data-guide-step="2"] .score-key-scroll{max-width:100%;overflow-x:auto;margin-top:6px}
.attention-guide[data-guide-step="2"] .score-keys table{border-collapse:collapse;width:100%;white-space:nowrap}
.attention-guide[data-guide-step="2"] .score-keys th,.attention-guide[data-guide-step="2"] .score-keys td{font:13px/1.5 Consolas,monospace;text-align:center;padding:2px 3px;border-bottom:1px solid #e9edf5}
.attention-guide[data-guide-step="2"] .score-keys th{font:12px/1.5 system-ui,sans-serif;color:#657187}
.attention-guide[data-guide-step="2"] .score-keys button{border:0;background:transparent;min-height:24px;padding:2px;font-size:13px;color:#35435d}
.attention-guide[data-guide-step="2"] .score-keys .is-selected{background:#ebe4fb;outline:1px solid #b5a0dc}
.attention-guide[data-guide-step="2"] .score-output{background:#f1f8f6;border-top-color:#6b9b8a}
.attention-guide[data-guide-step="2"] .score-row{display:flex;overflow-x:auto;max-width:100%;gap:6px;padding:8px 1px 10px;margin-top:6px;scrollbar-width:thin}
.attention-guide[data-guide-step="2"] .score-row button{flex:0 0 68px;display:flex;flex-direction:column;align-items:center;gap:5px;padding:6px 3px;border:1px solid transparent;background:#e6f1ec;color:#2d4e44}
.attention-guide[data-guide-step="2"] .score-row button>span:first-child{font-size:12px;white-space:nowrap;max-width:64px;overflow:hidden;text-overflow:ellipsis}
.attention-guide[data-guide-step="2"] .score-row [data-raw-value]{font:14px/1.5 Consolas,monospace}
.attention-guide[data-guide-step="2"] .score-row button[aria-pressed=true]{border-color:#9472cb;background:#eee6fa;color:#593595;outline:1px solid #b59cd9}
.attention-guide[data-guide-step="2"] .guide-result{display:grid;grid-template-columns:minmax(0,1fr);gap:10px;padding:0;border:0;background:none;font-family:inherit}
.attention-guide[data-guide-step="2"] .score-example{display:grid;grid-template-columns:auto minmax(0,1fr);gap:5px 18px;padding:12px 16px;border-radius:8px;background:#f7f5fc}
.attention-guide[data-guide-step="2"] .score-example>strong{font-size:15px;grid-row:1/3;align-self:center;max-width:180px}
.attention-guide[data-guide-step="2"] .score-arithmetic{min-width:0;overflow-x:auto}
.attention-guide[data-guide-step="2"] .score-arithmetic math{font-size:19px;margin:0}
.attention-guide[data-guide-step="2"] .score-scale-results{display:flex;align-items:center;gap:16px;flex-wrap:wrap;font-size:14px}
.attention-guide[data-guide-step="2"] .score-scale-results>b{font-family:Consolas,monospace}
.attention-guide[data-guide-step="2"] .score-scale-results math{font-size:20px;margin:0;color:#61429b}
.attention-guide[data-guide-step="2"] .score-example>small{grid-column:1/-1;font:12px/1.5 system-ui,sans-serif;color:#657187}
.attention-guide[data-guide-step="2"] .score-bottom{font:14px/1.6 system-ui,sans-serif;color:#536079}
.attention-guide[data-guide-step="2"] .score-bottom p{margin:0 0 4px}
.attention-guide[data-guide-step="2"] .score-bottom strong{color:#4b3384;margin-right:8px}
@media(min-width:761px) and (max-height:800px){
 .attention-lesson:has(.attention-guide[data-guide-step="2"]) .attention-context>h2{font-size:24px}
 .attention-guide[data-guide-step="2"]{gap:8px}
 .attention-guide[data-guide-step="2"] .guide-rule{padding:8px 12px;gap:16px}
 .attention-guide[data-guide-step="2"] .guide-caption{gap:3px}
 .attention-guide[data-guide-step="2"] .guide-formula{font-size:32px}
 .attention-guide[data-guide-step="2"] .score-panel{padding:8px}
 .attention-guide[data-guide-step="2"] .score-example{padding:8px 12px;gap:3px 14px}
 .attention-guide[data-guide-step="2"] .score-panel p{margin-top:5px}
 .attention-guide[data-guide-step="2"] .score-query-values{margin:8px 0;gap:1px}
 .attention-guide[data-guide-step="2"] .score-keys button{min-height:20px;padding:0}
 .attention-guide[data-guide-step="2"] .score-keys th,.attention-guide[data-guide-step="2"] .score-keys td{padding-block:1px}
}
@media(min-width:761px) and (max-width:1150px){
 .attention-guide[data-guide-step="2"] .guide-rule{grid-template-columns:150px minmax(0,1fr);gap:12px}
 .attention-guide[data-guide-step="2"] .score-layout{grid-template-columns:minmax(0,1.15fr) 12px minmax(0,1.9fr) 12px minmax(0,.9fr);gap:6px}
 .attention-guide[data-guide-step="2"] .score-example>strong{max-width:130px}
 .attention-guide[data-guide-step="2"] .score-keys td{font-size:12px;padding-inline:2px}
 .attention-guide[data-guide-step="2"] .score-arrow{font-size:18px}
}
@media(max-width:760px){
 .attention-lesson:has(.attention-guide[data-guide-step="2"]) .attention-context>h2{font-size:22px}
 .attention-lesson:has(.attention-guide[data-guide-step="2"]) .attention-context .attention-case{display:inline}
 .attention-guide[data-guide-step="2"]{height:auto;grid-template-rows:auto auto auto}
 .attention-guide[data-guide-step="2"] .guide-rule{grid-template-columns:1fr;gap:12px;padding:14px}
 .attention-guide[data-guide-step="2"] .guide-formula{font-size:34px}
 .attention-guide[data-guide-step="2"] .guide-caption{border:0;padding:0}
 .attention-guide[data-guide-step="2"] .score-layout{grid-template-columns:minmax(0,1fr);gap:8px}
 .attention-guide[data-guide-step="2"] .score-arrow{transform:rotate(90deg)}
 .attention-guide[data-guide-step="2"] .score-query-values{grid-template-columns:repeat(3,minmax(0,1fr))}
 .attention-guide[data-guide-step="2"] .score-example{grid-template-columns:minmax(0,1fr);padding:12px}
 .attention-guide[data-guide-step="2"] .score-example>strong{max-width:none;grid-row:auto}
 .attention-guide[data-guide-step="2"] .score-example>small{grid-column:1}
 .attention-guide[data-guide-step="2"] .score-scale-results{gap:8px}
}
`;
