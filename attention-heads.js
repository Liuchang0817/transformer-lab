// Page 6 only. All vectors are views of the same recorded Token/layer forward pass.
import {escapeHTML as esc} from './matrix-view.js';

const math=body=>`<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">${body}</math>`;
const sub=(name,index)=>`<msub><mi>${name}</mi><mi>${index}</mi></msub>`;
const output=head=>`<msubsup><mi>O</mi><mi>i</mi><mrow><mo>(</mo><mi>${head}</mi><mo>)</mo></mrow></msubsup>`;
const fmt=x=>x!==0&&(Math.abs(x)<.001||Math.abs(x)>=10000)?x.toExponential(2):String(Number(x.toPrecision(4)));
const cell=(x,role,d,tag='span',head='')=>`<${tag} data-raw-value="${x}" data-role="${role}" data-dim="${d}" ${head!==''?`data-head="${head}"`:''} title="真实值 ${x}">${fmt(x)}</${tag}>`;

export const HEADS_CAPTION='<span>不同 Head 学习不同子空间，单头不是完整结果；拼接后经可学习的输出投影融合、映射回隐藏维度，再通过残差与原始输入相加。</span>';
export function headsFormula(){
 return `<div class="mh-formulas">${math(`<mrow>${sub('H','i')}<mo>=</mo><mi mathvariant="normal">Concat</mi><mo>(</mo>${output('1')}<mo>,</mo>${output('2')}<mo>,</mo><mo>…</mo><mo>,</mo>${output('h')}<mo>)</mo></mrow>`)}${math(`<mrow>${sub('Y','i')}<mo>=</mo>${sub('H','i')}${sub('W','O')}</mrow>`)}${math(`<mrow>${sub('Z','i')}<mo>=</mo>${sub('X','i')}<mo>+</mo>${sub('Y','i')}</mrow>`)}</div>`;
}

export function headsRecord({record:r,c}){
 const concatWidth=c.heads*c.headDim,[outWidth,inWidth]=c.tensors.o_proj;
 if(!r||r.mixed?.length!==concatWidth||inWidth!==concatWidth||r.projected?.length!==outWidth||r.input?.length!==c.width||outWidth!==c.width||r.residual?.length!==c.width)return null;
 return {outputs:Array.from({length:c.heads},(_,h)=>r.mixed.subarray(h*c.headDim,(h+1)*c.headDim)),concat:r.mixed,projected:r.projected,input:r.input,residual:r.residual,concatWidth,inWidth,outWidth};
}

function pixels(values,role,head,globalOffset=0){
 const peak=Math.max(...Array.from(values,Math.abs));
 return Array.from(values,(x,d)=>`<span data-raw-value="${x}" data-role="${role}" data-head="${head}" data-dim="${d}" data-feature="${globalOffset+d}" title="Head ${head+1} · d${d} · 特征 ${globalOffset+d}：${x}" style="background-color:${x<0?`rgba(169,115,186,${.12+.65*(peak?Math.abs(x)/peak:0)})`:`rgba(77,142,182,${.12+.65*(peak?Math.abs(x)/peak:0)})`}"></span>`).join('');
}

export function headsDiagram(model){
 const {c,head=0}=model,data=headsRecord(model);
 if(!data)return '<p class="mh-unavailable">当前前向记录尚未提供完整的多头、输出投影和残差数据；不使用示例数值补齐。</p>';
 const {outputs,concatWidth,inWidth,outWidth,input,projected,residual}=data;
 return `<div class="mh-diagram"><section class="mh-parallel"><h3>① ${c.heads} 个 Query Heads 并行</h3><div class="mh-head-list">${outputs.map((v,h)=>`<button type="button" data-final-head="${h}" aria-pressed="${h===head}" title="Query Head ${h+1} → KV${Math.floor(h/(c.heads/c.kvHeads))+1}；独立的真实上下文输出"><span>Head ${h+1}</span><span class="mh-head-strip" style="--head-dim:${c.headDim}" aria-label="Head ${h+1} 的真实 ${c.headDim} 维输出">${pixels(v,'HeadOutput',h,h*c.headDim)}</span><small>${c.headDim} 维</small></button>`).join('')}</div></section>
 <span class="mh-stage-arrow" aria-hidden="true">→</span>
 <section class="mh-concat"><h3>② 沿特征维首尾拼接</h3><div class="mh-concat-shape">${c.heads} × ${c.headDim} = <b>${concatWidth} 维</b></div><div class="mh-concat-strip" style="--head-count:${c.heads}" aria-label="按 Query Head 顺序首尾连接的完整 ${concatWidth} 维向量">${outputs.map((v,h)=>`<button type="button" data-final-head="${h}" data-feature-start="${h*c.headDim}" data-feature-end="${(h+1)*c.headDim-1}" aria-pressed="${h===head}" title="Head ${h+1}：特征 ${h*c.headDim}–${(h+1)*c.headDim-1}" style="--head-dim:${c.headDim}">${pixels(v,'Concat',h,h*c.headDim)}</button>`).join('')}</div><p class="mh-concat-rule">连接而非求和；各 Head 的特征范围：</p><div class="mh-feature-ranges">${outputs.map((_,h)=>`<button type="button" data-final-head="${h}" aria-pressed="${h===head}"><b>H${h+1}</b><span>${h*c.headDim}–${(h+1)*c.headDim-1}</span></button>`).join('')}</div><p class="mh-gqa">GQA：${c.heads} Query / ${c.kvHeads} KV。拼接用 Query Heads，KV 共享不表示输出相同。</p></section>
 <span class="mh-stage-arrow" aria-hidden="true">→</span>
 <section class="mh-transform"><h3>③ 输出投影，再做残差融合</h3><div class="mh-residual-map"><div class="mh-projection-node" title="可学习的真实 o_proj 权重；采用行向量记法，W_O 是运行时 [输出,输入] 存储矩阵的转置。"><strong>W<sub>O</sub> · 输出投影</strong><span data-mh-projection-in="${inWidth}" data-mh-projection-out="${outWidth}">${inWidth} → ${outWidth}</span></div><span class="mh-map-arrow">→</span><div class="mh-y-node" data-raw-value="${projected[0]}" data-role="Projected" data-dim="0" title="真实投影结果前五项：${esc(Array.from(projected.subarray(0,5),fmt).join(', '))}"><strong>Yᵢ</strong><small>${outWidth} 维 · 投影结果</small></div><div class="mh-x-node"><strong>Xᵢ</strong><small>${c.width} 维 · 原始输入</small></div><span class="mh-bypass-arrow">────→</span><span class="mh-plus" aria-label="残差逐维相加">＋</span><span class="mh-map-arrow mh-to-z">→</span><div class="mh-z-node"><strong>Zᵢ</strong><small>${c.width} 维 · 子层输出</small></div></div><p class="mh-residual-note">Xᵢ 沿直接路径保留，与 Attention 变换结果 Yᵢ 相加。</p><div class="mh-before-after"><table aria-label="当前 Token 的 Attention 输入与子层输出前五个分量"><thead><tr><th>分量</th>${Array.from({length:Math.min(5,c.width)},(_,d)=>`<th>d${d}</th>`).join('')}</tr></thead><tbody><tr><th>输入 Xᵢ</th>${Array.from(input.subarray(0,5),(x,d)=>`<td>${cell(x,'ResidualInput',d)}</td>`).join('')}</tr><tr><th>输出 Zᵢ</th>${Array.from(residual.subarray(0,5),(x,d)=>`<td>${cell(x,'ResidualOutput',d)}</td>`).join('')}</tr></tbody></table></div><p class="mh-prefix-note">前五个分量 · 完整隐藏向量 ${c.width} 维；Xᵢ 为本层归一化前输入。</p></section></div>`;
}

export function headsNotes(model){
 if(model?.embeddedAttention)return '<p class="pf-compact-note">拼接沿特征维连接各 Head；输出投影融合多头信息，残差加回本层 Attention 的原始输入。得到更新表示 Zᵢ 后，返回同一次 Prefill 主画面。</p>';
 return `<div class="mh-notes"><p><strong>为什么需要多个 Head？</strong>从不同子空间学习上下文关系，分工不是预设的语义标签。</p><p><strong>为什么要拼接？</strong>连接各 Head 的特征，形成完整多头表示，不是求和。</p><p><strong>为什么投影与残差？</strong>投影融合多头信息；残差将原始输入与变换结果相加。</p></div><p class="mh-next">Zᵢ = Xᵢ + Yᵢ，Attention 子层已完成。下一步进入 FFN，对更新后的隐藏表示做进一步的非线性特征变换。</p>`;
}

export const HEADS_CSS=`
/* This presentation exists exclusively on guided Attention page 6. */
body:has(.attention-guide[data-guide-step="6"]) .generation-dock{display:none}
.attention-lesson:has(.attention-guide[data-guide-step="6"]){gap:8px}
.attention-lesson:has(.attention-guide[data-guide-step="6"]) .attention-context{gap:8px 12px}
.attention-lesson:has(.attention-guide[data-guide-step="6"]) .attention-context>h2{flex-basis:100%;margin:0 0 2px;font-size:26px;line-height:1.35;color:#182238}
.attention-lesson:has(.attention-guide[data-guide-step="6"]) .attention-context .attention-case{display:inline;font-size:14px;color:#526078}
.attention-lesson:has(.attention-guide[data-guide-step="6"]) .attention-context>label:not(.attention-token-select){margin-left:auto}
.attention-lesson:has(.attention-guide[data-guide-step="6"]) [data-attention-inspect]{display:none}
.attention-lesson:has(.attention-guide[data-guide-step="6"]) [data-attention-mode]{margin-left:0;border:0;background:transparent;color:#7b6a91}
.attention-lesson:has(.attention-guide[data-guide-step="6"]) .attention-token-strip button[aria-pressed=true]{background:#ede5ff;color:#6638c3;border-color:#9d7be2;outline:2px solid #b39aea;font-weight:700}
.attention-guide[data-guide-step="6"]{grid-template-rows:auto minmax(0,1fr) auto;gap:12px}
.attention-guide[data-guide-step="6"]>h2,.attention-guide[data-guide-step="6"] .guide-canvas,.attention-guide[data-guide-step="6"] .attention-flow{display:none}
.attention-guide[data-guide-step="6"] .guide-rule{grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);gap:24px;border-radius:10px;background:#f7f5fc;padding:10px 16px}
.attention-guide[data-guide-step="6"] .guide-formula{font-size:28px}
.attention-guide[data-guide-step="6"] .mh-formulas{display:grid;grid-template-columns:1fr 1fr;gap:6px 24px;align-items:center}
.attention-guide[data-guide-step="6"] .mh-formulas>math:first-child{grid-column:1/-1}
.attention-guide[data-guide-step="6"] .mh-formulas>math:not(:first-child){font-size:26px}
.attention-guide[data-guide-step="6"] .guide-caption{font-size:15px;line-height:1.55}
.attention-guide[data-guide-step="6"] .mh-diagram{display:grid;grid-template-columns:minmax(0,1fr) 16px minmax(0,1.05fr) 16px minmax(0,1.55fr);gap:10px;align-items:start}
.attention-guide[data-guide-step="6"] .mh-diagram section{min-width:0}
.attention-guide[data-guide-step="6"] .mh-diagram h3{font-size:15px;line-height:1.4;margin:0 0 8px;color:#523574}
.attention-guide[data-guide-step="6"] .mh-head-list{display:grid;gap:1px}
.attention-guide[data-guide-step="6"] .mh-head-list button{display:grid;grid-template-columns:52px minmax(0,1fr) 30px;align-items:center;gap:6px;min-height:19px;padding:1px 3px;font-size:12px;line-height:1.3;border:0;background:transparent;color:#667187}
.attention-guide[data-guide-step="6"] .mh-head-list button>span:first-child{white-space:nowrap}
.attention-guide[data-guide-step="6"] .mh-head-list small{font-size:11px;white-space:nowrap;color:#8b8498}
.attention-guide[data-guide-step="6"] .mh-head-strip{display:grid;grid-template-columns:repeat(var(--head-dim),minmax(0,1fr));height:11px;gap:0;border-radius:2px;overflow:hidden}
.attention-guide[data-guide-step="6"] .mh-head-list button[aria-pressed=true]{background:#eee4fc;box-shadow:inset 0 0 0 1px #a77bd8;color:#633295}
.attention-guide[data-guide-step="6"] .mh-stage-arrow{align-self:center;text-align:center;font-size:23px;color:#a084bd}
.attention-guide[data-guide-step="6"] .mh-concat-shape{font:22px/1.4 Cambria,serif;color:#66517c;text-align:center;margin:3px 0 10px}
.attention-guide[data-guide-step="6"] .mh-concat-shape b{color:#653797}
.attention-guide[data-guide-step="6"] .mh-concat-strip{display:grid;grid-template-columns:repeat(var(--head-count),minmax(0,1fr));gap:1px;padding:2px 0}
.attention-guide[data-guide-step="6"] .mh-concat-strip button{display:grid;grid-template-columns:repeat(var(--head-dim),minmax(0,1fr));height:24px;min-height:24px;padding:1px;border:1px solid #ddd1ec;background:#f1ebf8;border-radius:2px}
.attention-guide[data-guide-step="6"] .mh-concat-strip button[aria-pressed=true]{outline:2px solid #a26cd1;outline-offset:1px}
.attention-guide[data-guide-step="6"] .mh-concat-rule{font-size:13px;line-height:1.5;color:#7b6b89;margin:10px 0 5px}
.attention-guide[data-guide-step="6"] .mh-feature-ranges{display:grid;grid-template-columns:1fr 1fr;gap:2px 8px}
.attention-guide[data-guide-step="6"] .mh-feature-ranges button{display:flex;align-items:center;justify-content:space-between;padding:0 4px;min-height:16px;font:12px/1.3 Consolas,monospace;background:#faf8fd;border:0;border-radius:2px;color:#7b6d8f}
.attention-guide[data-guide-step="6"] .mh-feature-ranges button b{font-weight:400;font-size:11px}
.attention-guide[data-guide-step="6"] .mh-feature-ranges button[aria-pressed=true]{background:#ece0fb;box-shadow:inset 0 0 0 1px #ae8bd3;color:#623494}
.attention-guide[data-guide-step="6"] .mh-gqa{font-size:12px;line-height:1.5;color:#7d7389;margin:8px 0 0}
.attention-guide[data-guide-step="6"] .mh-residual-map{display:grid;grid-template-columns:minmax(84px,1.2fr) 18px minmax(62px,.85fr) 18px minmax(66px,.9fr);gap:23px 5px;align-items:center;text-align:center;padding-top:5px}
.attention-guide[data-guide-step="6"] .mh-residual-map>div{border-radius:5px;padding:7px 4px;background:#f4f0fa;min-width:0}
.attention-guide[data-guide-step="6"] .mh-residual-map strong{font-size:16px;line-height:1.4;display:block;color:#603889}
.attention-guide[data-guide-step="6"] .mh-residual-map small,.attention-guide[data-guide-step="6"] .mh-projection-node>span{display:block;font-size:12px;line-height:1.5;color:#80708d}
.attention-guide[data-guide-step="6"] .mh-projection-node{grid-column:1;grid-row:1}
.attention-guide[data-guide-step="6"] .mh-map-arrow{font-size:20px;color:#9d84b8}
.attention-guide[data-guide-step="6"] .mh-y-node{grid-column:3;grid-row:1;position:relative}
.attention-guide[data-guide-step="6"] .mh-y-node:after{content:'↓';position:absolute;bottom:-23px;left:calc(50% - 6px);font-size:21px;color:#9b81b8}
.attention-guide[data-guide-step="6"] .mh-x-node{grid-column:1;grid-row:2;background:#eef4fa!important}
.attention-guide[data-guide-step="6"] .mh-bypass-arrow{grid-column:2;grid-row:2;font-size:17px;white-space:nowrap;color:#8195af;overflow:visible;transform:translateX(-12px)}
.attention-guide[data-guide-step="6"] .mh-plus{grid-column:3;grid-row:2;font-size:25px;font-weight:600;color:#8d63b5;background:#efe5fa;border-radius:50%;width:34px;height:34px;justify-self:center;line-height:34px}
.attention-guide[data-guide-step="6"] .mh-to-z{grid-column:4;grid-row:2}
.attention-guide[data-guide-step="6"] .mh-z-node{grid-column:5;grid-row:2;background:#eae0f7!important}
.attention-guide[data-guide-step="6"] .mh-residual-note{font-size:13px;line-height:1.5;margin:9px 0;color:#796d83}
.attention-guide[data-guide-step="6"] .mh-before-after{overflow-x:auto;max-width:100%}
.attention-guide[data-guide-step="6"] .mh-before-after table{border-collapse:collapse;width:100%;white-space:nowrap}
.attention-guide[data-guide-step="6"] .mh-before-after th,.attention-guide[data-guide-step="6"] .mh-before-after td{text-align:center;padding:4px 3px;border-bottom:1px solid #eae5f1;font-size:12px;font-weight:400;color:#756584}
.attention-guide[data-guide-step="6"] .mh-before-after [data-raw-value]{font:13px/1.5 Consolas,monospace;color:#4c4660}
.attention-guide[data-guide-step="6"] .mh-before-after tr:last-child{background:#f0e8fa}
.attention-guide[data-guide-step="6"] .mh-prefix-note{font-size:12px;line-height:1.5;color:#8b7d96;margin:5px 0}
.attention-guide[data-guide-step="6"] .mh-residual-example math{font-size:16px;color:#75588e;margin:5px 0 0;max-width:100%;overflow-x:auto}
.attention-guide[data-guide-step="6"] .guide-result{display:grid;grid-template-columns:minmax(0,1fr);gap:8px;background:none;border:0;padding:0;font-family:inherit}
.attention-guide[data-guide-step="6"] .mh-notes{display:grid;grid-template-columns:1fr 1fr 1.3fr;gap:14px}
.attention-guide[data-guide-step="6"] .mh-notes p{font-size:14px;line-height:1.5;margin:0;padding:7px 10px;background:#faf8fd;border-left:2px solid #c5ace0;border-radius:4px;color:#657083}
.attention-guide[data-guide-step="6"] .mh-notes strong{display:block;font-size:15px;color:#62467f;margin-bottom:3px}
.attention-guide[data-guide-step="6"] .mh-next{font-size:13px;line-height:1.5;color:#79668d;margin:0}
@media(min-width:761px) and (max-height:800px){
 .attention-lesson:has(.attention-guide[data-guide-step="6"]) .attention-context>h2{font-size:24px}
 .attention-guide[data-guide-step="6"]{gap:8px}
 .attention-guide[data-guide-step="6"] .guide-rule{padding:6px 14px;gap:20px}
 .attention-guide[data-guide-step="6"] .guide-formula{font-size:26px}
 .attention-guide[data-guide-step="6"] .mh-formulas>math:not(:first-child){font-size:24px}
 .attention-guide[data-guide-step="6"] .mh-diagram h3{margin-bottom:5px}
 .attention-guide[data-guide-step="6"] .mh-head-list button{min-height:18px}
 .attention-guide[data-guide-step="6"] .mh-concat-rule{margin-top:6px}
 .attention-guide[data-guide-step="6"] .mh-feature-ranges button{min-height:16px}
 .attention-guide[data-guide-step="6"] .mh-gqa{margin-top:5px}
 .attention-guide[data-guide-step="6"] .mh-notes p{padding:6px 9px}
 .attention-guide[data-guide-step="6"] .mh-before-after th,.attention-guide[data-guide-step="6"] .mh-before-after td{padding-block:2px}
 .attention-guide[data-guide-step="6"] .mh-residual-map>div{padding-block:6px}
}
@media(min-width:761px) and (max-width:1150px){
 .attention-lesson:has(.attention-guide[data-guide-step="6"]) .attention-native{overflow:auto}
 .attention-guide[data-guide-step="6"]{height:auto;min-height:100%;grid-template-rows:auto auto auto}
 .attention-guide[data-guide-step="6"] .mh-diagram{grid-template-columns:minmax(0,1fr) 16px minmax(0,1fr);gap:14px 10px}
 .attention-guide[data-guide-step="6"] .mh-transform{grid-column:1/-1}
 .attention-guide[data-guide-step="6"] .mh-stage-arrow:nth-of-type(2){display:none}
 .attention-guide[data-guide-step="6"] .mh-residual-map{max-width:520px;margin:auto}
 .attention-guide[data-guide-step="6"] .guide-rule{grid-template-columns:minmax(0,1fr);gap:12px}
}
@media(max-width:760px){
 .attention-lesson:has(.attention-guide[data-guide-step="6"]) .attention-context>h2{font-size:22px}
 .attention-guide[data-guide-step="6"]{height:auto;grid-template-rows:auto auto auto}
 .attention-guide[data-guide-step="6"] .guide-rule{grid-template-columns:minmax(0,1fr);gap:12px;padding:12px}
 .attention-guide[data-guide-step="6"] .guide-formula{font-size:23px;overflow-x:auto}
 .attention-guide[data-guide-step="6"] .guide-caption{border:0;padding:0}
 .attention-guide[data-guide-step="6"] .mh-diagram{grid-template-columns:minmax(0,1fr);gap:14px}
 .attention-guide[data-guide-step="6"] .mh-stage-arrow{display:none}
 .attention-guide[data-guide-step="6"] .mh-head-list button{min-height:23px;font-size:13px}
 .attention-guide[data-guide-step="6"] .mh-feature-ranges button{min-height:24px}
 .attention-guide[data-guide-step="6"] .mh-notes{grid-template-columns:minmax(0,1fr);gap:8px}
 .attention-guide[data-guide-step="6"] .mh-residual-map{gap:23px 3px;grid-template-columns:minmax(76px,1.2fr) 16px minmax(60px,.85fr) 16px minmax(62px,.9fr)}
}
`;
