// Presentation of one completed Prefill record. No Worker execution or sampling.
import {attentionMatrices,dotTrace,integer} from './tensor-data.js';
import {journeyBreadcrumb} from './inference-journey.js';
import {escapeHTML as esc} from './matrix-view.js';

const fmt=x=>x!==0&&(Math.abs(x)<.0001||Math.abs(x)>10000)?x.toExponential(3):String(Number(x.toPrecision(5)));
const cell=(x,role,position,dim)=>`<code data-pf-value="${x}" data-pf-role="${role}" data-pf-position="${position}" data-pf-dim="${dim}" title="真实值 ${x}">${fmt(x)}</code>`;
const math=body=>`<math display="block">${body}</math>`;
const token=(o,p)=>String(o.tokenById(o.record.ids[p])).replace(/\s+/g,' ').trim()||'空白';

export function prefillAttentionRecord({record,config,view}){
 if(!record||record.cache?.phase!=='Prefill'||!config||record.rows.length!==record.ids.length||!record.rows.length)return null;
 const layerIndex=integer(view.layer??0,0,config.layers-1),T=record.ids.length,q=integer(view.row,0,T-1),h=integer(view.head,0,config.heads-1),d=integer(view.dim??0,0,config.headDim-1),a=attentionMatrices(record.rows,layerIndex,h,config,T),layer=record.rows[q].layers[layerIndex];
 if(layer.rms1.out.length!==config.width||layer.mixed.length!==config.heads*config.headDim)return null;
 const weights=a.row(q).actual,k=integer(view.key??Array.from(weights).indexOf(Math.max(...weights)),0,T-1),trace=dotTrace(a.actual,a.V,q,d,{actual:a.H.get(q,d)});
 return {T,q,h,d,k,layerIndex,a,weights,trace,input:layer.rms1.out,output:layer.mixed.subarray(h*config.headDim,(h+1)*config.headDim),layer};
}

export const PREFILL_STEP_FLOW=[
 ['RMSNorm 后的输入','三个真实投影，Q/K 再处理 RoPE','带位置信息的 Q、K 以及 V'],
 ['同一 Head 的真实 Q / K','只读复算点积、缩放（含未来对照）','一行未遮罩 Score'],
 ['只读复算的未遮罩分数','将当前 Query 之后的位置加 −∞','带因果约束的分数'],
 ['Mask 后的一行分数','稳定化、指数、全行归一化','当前 Query 的完整权重行'],
 ['当前权重行与共享 KV Head 的 V','按同一特征维度乘积累加','当前 Query Head 的上下文向量'],
 ['各个 Query Head 的真实输出','拼接、输出投影、正确的输入残差','当前层 Attention 子层的更新表示'],
];

export function prefillContextMarkup(o){
 const {record,config:c,view:v,lesson,question}=o,T=record?.ids.length??0,layer=v.layer??0;
 const q=integer(v.row??lesson?.tokens[0]?.position??0,0,Math.max(0,T-1));
 if(v.layerMode)return `<style>${PREFILL_CSS}</style><div class="pf-context pf-main-context" data-pf-record="${record.id}">${journeyBreadcrumb('prefill','Transformer Layer')}<div class="pf-context-title"><div><h1>Prefill · Transformer Layer</h1></div>${v.module?'<button type="button" data-pf-home data-pf-collapse>返回 Prefill 总览</button>':''}</div><p class="pf-subtitle">查看完整 Prompt 经过 Transformer 的计算过程，可选择任意一层深入学习。</p><dl class="pf-status"><div><dt>输入问题</dt><dd>${esc(question)}</dd></div><div><dt>Prompt Tokens</dt><dd>${T}</dd></div><div><dt>当前 Token</dt><dd>${esc(token(o,q))}<small>ID ${record.ids[q]}</small></dd></div><div><dt>Position</dt><dd>${q}</dd></div><div><dt>隐藏维度</dt><dd>${c.width}</dd></div></dl><div class="pf-tracking"><span>追踪</span>${lesson.tokens.map(t=>`<button type="button" data-pf-token="${t.position}" aria-pressed="${q===t.position}" title="真实 ID ${t.id} · Position ${t.position}">${esc(t.label)}</button>`).join('')}<label>完整位置 <select data-pf-position aria-label="追踪完整输入位置">${record.ids.map((id,p)=>`<option value="${p}" ${p===q?'selected':''}>${p} · ${esc(token(o,p))}</option>`).join('')}</select></label><label>Layer <select data-pf-layer-select aria-label="当前 Transformer Layer">${Array.from({length:c.layers},(_,i)=>`<option value="${i}" ${i===layer?'selected':''}>${i+1} / ${c.layers}</option>`).join('')}</select></label><label>Head <select data-pf-head aria-label="Prefill Query Head">${Array.from({length:c.heads},(_,h)=>`<option value="${h}" ${h===v.head?'selected':''}>Q${h+1} → KV${Math.floor(h/(c.heads/c.kvHeads))+1}</option>`).join('')}</select></label><small>记录 #${record.id} · Prefill 已完成 · 只读查看</small></div></div>`;

 return `<style>${PREFILL_CSS}</style><div class="pf-context" data-pf-record="${record?.id??''}"><div class="pf-context-title"><div><span class="pf-eyebrow">推理可视化试点 · 同一次输入</span><h1>Prefill <span>${v.layerMode?'· Transformer Layer':'第'+(layer+1)+'层 Attention'}${v.open?' · 计算回放':''}</span></h1></div>${v.layerMode&&v.module?'<button type="button" data-pf-home data-pf-collapse>返回 Layer 总览</button>':v.open?'<button type="button" data-pf-collapse>收起计算 · 返回主画面</button>':''}</div><div class="pf-context-line"><strong>输入「${esc(question)}」</strong><span>输入记录 #${record?.id??'—'}</span><span>Prefill · 第 ${layer+1} / ${c?.layers??'—'} 层</span><span>完整输入 ${T||'—'} Tokens（含聊天模板）</span><span>已完成记录 · 只读回放</span>${v.layerMode?`<span>模型：${esc(o.modelName)} · 当前 Token ID ${record.ids[q]} · Position ${q}</span>`:''}</div><div class="pf-tracking"><span>追踪 Token</span>${(lesson?.tokens??[]).map(t=>`<button type="button" data-pf-token="${t.position}" aria-pressed="${q===t.position}" title="真实 ID ${t.id} · 完整序列位置 ${t.position}">${esc(t.label)}<small>位置 ${t.position}</small></button>`).join('')}<label>完整序列位置 <select data-pf-position aria-label="追踪完整输入位置">${(record?.ids??[]).map((id,p)=>`<option value="${p}" ${p===q?'selected':''}>${p} · ${esc(token(o,p))}</option>`).join('')}</select></label>${v.layerMode?`<label>Layer <select data-pf-layer-select aria-label="当前 Transformer Layer">${Array.from({length:c.layers},(_,i)=>`<option value="${i}" ${i===layer?'selected':''}>${i+1} / ${c.layers}</option>`).join('')}</select></label>`:''}<label>Query Head <select data-pf-head aria-label="Prefill Query Head">${Array.from({length:c?.heads??0},(_,h)=>`<option value="${h}" ${h===v.head?'selected':''}>Q${h+1} → KV${Math.floor(h/(c.heads/c.kvHeads))+1}</option>`).join('')}</select></label></div></div>`;
}

export function renderPrefillAttention(o){
 const m=prefillAttentionRecord(o);
 if(!m)return '<section class="pf-overview"><p role="status">等待本次输入的第一层真实 Attention 记录。</p></section>';
 const {config:c,record,view:v}=o,{T,q,h,d,k,a,weights,trace,input,output}=m;
 const rows=[...new Set([k,q,0,Math.min(T-1,q+1)])].sort((a,b)=>a-b),dims=[...new Set([0,1,d])],prefix=Array.from({length:Math.min(5,input.length)},(_,i)=>i);
 return `<article class="pf-overview" data-pf-ready="true" data-pf-layer="${v.layer??0}" data-pf-row="${q}" data-pf-head="${h}" data-pf-key="${k}" data-pf-dim="${d}" data-pf-record="${record.id}">
 <div class="pf-location"><span>第 ${(v.layer??0)+1} 层输入 → RMSNorm</span><b>Attention · 当前</b><span>→ 残差 → FFN → …</span><small>层内位置提示</small></div>
 <div class="pf-main-title"><div><h2>从允许访问的位置，汇总当前 Token 所需的信息</h2><p>Query「${esc(token(o,q))}」· 完整序列位置 ${q} · 可访问 Key 0–${q} · Q${h+1} 共享 KV${a.kv+1}</p></div><button type="button" class="pf-expand" data-pf-expand>展开这一步的计算 <span>↗</span></button></div>
 <div class="pf-canvas" aria-label="Attention 输入、权重与 Value 乘积、上下文输出">
  <section class="pf-input"><h3>① Attention 输入 <i>x̂ᵢ</i></h3><p>RMSNorm 后 · ${c.width} 维</p><div class="pf-vector">${prefix.map(i=>`<div><small>d${i}${i===prefix.length-1?' …':''}</small>${cell(input[i],'Input',q,i)}</div>`).join('')}</div><p class="pf-subnote">仅展示前 ${prefix.length}/${c.width} 个分量。接下来用于 Q/K/V 投影。</p></section>
  <section class="pf-aggregation"><div class="pf-weight-heading"><h3>② 当前 Query 的完整权重行 Aᵢ</h3><small>${T} 项 · 未来权重为 0</small></div><div class="pf-weight-row" role="group" aria-label="完整 ${T} 个 Key 位置的真实注意力权重">${Array.from({length:T},(_,j)=>{const w=weights[j]??0;return `<button type="button" data-pf-key="${j}" aria-pressed="${j===k}" class="${j>q?'pf-future':''}" style="--weight:${Math.min(1,w)*.7+.12}" title="Key ${j} · ${esc(token(o,j))} · ${j>q?'未来，不可访问':'允许访问'}"><small>Key ${j}${j>q?' · 未来':''}</small><span>${esc(token(o,j)).slice(0,8)}</span>${cell(w,'Weight',j,0)}</button>`;}).join('')}</div>
  <div class="pf-pair-heading"><strong>选中输出 oᵢ[${d}]，对应 Aᵢ 行 × V 的第 ${d} 列</strong><label>输出维度 <input type="number" data-pf-dimension min="0" max="${c.headDim-1}" value="${d}" aria-label="单头输出维度"></label></div><table class="pf-products"><thead><tr><th>Key / 来源</th><th class="pf-weight-column">Aᵢ 行中的权重</th>${dims.map(j=>`<th class="${j===d?'pf-column-selected':''}">V[:,${j}]</th>`).join('')}<th class="pf-product-column">逐项乘积</th></tr></thead><tbody>${rows.map(j=>`<tr class="${j===k?'pf-key-selected ':''}${j>q?'pf-future':''}"><th><button type="button" data-pf-key="${j}" aria-pressed="${j===k}">${j} · ${esc(token(o,j))}</button></th><td class="pf-weight-column">${cell(weights[j]??0,'Weight',j,0)}</td>${dims.map(x=>`<td class="${x===d?'pf-column-selected':''}">${cell(a.V.get(j,x),'Value',j,x)}</td>`).join('')}<td class="pf-product-column">${cell(trace.products[j],'Product',j,d)}</td></tr>`).join('')}</tbody></table><p class="pf-subnote">表格截取 ${rows.length}/${T} 个位置、${dims.length}/${c.headDim} 个 V 特征。高亮列与右侧输出同步，所有 ${T} 项参与完整求和。</p></section>
  <section class="pf-output"><h3>③ 上下文向量 oᵢ</h3><p>Q${h+1} · 前 5 / ${c.headDim} 维</p><div class="pf-vector">${Array.from({length:Math.min(5,c.headDim)},(_,i)=>`<button type="button" data-pf-dimension-pick="${i}" aria-pressed="${i===d}"><small>d${i}${i===Math.min(5,c.headDim)-1?' …':''}</small>${cell(output[i],'Output',q,i)}</button>`).join('')}</div><div class="pf-selected-output"><small>当前输出元素 · d${d}</small>${cell(output[d],'SelectedOutput',q,d)}</div><p class="pf-subnote">后续：${c.heads} 头拼接、投影 → ${c.width} 维（第 6 步）。</p></section>
 </div>
 <div class="pf-sum"><div>${math(`<mrow><msub><mi>o</mi><mi>i</mi></msub><mo>=</mo><msub><mi>A</mi><mi>i</mi></msub><mi>V</mi></mrow>`)}</div><div><span>Key ${k} 的贡献</span>${cell(weights[k]??0,'FactorA',k,d)} × ${cell(a.V.get(k,d),'FactorV',k,d)} = ${cell(trace.products[k],'SelectedProduct',k,d)}<p>完整 ${T} 项之和 ≈ ${cell(trace.result,'ReplaySum',q,d)} · 运行时输出 ${cell(trace.actual,'RuntimeSum',q,d)}</p></div></div>
 <p class="pf-core">这个 Token 根据注意力权重，从因果遮罩允许的位置汇总 Value，得到包含上下文的新表示。权重表示数值贡献比例，不代表自然语言思考。</p>
 </article>`;
}

export const PREFILL_CSS=`
/* Preserve the pilot layout; colors inherit the original light workbench theme. */
body:has(#lab[data-prefill-pilot=true]) #header-context{display:none}
#lab[data-prefill-pilot=true]{grid-template-columns:220px minmax(0,1fr)}
#lab[data-prefill-pilot=true][data-nav=collapsed]{grid-template-columns:58px minmax(0,1fr)}
#lab[data-prefill-pilot=true] .attention-nav-pages,#lab[data-prefill-pilot=true] .attention-compute-routes{display:none}
#lab[data-prefill-pilot=true] .workspace-heading,#lab[data-prefill-pilot=true] .workspace-options,#lab[data-prefill-pilot=true] #transport-explanation,#lab[data-prefill-pilot=true] .generation-dock,#lab[data-prefill-pilot=true] .scene-footnote{display:none}
#lab[data-prefill-pilot=true] .central-workspace{overflow:hidden}
#lab[data-prefill-pilot=true] #stage-input-context{display:block;padding:14px 22px 0;flex:none}
#lab[data-prefill-pilot=true] .visualization-scroll{display:block;flex:1;min-height:0;padding:12px 22px 10px;overflow:auto}
#lab[data-prefill-pilot=true] #stage-content{height:100%;min-height:0}
#lab[data-prefill-pilot=true] .transport{padding:10px 22px}
#lab[data-prefill-pilot=true] #execution-controls{margin-left:auto;min-width:0}
.pf-context-title>div{display:flex;align-items:baseline;gap:12px}.pf-context-title{display:flex;align-items:center;justify-content:space-between;gap:15px}.pf-eyebrow{font-size:12px;color:var(--violet-dark)}.pf-context h1{font-size:23px;line-height:1.4;margin:0 0 4px;color:var(--ink)}.pf-context h1 span{font-size:21px;font-weight:500}.pf-context-title>button{padding:7px 12px;border-radius:5px;font-size:13px}
.pf-context-line{display:flex;gap:10px 20px;flex-wrap:wrap;color:var(--muted);font-size:12px;line-height:1.6}.pf-context-line strong{color:var(--ink);font-size:14px}
.pf-tracking{display:flex;align-items:center;gap:6px;margin-top:10px;font-size:12px;flex-wrap:wrap}.pf-tracking>span{color:var(--muted);margin-right:3px}.pf-tracking button{padding:5px 9px;border:1px solid;border-radius:5px;display:flex;gap:6px;align-items:center;font-size:14px}.pf-tracking small{font-size:10px;color:var(--muted)}.pf-tracking label{display:flex;align-items:center;gap:6px;margin-left:auto;color:var(--muted)}.pf-tracking label+label{margin-left:10px}.pf-tracking select{padding:5px;border-radius:4px;max-width:145px;font-size:12px}.pf-record-note{margin:7px 0 0;color:var(--muted);font-size:12px;line-height:1.5}
.pf-overview{height:100%;display:flex;flex-direction:column;gap:4px;color:var(--ink)}.pf-location{display:flex;align-items:center;gap:11px;font-size:11px;color:var(--muted)}.pf-location b{padding:2px 9px;background:var(--violet-soft);color:var(--violet-dark);font-weight:500}.pf-location small{margin-left:auto;font-size:10px}.pf-main-title{display:flex;align-items:center;justify-content:space-between;gap:14px}.pf-main-title h2{font-size:19px;line-height:1.35;font-weight:600;margin:0 0 5px;color:var(--ink)}.pf-main-title p{font-size:12px;color:var(--muted);margin:0}.pf-expand{padding:9px 13px;flex:none;border-radius:5px;font-size:13px}.pf-expand span{margin-left:6px}
.pf-canvas{display:grid;grid-template-columns:minmax(135px,.65fr) minmax(380px,2.7fr) minmax(145px,.75fr);gap:20px;flex:1 0 auto;min-height:0;padding:6px 0;border-block:1px solid var(--line)}.pf-canvas>section{min-width:0}.pf-canvas h3{font-size:14px;line-height:1.5;margin:0 0 5px;color:var(--ink)}.pf-canvas p{font-size:12px;line-height:1.6;color:var(--muted);margin:6px 0}.pf-input{padding-right:13px;border-right:1px solid var(--line)}.pf-output{padding-left:13px;border-left:1px solid var(--line)}
.pf-vector{display:grid;gap:4px;margin:9px 0}.pf-vector>div,.pf-vector>button{min-height:0;line-height:1.4;display:flex;align-items:center;justify-content:space-between;gap:6px;padding:2px 7px;background:var(--paper);border-radius:3px;border:1px solid transparent;font-size:13px}.pf-vector small{color:var(--muted);font-size:11px}.pf-vector>span{text-align:center;color:var(--muted)}.pf-overview code{font:12px/1.5 Consolas,monospace;color:var(--ink);white-space:nowrap}.pf-shape{font:12px/1.9 Consolas,monospace;margin-top:10px;color:var(--ink)}.pf-shape span{color:var(--muted)}
.pf-weight-heading{display:flex;justify-content:space-between;align-items:baseline;gap:10px}.pf-weight-heading small{font-size:10px;color:var(--muted);white-space:nowrap}.pf-weight-row{display:flex;max-width:100%;overflow-x:auto;gap:5px;padding:3px 1px 10px;scrollbar-width:thin;scrollbar-color:#c9c4e6 var(--paper)}.pf-weight-row>button{display:grid;justify-items:center;min-width:66px;padding:5px 4px;gap:2px;border:1px solid transparent;border-radius:4px;background:rgba(90,82,189,calc(var(--weight)*.35))!important}.pf-weight-row button[aria-pressed=true]{outline:1px solid var(--violet)}.pf-weight-row small{font-size:9px;color:var(--muted)}.pf-weight-row span{font-size:12px;max-width:68px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.pf-weight-row code{font-size:11px}.pf-weight-row .pf-future{background:var(--paper)!important;color:var(--muted)}
.pf-pair-heading{display:flex;gap:8px;align-items:center;justify-content:space-between;margin:8px 0;font-size:12px}.pf-pair-heading strong{font-weight:500;color:var(--violet-dark)}.pf-pair-heading label{display:flex;gap:5px;align-items:center;white-space:nowrap;font-size:11px}.pf-pair-heading input{min-height:0;width:55px;padding:4px;border-radius:3px;font-size:12px}
.pf-products{width:100%;border-collapse:collapse;text-align:right;font-size:12px}.pf-products th,.pf-products td{padding:3px 6px;border-bottom:1px solid var(--line);font-weight:400}.pf-products thead{color:var(--muted);font-size:11px}.pf-products th:first-child{text-align:left;max-width:100px}.pf-products button{min-height:0;line-height:1.4;border:0!important;background:transparent!important;padding:0;font-size:11px;max-width:108px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.pf-products .pf-weight-column{background:var(--violet-soft)}.pf-products .pf-column-selected{background:var(--violet-soft);border-inline:1px solid var(--violet)}.pf-products .pf-product-column{color:var(--violet-dark);background:var(--violet-soft)}.pf-products .pf-key-selected{outline:1px solid var(--violet);outline-offset:-1px}.pf-products .pf-future{color:var(--muted)}.pf-products .pf-future code{color:var(--muted)}
.pf-selected-output{padding:6px;background:var(--violet-soft);border-left:2px solid var(--violet)}.pf-selected-output small{display:block;font-size:11px;color:var(--muted);margin-bottom:4px}.pf-selected-output code{font-size:19px}
.pf-sum{display:grid;grid-template-columns:190px minmax(0,1fr);gap:20px;align-items:center;font-size:12px;background:var(--violet-soft);padding:5px 14px;border-radius:5px}.pf-sum math{font-size:23px;color:var(--violet-dark)}.pf-sum>div+div>span{color:var(--muted);margin-right:10px}.pf-sum p{margin:5px 0 0;color:var(--muted)}.pf-core{font-size:13px;line-height:1.65;color:var(--ink);margin:0}
.pf-step-flow{display:flex;gap:10px;align-items:center;color:var(--muted);padding:7px 0 2px;font-size:12px}.pf-step-flow span{min-width:0}.pf-step-flow b{color:var(--ink);font-weight:500}.pf-step-flow small{color:var(--muted);margin-left:auto;white-space:nowrap}
#lab[data-prefill-pilot=true] .attention-lesson{height:100%;gap:8px}#lab[data-prefill-pilot=true] .attention-lesson .attention-context{display:none}#lab[data-prefill-pilot=true] .attention-lesson .attention-native{overflow:visible}#lab[data-prefill-pilot=true] .attention-guide>h2{display:block;font-size:19px;color:var(--ink);margin:0 0 4px}#lab[data-prefill-pilot=true] .attention-guide{height:auto;min-height:100%;gap:8px;grid-template-rows:auto auto auto auto;align-content:space-between}#lab[data-prefill-pilot=true] .guide-rule{padding:10px 14px;border-radius:5px}#lab[data-prefill-pilot=true] .guide-caption{color:var(--muted);font-size:14px}

#lab[data-prefill-pilot=true] .attention-guide .guide-visual{overflow:visible;justify-content:start}
#lab[data-prefill-pilot=true] .attention-guide .qkv-next,#lab[data-prefill-pilot=true] .attention-guide .score-bottom{display:none}
#lab[data-prefill-pilot=true] .attention-guide .qkv-summary{padding:7px 12px}
#lab[data-prefill-pilot=true] .attention-guide .qkv-source{padding-bottom:14px}
#lab[data-prefill-pilot=true] .attention-guide .qkv-source:after{height:12px}
#lab[data-prefill-pilot=true] .attention-guide .qkv-branch{padding-top:10px}
#lab[data-prefill-pilot=true] .attention-guide .qkv-branch:before{height:10px}
#lab[data-prefill-pilot=true] .attention-guide .qkv-arrow{font-size:18px;margin:0 0 3px}
#lab[data-prefill-pilot=true] .attention-guide .score-arithmetic{overflow:visible}
#lab[data-prefill-pilot=true] .attention-guide .score-example{padding:7px 12px;gap:3px 12px}

@media(min-width:761px) and (max-height:800px){
#lab[data-prefill-pilot=true] .pf-step-flow{padding:2px 0;line-height:1.4}
#lab[data-prefill-pilot=true] .attention-guide{gap:4px}
#lab[data-prefill-pilot=true] .attention-guide .guide-rule{padding-block:8px}
#lab[data-prefill-pilot=true] .attention-guide .qkv-vector{line-height:1.45}
#lab[data-prefill-pilot=true] .attention-guide .qkv-arrow{font-size:16px;line-height:1.2;margin:0}
}

@media(min-width:761px){
#lab[data-prefill-pilot=true] .attention-guide .softmax-lesson{grid-template-columns:minmax(0,1fr) 300px}
#lab[data-prefill-pilot=true] .attention-guide .softmax-notes{grid-template-columns:1fr;gap:3px}
#lab[data-prefill-pilot=true] .attention-guide .softmax-notes section{display:grid;grid-template-columns:205px minmax(0,1fr);gap:10px;padding:3px 0;background:transparent;border:0}
#lab[data-prefill-pilot=true] .attention-guide .softmax-notes h3{font-size:14px;line-height:1.45;margin:0}
#lab[data-prefill-pilot=true] .attention-guide .softmax-notes p{font-size:13px;line-height:1.55}
#lab[data-prefill-pilot=true] .attention-guide .softmax-notes br{display:none}
#lab[data-prefill-pilot=true] .attention-guide .softmax-key-context{margin-bottom:2px}
#lab[data-prefill-pilot=true] .attention-guide .softmax-key-steps{gap:3px}
#lab[data-prefill-pilot=true] .attention-guide .softmax-key-steps strong{line-height:1.35}
#lab[data-prefill-pilot=true] .attention-guide .softmax-key-steps math{margin-top:0;overflow:visible}
}

#lab[data-prefill-pilot=true] .pf-compact-note{font:14px/1.55 system-ui,sans-serif;margin:0;padding:3px 0;color:var(--muted)}
#lab[data-prefill-pilot=true] .attention-guide .mh-head-list{gap:0}

#lab[data-prefill-pilot=true] .attention-guide .av-vector-flow{display:none}

/* Match the original light workbench controls; keep component-specific Q/K/V and heatmap colors. */
#lab[data-prefill-pilot=true] :is(.pf-context,.pf-overview) :is(button,select,input){background:white;color:var(--ink);border:1px solid var(--line);box-shadow:none}
#lab[data-prefill-pilot=true] :is(.pf-context,.pf-overview) button:hover:not(:disabled){border-color:var(--violet);background:var(--violet-soft)}
#lab[data-prefill-pilot=true] :is(.pf-context,.pf-overview) :is(button,select,input):focus-visible{outline:2px solid var(--violet);outline-offset:2px}
#lab[data-prefill-pilot=true] :is(.pf-context,.pf-overview) button[aria-pressed=true]{background:var(--violet-soft);color:var(--violet-dark);border-color:var(--violet)}
#lab[data-prefill-pilot=true] .pf-overview .pf-expand{background:var(--violet);color:white;border-color:var(--violet)}
#lab[data-prefill-pilot=true] .pf-overview .pf-expand:hover:not(:disabled){background:var(--violet-dark);color:white}
#lab[data-prefill-pilot=true] :is(.pf-context,.pf-overview) button:disabled{opacity:.5;cursor:not-allowed}
/* Small labels on tinted backgrounds need the original darker text/accent colors. */
.pf-tracking button[aria-pressed=true] small,.pf-vector button[aria-pressed=true] small,.pf-selected-output small,.pf-products thead :is(.pf-weight-column,.pf-column-selected){color:var(--violet-dark)}
.pf-weight-row small,.pf-products .pf-future code,.pf-sum p,.pf-sum>div+div>span{color:var(--ink)}
#lab[data-prefill-pilot=true] .attention-guide :is(small,.score-query p,.av-output p,.av-output-prefix>span,.mh-projection-node>span,.mh-before-after th,.mh-before-after td,.softmax-stages td button.is-future,.av-future-row [data-raw-value]){color:var(--ink)}
#lab[data-prefill-pilot=true] .attention-guide :is(.score-arrow,.av-sum-arrow,.mh-stage-arrow,.mh-map-arrow,.mh-bypass-arrow){color:var(--violet-dark)}
#lab[data-prefill-pilot=true] .attention-guide :is(.av-window-note,.mh-gqa,.mh-prefix-note){color:var(--muted)}

@media(max-width:1150px){#lab[data-prefill-pilot=true]{grid-template-columns:190px minmax(0,1fr)}.pf-canvas{grid-template-columns:125px minmax(340px,1fr) 135px;gap:12px}.pf-main-title h2{font-size:17px}.pf-context h1{font-size:21px}.pf-context h1 span{font-size:19px}.pf-products th,.pf-products td{padding:4px}.pf-tracking label{margin-left:0}.pf-context-line{gap:8px 12px}.pf-sum{grid-template-columns:170px minmax(0,1fr)}}
@media(max-width:760px){body:has(#lab[data-prefill-pilot=true]){height:auto;min-height:100dvh;overflow:auto}#lab[data-prefill-pilot=true]{grid-template-columns:minmax(0,1fr);overflow:visible}#lab[data-prefill-pilot=true] .central-workspace{overflow:visible}#lab[data-prefill-pilot=true] #stage-content{height:auto}#lab[data-prefill-pilot=true] .visualization-scroll{overflow:visible}#lab[data-prefill-pilot=true] .transport{position:sticky;bottom:0;z-index:4}#lab[data-prefill-pilot=true] .execution-progress>span{display:none}#lab[data-prefill-pilot=true] .attention-lesson,#lab[data-prefill-pilot=true] .attention-guide{height:auto}#lab[data-prefill-pilot=true] .attention-guide{grid-template-rows:repeat(4,auto)}.pf-canvas{grid-template-columns:minmax(0,1fr)}.pf-input,.pf-output{border:0;padding:0}.pf-vector{grid-template-columns:repeat(5,minmax(0,1fr))}.pf-vector>div,.pf-vector>button{flex-direction:column;padding:5px 0}.pf-sum{grid-template-columns:minmax(0,1fr)}.pf-context-title,.pf-main-title{align-items:start;flex-direction:column}.pf-context-line{font-size:11px}.pf-tracking{gap:7px}.pf-location{flex-wrap:wrap}.pf-step-flow{flex-wrap:wrap}.pf-products code{font-size:10px}.pf-products button{max-width:70px}.pf-pair-heading{align-items:start;flex-direction:column}}
`;
