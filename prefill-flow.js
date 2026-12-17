// Read-only teaching views over one completed Prefill record. No inference requests.
import {escapeHTML as esc} from './matrix-view.js';
import {journeyBreadcrumb} from './inference-journey.js';
import {renderKvLesson} from './prefill-kv.js';
import {renderPrefillCompletion} from './prefill-completion.js';

export const PREFILL_FLOW=[
 {id:'prompt',label:'接收 Prompt',detail:'完整输入 · 含聊天模板'},
 {id:'embedding',label:'Embedding',detail:'Token ID → 输入向量'},
 {id:'layers',label:'Transformer Layer',detail:'逐层更新所有位置的表示'},
 {id:'cache',label:'构建 KV Cache',detail:'查看 Attention 中的缓存写入'},
 {id:'complete',label:'完成 Prefill',detail:'最后位置 → 第一个回答 Token'},
];
export const prefillStep=v=>PREFILL_FLOW.find(s=>s.id===v.step)??PREFILL_FLOW[2];
const fmt=x=>Number(x.toPrecision(5)).toString();
const preview=x=>`[${Array.from(x.subarray(0,3),fmt).join(', ')}, …]`;
const token=(o,p)=>String(o.tokenById(o.record.ids[p])).replace(/\s+/g,' ').trim()||'空白';
const values=(x,role)=>`<code>${Array.from(x.subarray(0,3),(n,d)=>`<span data-flow-value="${n}" data-flow-role="${role}" data-flow-dim="${d}">${fmt(n)}</span>`).join(', ')}, …</code>`;

export function renderPrefillFlowContext(o){
 const {record,config:c,view:v,question}=o,T=record.ids.length,q=v.row,l=v.layer??0,step=prefillStep(v);
 const course=({tokenization:0,embedding:1,rms:2,attention:4,'attention-summary':4,ffnRms:7,swiglu:8})[v.module];
 return `<div class="pflow-context" data-pf-record="${record.id}">${journeyBreadcrumb('prefill',step.label)}
 <div class="pflow-heading"><div><h1>Prefill <span>· 完整 Prompt 处理</span></h1><p>${T} 个位置经过 ${c.layers} 层，构建 K/V，为第一个回答 Token 准备上下文。</p></div>${v.module?`<div class="pflow-return-actions"><button type="button" class="button" data-open-course="${course}">独立学习本模块 ↗</button><button type="button" class="button" data-pf-home data-pf-collapse>返回 Prefill 当前步骤</button></div>`:'<small>已完成记录 · 只读学习回放</small>'}</div>
 <nav class="pflow-steps" aria-label="Prefill 学习步骤">${PREFILL_FLOW.map((s,i)=>`<button type="button" data-pf-step="${s.id}" ${s.id===step.id?'aria-current="step"':''}><b>${i+1}</b><span>${s.label}<small>${s.detail}</small></span></button>`).join('')}</nav>
 <div class="pflow-context-bar"><strong title="${esc(question)}">输入「${esc(question)}」</strong><span>${T} Tokens · ${c.width} 维</span><label>当前 Token / Position <select data-pf-position aria-label="追踪完整输入位置">${record.ids.map((id,p)=>`<option value="${p}" ${p===q?'selected':''}>${p} · ${esc(token(o,p))}</option>`).join('')}</select></label><label>Layer <select data-pf-layer-select aria-label="当前 Transformer Layer">${Array.from({length:c.layers},(_,i)=>`<option value="${i}" ${i===l?'selected':''}>${i+1} / ${c.layers}</option>`).join('')}</select></label><label>Head <select data-pf-head aria-label="Prefill Query Head">${Array.from({length:c.heads},(_,h)=>`<option value="${h}" ${h===v.head?'selected':''}>Q${h+1} → KV${Math.floor(h/(c.heads/c.kvHeads))+1}</option>`).join('')}</select></label></div></div>`;
}

export function renderPromptStrip(o){
 const {record,view:v}=o;
 return `<section class="pflow-prompt"><div><strong>完整 Prompt · ${record.ids.length} 个位置</strong><small>点选位置追踪，含系统、用户与助手前缀；位置从 0 开始。</small></div><div class="pflow-token-strip" aria-label="完整 Prompt Token 序列">${record.ids.map((id,p)=>`<button type="button" data-pf-token="${p}" aria-pressed="${p===v.row}" title="Position ${p} · Token ID ${id}"><small>${p}</small>${esc(token(o,p))}</button>`).join('')}</div></section>`;
}

export function getPrefillCacheView({record,config:c,view:v}){
 if(record?.cache?.phase!=='Prefill'||!c)return null;
 const p=v.row,l=v.layer??0,h=Math.floor(v.head/(c.heads/c.kvHeads)),r=record.rows[p]?.layers[l];
 if(!r?.k||!r.v)return null;
 return {position:p,layer:l,head:h,k:r.k.subarray(h*c.headDim,(h+1)*c.headDim),v:r.v.subarray(h*c.headDim,(h+1)*c.headDim),length:record.ids.length,bytes:record.cache.bytes};
}

export function renderPrefillCache(o,{compact=false}={}){
 const m=getPrefillCacheView(o);if(!m)return '<p role="status">等待真实 Prefill Cache 记录。</p>';
 const {record,config:c,view:v}=o,p=m.position,l=m.layer,T=m.length;
 if(compact)return `<section class="pflow-cache-brief" data-flow-cache-position="${p}" data-flow-cache-layer="${l}"><h2>本层 K/V 已保存</h2><p>Position ${p} · KV${m.head+1}</p><div>K（RoPE 后）${values(m.k,'cacheK')}</div><div>V（无 RoPE）${values(m.v,'cacheV')}</div><p>完整各 [${T}, ${c.kvHeads}, ${c.headDim}]</p><button type="button" data-pf-step="cache">查看完整 Cache 教学 →</button></section>`;
 return renderKvLesson(o,o.page??1);
}

export function renderPrefillFlowPage(o){return prefillStep(o.view).id==='cache'?renderKvLesson(o,o.page??1):renderPrefillCompletion(o,o.page??1);}

export const PREFILL_FLOW_CSS=`
#lab[data-inference=true][data-prefill-pilot=true] #stage-input-context{padding-top:10px}
#lab[data-inference=true][data-prefill-pilot=true] .transport{padding:9px 18px}
#lab[data-inference=true][data-prefill-pilot=true][data-prefill-view=layer] .visualization-scroll{display:flex;flex-direction:column}
#lab[data-inference=true][data-prefill-pilot=true][data-prefill-view=layer] #stage-content{height:auto;min-height:0;flex:1}
#lab[data-inference=true][data-prefill-pilot=true][data-prefill-view=layer] .pl-overview{height:100%;min-height:min-content}
#lab[data-prefill-pilot=true] .pl-node-purpose{display:none}
#lab[data-prefill-pilot=true] .pl-overview{gap:5px}
#lab[data-prefill-pilot=true] .pl-path-node{gap:4px;padding-block:6px}
#lab[data-prefill-pilot=true] .pl-selected>header{gap:7px}
#lab[data-prefill-pilot=true] .pl-selected>header .pl-module-selectors{gap:3px;flex-wrap:nowrap}
#lab[data-prefill-pilot=true] .pl-selected>header .pl-module-selectors button{padding-inline:5px}
#lab[data-prefill-pilot=true] .pflow-context{position:relative}
#lab[data-prefill-pilot=true] .pflow-heading p,#lab[data-prefill-pilot=true] .pflow-steps small{display:none}
#lab[data-prefill-pilot=true] .pflow-steps{margin-block:3px}
#lab[data-prefill-pilot=true] .pflow-steps button{padding-block:4px}
#lab[data-prefill-pilot=true]:not([data-prefill-view=layer]) .pflow-heading h1{display:none}
#lab[data-prefill-pilot=true]:not([data-prefill-view=layer]) .pflow-heading>small{position:absolute;right:0;top:0}
#lab[data-prefill-pilot=true] .pflow-return-actions{position:absolute;right:0;top:0}
#lab[data-prefill-pilot=true] .pflow-context .journey-breadcrumb{margin-bottom:2px}
#lab[data-inference=true][data-prefill-pilot=true] .pl-primary{gap:8px}
#lab[data-inference=true][data-prefill-pilot=true] .pl-aside{gap:9px}
#lab[data-prefill-pilot=true] .pflow-cache-brief p{margin-block:3px}
.pflow-context{color:var(--ink)}.pflow-heading{display:flex;align-items:center;justify-content:space-between;gap:12px}.pflow-heading h1{font-size:23px;margin:0;line-height:1.4}.pflow-heading h1 span{font-weight:500}.pflow-heading p{font-size:12px;color:var(--muted);margin:3px 0 7px}.pflow-heading>small{font-size:11px;color:var(--muted)}.pflow-heading .button{font-size:12px;min-height:30px;padding:4px 10px}
.pflow-steps{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:5px;border-bottom:1px solid var(--line);margin:2px 0 8px}.pflow-steps button{display:flex;align-items:center;gap:7px;text-align:left;border:0;border-bottom:3px solid transparent;background:transparent;padding:7px 4px;color:var(--muted);font:12px var(--sans);cursor:pointer}.pflow-steps b{border:1px solid var(--line);border-radius:50%;width:22px;height:22px;display:grid;place-items:center;flex:none}.pflow-steps small{display:block;font-size:10px;margin-top:3px}.pflow-steps [aria-current=step]{border-bottom-color:var(--violet);color:var(--violet-dark)}.pflow-steps [aria-current=step] b{background:var(--violet-soft);border-color:var(--violet)}
.pflow-context-bar{display:flex;align-items:center;flex-wrap:wrap;gap:6px 14px;font-size:11px;margin-bottom:5px}.pflow-context-bar>strong{max-width:210px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.pflow-context-bar>span{color:var(--muted)}.pflow-context-bar label{display:flex;gap:4px;align-items:center;color:var(--muted)}.pflow-context-bar select{max-width:170px;border:1px solid var(--line);background:white;border-radius:4px;padding:3px;color:var(--ink);font-size:11px}
.pflow-prompt{min-width:0;margin-bottom:10px}.pflow-prompt>div:first-child{display:flex;gap:12px;align-items:baseline;margin-bottom:5px}.pflow-prompt strong{font-size:12px}.pflow-prompt small{font-size:10px;color:var(--muted)}.pflow-token-strip{display:flex;gap:4px;overflow-x:auto;padding-bottom:5px;scrollbar-width:thin}.pflow-token-strip button{flex:none;display:flex;align-items:center;gap:5px;border:1px solid var(--line);background:white;border-radius:4px;padding:4px 7px;font:12px var(--sans);color:var(--ink);cursor:pointer}.pflow-token-strip [aria-pressed=true]{background:var(--violet-soft);border-color:var(--violet);color:var(--violet-dark)}
.pflow-page{display:flex;flex-direction:column;gap:19px;padding:10px 0 18px;color:var(--ink)}.pflow-kicker{font-size:12px;color:var(--violet-dark)}.pflow-page h2{font-size:23px;line-height:1.4;margin:7px 0}.pflow-page h3{font-size:15px;margin:0 0 8px}.pflow-page p{font-size:13px;line-height:1.8;color:var(--muted);margin:6px 0}.pflow-page button,.pflow-cache-brief button{background:white;border:1px solid var(--line);border-radius:4px;color:var(--violet-dark);padding:6px 10px;font:12px var(--sans);cursor:pointer}.pflow-page button:disabled{opacity:.5;cursor:default}.pflow-explanation{border-top:1px solid var(--line);padding-top:17px}.pflow-explanation>button{margin:10px 8px 0 0}.pflow-explanation>small{display:block;color:var(--muted)}.pflow-handoff{display:flex;gap:22px;align-items:center;padding:16px 0}.pflow-handoff>div{display:flex;flex-direction:column;gap:7px;flex:1;min-width:0}.pflow-handoff small{font-size:12px;color:var(--muted)}.pflow-handoff code,.pflow-cache-value code{color:var(--violet-dark);font:12px var(--mono)}
.pflow-return-actions{display:flex;gap:6px;flex-wrap:wrap}
.pflow-cache-brief{font-size:11px;line-height:1.6}.pflow-cache-brief p{margin:5px 0}.pflow-cache-brief code{display:block;font:10px var(--mono);color:var(--violet-dark)}.pflow-cache-brief small{display:block;color:var(--muted);font-size:10px;line-height:1.6;margin-top:6px}.pflow-cache-brief button{font-size:11px;text-align:left;padding:5px}
.pflow-section-heading{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.pflow-section-heading h3{margin:0}.pflow-section-heading>span{font-size:12px;color:var(--violet-dark);margin-right:auto}.pflow-cache-timeline{display:flex;gap:4px;flex-wrap:wrap;margin-top:12px}.pflow-cache-timeline button{padding:5px;min-width:27px;font:11px var(--mono)}.pflow-cache-timeline [data-cache-replay-state=prefix]{background:#edf5f0;color:#467356}.pflow-cache-timeline [aria-pressed=true]{background:var(--violet-soft);border-color:var(--violet);color:var(--violet-dark)}.pflow-page .pflow-note{font-size:11px;margin-top:10px}.pflow-cache-details{display:grid;grid-template-columns:1fr 1.2fr;gap:28px}.pflow-cache-details h3:not(:first-child){margin-top:22px}.pflow-cache-value{display:grid;gap:7px;background:var(--paper);padding:14px;margin:10px 0}.pflow-cache-value b{font-size:12px}.pflow-cache-table{max-height:290px;overflow:auto}.pflow-cache-table table{border-collapse:collapse;width:100%;font-size:11px;text-align:left}.pflow-cache-table :is(td,th){border-bottom:1px solid var(--line);padding:6px}.pflow-cache-table code{font-size:10px;white-space:nowrap}.pflow-cache-table tr[aria-current=true]{background:var(--violet-soft)}.pflow-cache-table thead{position:sticky;top:0;background:white}.pflow-cache-table button{padding:2px 6px}
#stage-nav .pflow-module-tag{display:none;font-size:10px;line-height:1.5;color:var(--muted);font-weight:400;margin-top:2px}#lab[data-inference=true] #stage-nav .pflow-module-tag{display:block}#lab[data-prefill-pilot=true] #stage-nav [data-flow-module-current=true]{background:var(--violet-soft);box-shadow:inset 3px 0 var(--violet)}#lab[data-prefill-pilot=true] #stage-nav [data-flow-module-current=true] .pflow-module-tag{color:var(--violet-dark)}
#lab[data-inference=true][data-prefill-pilot=true] .pl-lesson-layout{grid-template-columns:minmax(0,1fr) 215px}#lab[data-inference=true][data-prefill-pilot=true] .pl-aside{justify-content:flex-start;gap:9px}#lab[data-inference=true][data-prefill-pilot=true] .pl-primary{justify-content:flex-start;gap:8px}#lab[data-inference=true][data-prefill-pilot=true] .pl-overview{height:auto;min-height:100%}#lab[data-inference=true][data-prefill-pilot=true] #stage-content{height:auto;min-height:100%}.pl-node-purpose{font:10px/1.5 var(--sans)!important;color:var(--muted)}.pl-module-selectors{display:flex;flex-wrap:wrap;gap:5px}.pl-module-selectors button{border:1px solid var(--line);border-radius:4px;background:white;padding:4px 8px;font-size:11px;color:var(--muted);cursor:pointer}.pl-module-selectors [aria-pressed=true]{color:var(--violet-dark);background:var(--violet-soft);border-color:var(--violet)}
@media(max-width:1150px){#lab[data-inference=true][data-prefill-pilot=true] .pl-lesson-layout{grid-template-columns:minmax(0,1fr)}#lab[data-inference=true][data-prefill-pilot=true] .pl-aside{display:grid;grid-template-columns:1fr 1fr;border-left:0;padding-left:0;border-top:1px solid var(--line);padding-top:12px}.pflow-cache-details{grid-template-columns:1fr}.pflow-steps small{display:none}}
@media(min-width:761px) and (max-width:1150px){#lab[data-inference=true][data-prefill-pilot=true] .pl-path{grid-template-columns:minmax(90px,1fr) 16px minmax(90px,1fr) 16px minmax(90px,1fr) 16px minmax(90px,1fr);gap:5px}#lab[data-inference=true][data-prefill-pilot=true] .pl-path>:nth-child(-n+7){grid-row:1}#lab[data-inference=true][data-prefill-pilot=true] .pl-path>:nth-child(8){grid-column:1/-1;grid-row:2;transform:rotate(90deg)}#lab[data-inference=true][data-prefill-pilot=true] .pl-path>:nth-child(n+9):nth-child(-n+15){grid-row:3}#lab[data-inference=true][data-prefill-pilot=true] .pl-path-node{min-height:100px;padding:8px}#lab[data-inference=true][data-prefill-pilot=true] .pl-path-node strong{font-size:12px}#lab[data-inference=true][data-prefill-pilot=true] .pl-bypass{grid-column:1/-1;margin:0}#lab[data-inference=true][data-prefill-pilot=true] .pl-bypass-attn{grid-row:4}#lab[data-inference=true][data-prefill-pilot=true] .pl-bypass-ffn{grid-row:5}}
@media(max-width:760px){.pflow-heading{align-items:flex-start;flex-wrap:wrap}.pflow-heading h1{font-size:19px}.pflow-steps{grid-template-columns:repeat(3,minmax(0,1fr))}.pflow-steps button{font-size:11px}.pflow-prompt>div:first-child{flex-wrap:wrap}.pflow-context-bar{gap:6px}.pflow-handoff{flex-direction:column;align-items:stretch}.pflow-handoff>span{transform:rotate(90deg);align-self:center}#lab[data-inference=true][data-prefill-pilot=true] .pl-aside{grid-template-columns:1fr}.pflow-cache-table code{white-space:normal}}
`;
