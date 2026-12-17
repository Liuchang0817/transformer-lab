// One read-only Layer context over existing runtime records and lesson adapters.
import {attentionRmsRecord} from './rmsnorm-lesson.js';
import {ffnRmsRecord} from './ffn-rmsnorm-lesson.js';
import {swigluRecord} from './swiglu-lesson.js';
import {headsRecord} from './attention-heads.js';
import {escapeHTML as esc} from './matrix-view.js';
import {renderPrefillCache} from './prefill-flow.js';

export const LAYER_MODULES={
 rms:{title:'Attention 前 RMSNorm',pages:3,flow:['本层原始输入 X','完整隐藏维 RMSNorm，乘本层 γ₁','Q/K/V 投影的输入']},
 attention:{title:'Self-Attention',pages:6},
 ffnRms:{title:'FFN RMSNorm',pages:3,flow:['Attention 残差结果 R = X + O','完整隐藏维 RMSNorm，乘本层 γ₂','SwiGLU 的输入']},
 swiglu:{title:'SwiGLU FFN',pages:4,flow:['FFN RMSNorm 输出','Gate / Up、SiLU、逐维乘积、Down','加回 R，得到本层输出']},
};

export function getPrefillLayerContext(o){return o.record?.cache?.phase==='Prefill'?getTransformerLayerContext(o):null;}

// The caller supplies a complete position-aligned trace, including past rows for Decode.
// This adapter never executes or schedules inference; the shared renderer supports both Prefill and Decode.
export function getTransformerLayerContext({record,position,layerIndex,config,norms,tokenById=String}){
 if(!['Prefill','Decode'].includes(record?.cache?.phase)||!Array.isArray(record.rows)||!Array.isArray(record.ids)||record.rows.length!==record.ids.length||!config||!Number.isInteger(position)||position<0||position>=record.ids.length||!Number.isInteger(layerIndex)||layerIndex<0||layerIndex>=config.layers)return null;
 const row=record.rows[position],r=row?.layers?.[layerIndex];
 // Runtime row.token is the embedding vector, not a Token ID. IDs live in record.ids.
 if(!r||row.token?.length!==config.width||r.input?.length!==config.width||r.output?.length!==config.width)return null;
 const token={position,id:record.ids[position],label:tokenById(record.ids[position])};
 const options={trackedToken:token,rows:record.rows,ids:record.ids,config,norms,layer:layerIndex};
 const rms=attentionRmsRecord(options),ffnRms=ffnRmsRecord(options),swiglu=swigluRecord(options),heads=headsRecord({record:r,c:config});
 if(!rms||!ffnRms||!swiglu||!heads)return null;
 return {phase:record.cache.phase,recordId:record.id,token,position,layerIndex,layerCount:config.layers,T:record.ids.length,config,options,record:r,input:r.input,rms,
  qkv:{qRaw:r.qRaw,kRaw:r.kRaw,q:r.q,k:r.k,v:r.v},attention:{weights:r.weights,mixed:r.mixed},heads,projection:r.projected,residual:r.residual,ffnRms,swiglu,output:r.output,
  previousOutput:row.layers[layerIndex-1]?.output,nextInput:row.layers[layerIndex+1]?.input};
}

const fmt=x=>Number(x.toPrecision(4)).toString();
const scalar=(x,role,dim=0)=>`<code data-pl-value="${x}" data-pl-role="${role}" data-pl-dim="${dim}" title="真实值 ${x}">${fmt(x)}</code>`;
const vector=(x,role,count=3)=>`<span class="pl-vector">[${Array.from(x.subarray(0,count),(v,i)=>scalar(v,role,i)).join(', ')}<span>, …</span>]</span>`;
export function renderPrefillLayer(o){return renderLayer(o,getPrefillLayerContext);}
export function renderTransformerLayer(o){return renderLayer(o,getTransformerLayerContext);}
function renderLayer(o,adapt){
 const {config:c,view:v}=o,m=adapt({...o,position:v.row,layerIndex:v.layer??0});
 if(!m)return '<p role="status">等待同一次 Prefill 的完整 Layer 记录，不使用示例数据补齐。</p>';
 const l=m.layerIndex,r=m.record,shape=`1 × ${c.width}`,selected=LAYER_MODULES[v.summary]?v.summary:'attention';
 const summaries={
 rms:{title:'RMSNorm（注意力前）',purpose:'逐 Token 调整尺度，输出交给 Q/K/V 投影。',input:m.input,ir:'input',output:m.rms.output,or:'rms1Out',formula:'x / RMS(x) ⊙ γ₁',detail:`RMS(X) = ${scalar(m.rms.divisor,'rmsDivisor')}<br>ε = ${scalar(m.rms.epsilon,'epsilon')}<br>本层 γ₁ ${vector(m.rms.gamma,'gamma1')}`},
 attention:{title:'Self-Attention（多头注意力）',purpose:'按因果注意力权重汇总 Value，再拼接、输出投影。',input:m.rms.output,ir:'rms1Out',output:m.projection,or:'projected',formula:'oᵢ = Aᵢ V',detail:`${c.heads} Query / ${c.kvHeads} KV · 每头 ${c.headDim} 维<br>Q${v.head+1} 对当前位置的权重 ${scalar(r.weights[v.head][v.row],'weight',v.row)}<br>R = X + O ${vector(m.residual,'residual')}`},
 ffnRms:{title:'RMSNorm（FFN 前）',purpose:'先接收 Attention 残差 R，再调整尺度，交给 FFN。',input:m.residual,ir:'residual',output:m.ffnRms.output,or:'rms2Out',formula:'R / RMS(R) ⊙ γ₂',detail:`RMS(R) = ${scalar(m.ffnRms.divisor,'ffnDivisor')}<br>本层独立 γ₂ ${vector(m.ffnRms.gamma,'gamma2')}<br>输入是 X + O，不是单独的 O`},
 swiglu:{title:'SwiGLU FFN',purpose:'Gate / Up 扩展特征，经 SiLU 门控与逐维乘积，再 Down 投影。',input:m.ffnRms.output,ir:'rms2Out',output:r.compressed,or:'compressed',formula:'F = [SiLU(g) ⊙ u] Wᵀdown',detail:`Gate ${vector(r.gate,'gate')}<br>Up ${vector(r.up,'up')}<br>Y = R + F ${vector(m.output,'output')}`},
 },d=summaries[selected];
 const purposes={rms:'调整尺度 → Q/K/V',attention:'汇总可见位置 → O',ffnRms:'调整残差尺度 → FFN',swiglu:'门控特征变换 → F'};
 const node=(id,title,out,role,to)=>`<button type="button" class="pl-path-node ${selected===id?'pl-active':''}" data-pf-module="${id}" aria-label="展开完整计算：${id}"><strong>${title}</strong><small>[${c.width}] → [${c.width}]</small><span class="pl-node-purpose">${purposes[id]}</span><span>d0 ${scalar(out[0],role)}</span><em>展开计算 ↗</em></button>`;
 const arrow='<span class="pl-arrow" aria-hidden="true">→</span>';
 const endpoint=(title,out,role)=>`<div class="pl-path-node pl-endpoint"><strong>${title}</strong><small>[${shape}]</small><span>d0 ${scalar(out[0],role)}</span></div>`;
 const sum=(text,out,role,module,page)=>`<button type="button" class="pl-path-node pl-sum-node" data-pl-residual="${module}" data-pl-page="${page}"><strong>＋</strong><small>${text}</small><span>${scalar(out[0],role)}</span><em>[${shape}]</em></button>`;
 return `<style>${PREFILL_LAYER_CSS}</style><article class="pl-overview" data-pl-ready="true" data-pl-layer="${l}" data-pl-position="${v.row}" data-pl-record="${m.recordId}">
 <div class="pl-layer-label"><strong>选择查看的 Layer</strong><span>当前查看：Layer ${l+1} / ${c.layers}</span><small>自由查看，无需逐层完成</small></div><nav class="pl-layers" aria-label="自由选择 Transformer Layer">${Array.from({length:c.layers},(_,i)=>`<button type="button" data-pf-layer="${i}" aria-pressed="${i===l}" aria-label="Layer ${i+1}">${String(i+1).padStart(2,'0')}</button>`).join('')}</nav>
 <div class="pl-lesson-layout"><div class="pl-primary"><section class="pl-path-section" aria-label="当前 Layer 完整计算路径"><h2>一层 Transformer，怎样更新当前 Token 的表示？</h2><p class="pl-note">追踪 Position ${v.row}「${esc(m.token.label)}」；${m.phase==='Decode'?`本轮只计算新增 Position ${v.row}，读取历史 K/V，没有重跑完整 Prompt。`:`本层对完整 Prompt 的 ${m.T} 个位置进行计算，Attention 仅汇总当前位置及之前的信息。`}</p><div class="pl-path">
 ${endpoint('Layer 输入 X',m.input,'input')}${arrow}${node('rms','RMSNorm<br>注意力前',m.rms.output,'rms1Out',c.width)}${arrow}${node('attention','Self-Attention',m.projection,'projected',c.width)}${arrow}${sum('X + O = R',m.residual,'residual','attention',6)}${arrow}${node('ffnRms','RMSNorm<br>FFN 前',m.ffnRms.output,'rms2Out',c.width)}${arrow}${node('swiglu','SwiGLU FFN',r.compressed,'compressed',`${c.intermediate} → ${c.width}`)}${arrow}${sum('R + F = Y',m.output,'output','swiglu',4)}${arrow}${endpoint('Layer 输出 Y',m.output,'output')}
 <div class="pl-bypass pl-bypass-attn">原始 X 沿直接路径保留 ──→ X + O</div><div class="pl-bypass pl-bypass-ffn">R 沿直接路径保留 ──→ R + F</div></div></section>
<section class="pl-selected"><header><div><small>当前模块摘要</small><h2>${d.title}</h2></div><nav class="pl-module-selectors" aria-label="选择当前模块摘要">${Object.entries(LAYER_MODULES).map(([id,mod])=>`<button type="button" data-pf-summary="${id}" aria-pressed="${selected===id}">${mod.title}</button>`).join('')}</nav><button type="button" class="button primary" data-pf-module="${selected}">展开完整计算 →</button></header><div class="pl-summary-body"><div><h3>输入 / 输出</h3><p>当前 Token 行 · [${shape}]</p><div>输入 ${vector(d.input,d.ir)}</div><div>输出 ${vector(d.output,d.or)}</div>${selected==='swiglu'?`<p>中间特征 ${c.intermediate} 维</p>`:''}</div><div><h3>这一步做什么？</h3><div class="pl-summary-formula">${d.formula}</div><p>${d.purpose}</p>${selected==='attention'?'<button type="button" class="text-button" data-pf-module="attention-summary">查看完整权重行与 Value 汇总 ↗</button>':''}</div><div><h3>对应的真实计算</h3><div>${d.detail}</div></div></div></section></div>
 <aside class="pl-aside"><section class="pl-relations"><h2>层间关系</h2>${l>0?`<button type="button" data-pf-layer="${l-1}">Layer ${l} 输出<br><small>d0 ${fmt(m.previousOutput[0])}</small></button>`:'<div>Token Embedding<br><small>第一层的真实输入</small></div>'}<span>↓ 与本层输入一致</span><strong>Layer ${l+1} · 当前</strong><span>↓ 输出交给下一层</span>${l<c.layers-1?`<button type="button" data-pf-layer="${l+1}">Layer ${l+2} 输入<br><small>d0 ${fmt(m.nextInput[0])}</small></button>`:'<div>Final RMSNorm<br><small>末层输出的后续计算</small></div>'}</section>${o.renderCacheBrief?o.renderCacheBrief(o):renderPrefillCache(o,{compact:true})}</aside></div>
 <p class="pl-note">向量仅列前 3 项，路径节点仅列 d0；完整隐藏维 ${c.width}、FFN 中间维 ${c.intermediate}。${m.phase} 记录 #${m.recordId} 只读查看，切层与展开不重跑推理。</p></article>`;
}

export const PREFILL_LAYER_CSS=`
#lab[data-inference=true][data-prefill-pilot=true]:not([data-prefill-view=layer]) .visualization-scroll{padding-top:4px;padding-bottom:4px}
#lab[data-prefill-pilot=true] .pl-overview{height:100%;display:flex;flex-direction:column;gap:7px;color:var(--ink)}
.pf-main-context{position:relative;display:grid;grid-template-columns:minmax(315px,.9fr) minmax(0,1.1fr);gap:4px 18px}
.pf-main-context .journey-breadcrumb{grid-column:1/-1;margin-bottom:0}.pf-main-context .pf-context-title{grid-column:1;grid-row:2}.pf-main-context .pf-subtitle{grid-column:1;grid-row:3}.pf-main-context .pf-status{grid-column:2;grid-row:2/4}.pf-main-context .pf-tracking{grid-column:1/-1;grid-row:4}
.pf-main-context .pf-context-title>button{position:absolute;right:0;top:0;min-height:0;padding:3px 8px;font-size:12px;line-height:1.4}
.pf-main-context:has([data-pf-home]) .pf-subtitle{display:none}.pf-main-context:has([data-pf-home]) .pf-status{padding-block:2px}
.pf-main-context .pf-context-title h1{font-size:23px;margin:0}.pf-subtitle{font-size:13px;color:var(--muted);margin:2px 0 7px;line-height:1.5}
.pf-status{display:grid;grid-template-columns:1.4fr 1fr 1fr .8fr .9fr;background:var(--paper);border:1px solid var(--line);border-radius:5px;margin:0;padding:7px 12px;gap:10px}.pf-status>div{min-width:0}.pf-status dt{font-size:11px;color:var(--muted)}.pf-status dd{font-size:14px;color:var(--ink);margin:2px 0 0;font-weight:600;display:flex;gap:8px;align-items:baseline}.pf-status small{font-size:10px;color:var(--muted);font-weight:400}
.pf-main-context .pf-tracking{margin-top:6px}.pf-main-context .pf-tracking>small{font-size:10px;color:var(--muted);margin-left:auto}
.pl-layer-label{display:flex;align-items:baseline;gap:18px;font-size:13px}.pl-layer-label span{color:var(--violet-dark)}.pl-layer-label small{margin-left:auto;color:var(--muted);font-size:11px}
.pl-layers{display:grid;grid-template-columns:repeat(24,minmax(0,1fr));gap:4px}.pl-layers button{padding:5px 0;font:12px var(--mono);border:1px solid var(--line);background:white;border-radius:4px;color:var(--ink);cursor:pointer}.pl-layers button[aria-pressed=true]{background:var(--violet-soft);color:var(--violet-dark);border-color:var(--violet);font-weight:650}
.pl-lesson-layout{display:grid;grid-template-columns:minmax(0,1fr) 168px;gap:16px;flex:1 0 auto;min-height:min-content}.pl-primary{display:flex;flex-direction:column;justify-content:space-evenly;gap:10px;min-width:0}.pl-overview h2{font-size:15px;line-height:1.4;margin:0 0 6px}.pl-path-section{padding:3px 0}
.pl-path{display:grid;grid-template-columns:minmax(65px,.85fr) 10px minmax(76px,1fr) 10px minmax(86px,1.15fr) 10px minmax(63px,.85fr) 10px minmax(76px,1fr) 10px minmax(86px,1.15fr) 10px minmax(63px,.85fr) 10px minmax(65px,.85fr);gap:0 3px;align-items:stretch}
.pl-path-node{min-width:0;display:flex;flex-direction:column;justify-content:center;gap:7px;padding:9px 3px;border:1px solid var(--line);border-radius:5px;background:var(--paper);color:var(--ink);text-align:center;line-height:1.5;min-height:92px}button.pl-path-node{cursor:pointer}.pl-path-node strong{font-size:12px;font-weight:600}.pl-path-node small{font-size:10px;color:var(--muted)}.pl-path-node span{font:10px var(--mono)}.pl-path-node code{font:10px var(--mono);color:var(--violet-dark)}.pl-path-node em{font-size:10px;font-style:normal;color:var(--violet-dark)}.pl-path-node.pl-active{border-color:var(--violet);background:var(--violet-soft)}.pl-path-node:hover{border-color:var(--violet)}.pl-endpoint{background:white}.pl-sum-node{border:0;background:transparent}.pl-sum-node strong{font-size:23px;color:var(--violet);line-height:1}.pl-arrow{align-self:center;color:var(--violet-dark);font-size:17px;text-align:center}
.pl-bypass{grid-row:2;border-bottom:1px solid var(--violet);border-inline:1px solid var(--violet);border-radius:0 0 5px 5px;text-align:center;font-size:11px;line-height:1.5;color:var(--violet-dark);padding:4px 0;margin-top:5px}.pl-bypass-attn{grid-column:1/8}.pl-bypass-ffn{grid-column:7/14;margin-left:10px}
.pl-selected{border-top:1px solid var(--line);padding-top:6px}.pl-selected>header{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:6px}.pl-selected header small{font-size:11px;color:var(--muted)}.pl-selected h2{margin:2px 0 0}.pl-selected .button{font-size:12px;padding:6px 10px;min-height:31px}
.pl-summary-body{display:grid;grid-template-columns:1.05fr 1fr 1fr;gap:15px;font-size:12px;line-height:1.65}.pl-summary-body>div{min-width:0}.pl-summary-body>div+div{border-left:1px solid var(--line);padding-left:12px}.pl-summary-body h3{font-size:13px;margin:0 0 4px}.pl-summary-body p{font-size:12px;color:var(--muted);margin:4px 0}.pl-vector{font:11px/1.5 var(--mono);white-space:nowrap}.pl-vector code,.pl-summary-body code{font:11px/1.5 var(--mono);color:var(--violet-dark)}.pl-summary-formula{font:20px/1.7 Cambria,serif;color:var(--violet-dark);margin:5px 0}.pl-summary-body .text-button{font-size:11px;margin-top:7px}
.pl-aside{border-left:1px solid var(--line);padding-left:14px;display:flex;flex-direction:column;justify-content:space-evenly;gap:8px}.pl-aside h2{font-size:14px}.pl-aside section{font-size:12px;line-height:1.6}.pl-relations{display:flex;flex-direction:column;align-items:stretch;text-align:center;gap:3px}.pl-relations h2{text-align:left}.pl-relations button,.pl-relations>div{border:1px solid var(--line);border-radius:4px;background:white;padding:5px 3px;font-size:12px;color:var(--ink)}.pl-relations button{cursor:pointer}.pl-relations>strong{padding:4px;background:var(--violet-soft);color:var(--violet-dark);border-radius:4px;font-size:12px}.pl-relations small,.pl-relations>span{font-size:10px;color:var(--muted)}.pl-aside ul{padding-left:15px;margin:0;color:var(--muted)}.pl-aside li{margin:2px 0}
.pl-note{font-size:11px;line-height:1.5;color:var(--muted);margin:0}
@media(max-width:1150px){.pl-layers{grid-template-columns:repeat(12,minmax(0,1fr))}.pl-lesson-layout{grid-template-columns:minmax(0,1fr)}.pl-aside{display:none}.pf-status dd{font-size:13px}.pl-path{grid-template-columns:repeat(15,minmax(0,1fr))}.pl-path-node{grid-column:span 1;padding-inline:0}.pl-path-node strong{font-size:10px}}
@media(max-width:760px){.pl-layers{grid-template-columns:repeat(8,minmax(0,1fr))}.pf-status{grid-template-columns:repeat(3,minmax(0,1fr))}.pl-path{display:flex;flex-direction:column}.pl-arrow{transform:rotate(90deg)}.pl-bypass{display:block;margin:0}.pl-summary-body{grid-template-columns:1fr}.pl-summary-body>div+div{border-left:0;padding:0}.pl-primary{gap:18px}.pf-main-context .pf-tracking>small{margin-left:0}}

#lab[data-prefill-pilot=true] .pf-tracking label{margin-left:8px}#lab[data-prefill-pilot=true] .pf-tracking label:first-of-type{margin-left:auto}
/* Shared lesson content stays intact; avoid repeating the same Token/Layer context. */
#lab[data-prefill-pilot=true] .pl-embedded .ei-heading .ei-context>span,#lab[data-prefill-pilot=true] .pl-embedded .ei-token-strip,#lab[data-prefill-pilot=true] .pl-embedded .rn-layer,#lab[data-prefill-pilot=true] .pl-embedded .sg-layer,#lab[data-prefill-pilot=true] .pl-embedded .ei-context-note{display:none}
#lab[data-prefill-pilot=true] .pl-embedded .ei-heading{display:flex;align-items:center;justify-content:space-between;gap:12px}
#lab[data-prefill-pilot=true] .pl-embedded h2{font-size:19px;margin:0;line-height:1.4}
#lab[data-prefill-pilot=true] .pl-embedded{height:auto;min-height:100%;gap:8px;grid-template-rows:auto auto minmax(min-content,1fr) auto auto}
#lab[data-prefill-pilot=true] .pl-embedded .ei-context{padding:0;margin:0;flex:none}
#lab[data-prefill-pilot=true] .pl-embedded .ei-next{margin:0;padding-top:4px;font-size:12px;line-height:1.5}
#lab[data-prefill-pilot=true] .pl-embedded .rn-explanation{padding-top:6px;font-size:13px;line-height:1.55}
#lab[data-prefill-pilot=true] .pl-embedded .rn-rule{padding:6px 10px}#lab[data-prefill-pilot=true] .pl-embedded .rn-rule-caption{font-size:14px;line-height:1.5}
#lab[data-prefill-pilot=true] .pl-embedded .rn-rule>div:first-child{font-size:30px}
#lab[data-prefill-pilot=true] .pl-embedded .rn-scale-plot{height:130px;margin:4px 0}
#lab[data-prefill-pilot=true] .pl-embedded .rn-purpose-explanation{font-size:13px;line-height:1.6}#lab[data-prefill-pilot=true] .pl-embedded .rn-purpose-explanation>div{margin-top:8px}
#lab[data-prefill-pilot=true] .pl-embedded .rn-local-note{margin-top:2px!important}#lab[data-prefill-pilot=true] .pl-embedded .rn-calculation{gap:6px}
#lab[data-prefill-pilot=true] .pl-embedded .rn-process>div{padding-block:5px}#lab[data-prefill-pilot=true] .pl-embedded .rn-gamma-strips{gap:6px}
#lab[data-prefill-pilot=true] .pl-embedded .rn-vector-strip button{padding-block:3px!important}#lab[data-prefill-pilot=true] .pl-embedded .rn-gamma-example{padding-block:4px}
#lab[data-prefill-pilot=true] .pl-embedded .sg-rule{padding:7px 10px}#lab[data-prefill-pilot=true] .pl-embedded .sg-main{overflow:visible}
#lab[data-prefill-pilot=true] .pl-embedded .sg-branches>section{padding:4px}#lab[data-prefill-pilot=true] .pl-embedded .sg-branches math{margin-bottom:2px}
#lab[data-prefill-pilot=true] .pl-embedded .sg-notes{padding-top:5px}
#lab[data-inference=true] .pl-embedded .sg-elementwise td{padding-block:0}
#lab[data-inference=true] .pl-embedded .sg-element-example{margin-top:5px!important}
#lab[data-inference=true] .pl-embedded.swiglu-lesson .ei-next{padding-top:2px}
#lab[data-prefill-pilot=true] .pl-embedded :is(p,small,.sg-notes,.rn-why p){color:var(--muted)}
@media(min-width:761px) and (max-height:800px){
 #lab[data-prefill-pilot=true][data-prefill-view=swiglu] #stage-input-context{padding-top:10px}
 #lab[data-prefill-pilot=true][data-prefill-view=swiglu] .visualization-scroll{padding-top:8px}
 #lab[data-prefill-pilot=true] .pl-embedded.swiglu-lesson{gap:6px}
 #lab[data-prefill-pilot=true] .pl-embedded .sg-rule{padding-block:5px}
 #lab[data-prefill-pilot=true] .pl-embedded .sg-notes{padding-top:3px}
}
@media(max-width:1150px){.pl-vector,.pl-vector code{font-size:11px}.pl-modules{gap:8px 12px}.pl-module h3{font-size:14px}.pl-layers{grid-template-columns:repeat(8,minmax(0,1fr))}.pl-boundary>span{display:none}.pl-boundary{grid-template-columns:1fr 1fr}}
@media(max-width:760px){.pl-modules{grid-template-columns:1fr}.pl-layers{grid-template-columns:repeat(4,minmax(0,1fr))}.pl-boundary{grid-template-columns:1fr}.pl-links{flex-wrap:wrap}.pl-embedded .ei-heading{flex-wrap:wrap}}
`;
