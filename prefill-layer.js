// One read-only Layer context over existing runtime records and lesson adapters.
import {attentionRmsRecord} from './rmsnorm-lesson.js';
import {ffnRmsRecord} from './ffn-rmsnorm-lesson.js';
import {swigluRecord} from './swiglu-lesson.js';
import {headsRecord} from './attention-heads.js';
import {escapeHTML as esc} from './matrix-view.js';

export const LAYER_MODULES={
 rms:{title:'Attention 前 RMSNorm',pages:3,flow:['本层原始输入 X','完整隐藏维 RMSNorm，乘本层 γ₁','Q/K/V 投影的输入']},
 attention:{title:'Self-Attention',pages:6},
 ffnRms:{title:'FFN RMSNorm',pages:3,flow:['Attention 残差结果 R = X + Y','完整隐藏维 RMSNorm，乘本层 γ₂','SwiGLU 的输入']},
 swiglu:{title:'SwiGLU FFN',pages:4,flow:['FFN RMSNorm 输出','Gate / Up、SiLU、逐维乘积、Down','加回 R，得到本层输出']},
};

export function getPrefillLayerContext(o){return o.record?.cache?.phase==='Prefill'?getTransformerLayerContext(o):null;}

// The caller supplies a complete position-aligned trace, including past rows for Decode.
// This adapter never executes or schedules inference; only Prefill is connected to UI here.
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
export function renderPrefillLayer(o){
 const {config:c,view:v}=o,m=getPrefillLayerContext({...o,position:v.row,layerIndex:v.layer??0});
 if(!m)return '<p role="status">等待同一次 Prefill 的完整 Layer 记录，不使用示例数据补齐。</p>';
 const l=m.layerIndex,r=m.record,shape=`${m.T} × ${c.width}`;
 const module=(id,title,body)=>`<section class="pl-module" data-pl-summary="${id}"><header><h3>${title}</h3><button type="button" data-pf-module="${id}">展开教学 ↗</button></header>${body}</section>`;
 return `<style>${PREFILL_LAYER_CSS}</style><article class="pl-overview" data-pl-ready="true" data-pl-layer="${l}" data-pl-position="${v.row}" data-pl-record="${m.recordId}">
 <div class="pl-intro">查看完整 Prompt 的已完成记录；各层结构相同，参数与数值独立。选择任意层，无需逐层学完。</div>
 <nav class="pl-layers" aria-label="自由选择 Transformer Layer">${Array.from({length:c.layers},(_,i)=>`<button type="button" data-pf-layer="${i}" aria-pressed="${i===l}" aria-label="Layer ${i+1}">Layer ${i+1}</button>`).join('')}</nav>
 <p class="pl-flow">X → ① RMSNorm → ② Attention → ＋X = R → ③ FFN RMSNorm → ④ SwiGLU → ＋R = Layer Output</p>
 <div class="pl-boundary"><div><strong>Layer ${l+1} Input</strong><small>完整 X [${shape}] · 当前 Token 行</small>${vector(m.input,'input')}</div><span>↓ 完整的 Pre-Norm Layer ↓</span><div><strong>Layer ${l+1} Output</strong><small>完整输出 [${shape}] · 当前 Token 行</small>${vector(m.output,'output')}</div></div>
 <div class="pl-modules">
 ${module('rms','① Attention 前 RMSNorm',`<p>输入 X [${shape}] → Q/K/V 输入 [${shape}]</p><div>RMS(X) = ${scalar(m.rms.divisor,'rmsDivisor')} · ε = ${scalar(m.rms.epsilon,'epsilon')}</div><div>本层 γ₁ ${vector(m.rms.gamma,'gamma1')}</div><div>归一化输出 ${vector(m.rms.output,'rms1Out')}</div><small>每个 Token 独立调整尺度，使用本层参数。</small>`)}
 ${module('attention','② Self-Attention → 第一次残差',`<p>[${shape}] → [${shape}] · ${c.heads} Q / ${c.kvHeads} KV · 每头 ${c.headDim} 维</p><div>Q/K/V 投影（仅 Q/K 用 RoPE）→ Score → Mask → Softmax → A×V</div><div>Q${v.head+1} 当前位置权重 ${scalar(r.weights[v.head][v.row],'weight',v.row)} · <button class="pl-summary-link" type="button" data-pf-module="attention-summary">查看完整权重与汇总</button></div><div>Concat → 输出投影 Y ${vector(m.projection,'projected')}</div><div>R = X + Y ${vector(m.residual,'residual')}</div>`)}
 ${module('ffnRms','③ FFN RMSNorm',`<p>Attention 残差 R [${shape}] → FFN 输入 [${shape}]</p><div>RMS(R) = ${scalar(m.ffnRms.divisor,'ffnDivisor')}</div><div>本层独立 γ₂ ${vector(m.ffnRms.gamma,'gamma2')}</div><div>SwiGLU 输入 ${vector(m.ffnRms.output,'rms2Out')}</div><small>先做 X + Y，再归一化；不是直接归一化 Attention 投影。</small>`)}
 ${module('swiglu','④ SwiGLU FFN → 第二次残差',`<p>[${m.T} × ${c.width}] → [${m.T} × ${c.intermediate}] → [${shape}]</p><div>Gate ${vector(r.gate,'gate')} · Up ${vector(r.up,'up')}</div><div>SiLU(Gate) ⊙ Up ${vector(r.activated,'activated')}</div><div>Down 输出 F ${vector(r.compressed,'compressed')}</div><div>Layer Output = R + F ${vector(r.output,'output')}</div>`)}
 </div>
 <div class="pl-links">${l>0?`<button type="button" data-pf-layer="${l-1}">← Layer ${l} Output</button><span>= 本层 Input</span>`:'<span>Layer 1 Input 来自 Token Embedding</span>'}<b>当前 Layer ${l+1} / ${c.layers}</b>${l<c.layers-1?`<span>本层 Output =</span><button type="button" data-pf-layer="${l+1}">Layer ${l+2} Input →</button>`:'<span>末层 Output → Final RMSNorm → Logits</span>'}</div>
 <p class="pl-note">向量仅列前 3 个真实分量，完整隐藏维 ${c.width}、FFN 中间维 ${c.intermediate}。层选择只读取记录；真实执行为逐 Token 的完整前向，不按点击顺序重新推理。</p>
 </article>`;
}

export const PREFILL_LAYER_CSS=`
#lab[data-prefill-pilot=true] .pl-overview{height:100%;display:flex;flex-direction:column;gap:4px;color:var(--ink)}
.pl-flow{font-size:13px;line-height:1.5;margin:0;color:var(--violet-dark)}
.pf-layer-progress{display:flex;align-items:center;gap:12px}.pf-layer-progress small{white-space:nowrap}
.pl-intro,.pl-note{font-size:12px;line-height:1.5;color:var(--muted);margin:0}
.pl-layers{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:4px}
.pl-layers button,.pl-module button,.pl-links button{background:white;border:1px solid var(--line);color:var(--violet-dark);border-radius:4px;padding:4px;font:12px/1.4 var(--sans);cursor:pointer}
.pl-layers button:hover,.pl-module button:hover,.pl-links button:hover{background:var(--violet-soft);border-color:var(--violet)}
.pl-layers button[aria-pressed=true]{background:var(--violet-soft);border-color:var(--violet);font-weight:650}
.pl-boundary{display:grid;grid-template-columns:1fr auto 1fr;gap:16px;align-items:center;border-block:1px solid var(--line);padding:3px 0}
.pl-boundary>div{display:grid;grid-template-columns:auto 1fr;gap:2px 12px;align-items:baseline}.pl-boundary strong{font-size:14px}.pl-boundary small{font-size:11px;color:var(--muted)}.pl-boundary .pl-vector{grid-column:1/-1}.pl-boundary>span{font-size:11px;color:var(--muted)}
.pl-modules{display:grid;grid-template-columns:1fr 1fr;gap:8px 24px;flex:1;align-content:space-evenly}
.pl-module{min-width:0;padding:2px 0 5px;border-bottom:1px solid var(--line);font-size:12px;line-height:1.45}
.pl-module header{display:flex;justify-content:space-between;gap:8px;align-items:center;margin-bottom:3px}.pl-module h3{font-size:15px;margin:0;color:var(--ink)}.pl-module header button{padding:3px 7px;flex:none}
.pl-module p{margin:0 0 4px;color:var(--muted);font-size:12px}.pl-module small{font-size:11px;color:var(--muted)}.pl-module .pl-summary-link{border:0;padding:0;background:transparent;text-decoration:underline;font-size:11px}
.pl-vector{white-space:nowrap;font:12px/1.5 var(--mono)}.pl-vector code,.pl-module code{font:12px/1.5 var(--mono);color:var(--violet-dark)}
.pl-links{display:flex;justify-content:center;align-items:center;gap:10px;font-size:12px;color:var(--muted)}.pl-links b{font-size:12px;color:var(--ink)}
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
