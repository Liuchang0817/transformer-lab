// Product routes, separate from the independent lesson's numeric calculation stages.
import {INFERENCE_PHASES} from './stage-navigation.js';
import {escapeHTML as esc} from './matrix-view.js';
export {INFERENCE_PHASES};
export const inferencePhase=id=>INFERENCE_PHASES.find(p=>p.id===id)??INFERENCE_PHASES[0];
export function journeyBreadcrumb(phase,detail=''){
 return `<nav class="journey-breadcrumb" aria-label="当前推理位置"><span>推理过程</span><span aria-hidden="true">›</span><strong>${inferencePhase(phase).label}</strong>${detail?`<span aria-hidden="true">›</span><span>${esc(detail)}</span>`:''}</nav>`;
}
export function journeyProgress(phase){
 return `<nav class="journey-progress" aria-label="推理主线阶段">${INFERENCE_PHASES.map((p,i)=>`<button type="button" data-inference-phase="${p.id}" ${p.id===phase?'aria-current="step"':''}><b>${i+1}</b><span>${p.label}</span></button>`).join('')}</nav>`;
}
export function renderJourneyPage({phase,record,lesson,question,config,tokenById}){
 const current=inferencePhase(phase),ready=Boolean(record&&config),T=record?.ids.length??0;
 if(phase==='input')return `<article class="journey-page" data-journey-page="input"><header><h1>输入准备</h1><p>先把问题变成完整 Prompt 的 Token 序列，再查表得到输入向量。</p></header><section class="journey-input"><h2>本次输入「${esc(question)}」</h2><div class="journey-input-path"><div><strong>真实 Tokenizer</strong><p>${ready?lesson.tokens.map(t=>`<span title="Token ID ${t.id} · Position ${t.position}">${esc(t.label)}<small>ID ${t.id}</small></span>`).join(''):'等待读取真实 Tokenizer 与推理记录'}</p></div><span>→</span><div><strong>完整聊天模板</strong><p>${ready?`${T} 个真实输入位置，包含角色标记与回答起点`:'等待真实记录'}</p></div><span>→</span><div><strong>Embedding 查表</strong><p>${ready?`输入矩阵 [${T}, ${config.width}]`:'等待真实模型配置'}</p></div></div><p>正文 Token 不等于完整模型输入。Qwen 的位置信息在后续 Attention 中通过 RoPE 处理，不与 Embedding 简单相加。</p></section>${ready?`<section class="journey-prompt"><h2>完整 Prompt · ${T} 个位置</h2><div>${record.ids.map((id,p)=>`<span title="Token ID ${id}"><small>${p}</small>${esc(tokenById(id))}</span>`).join('')}</div><p>来自输入记录 #${record.id}。模型已完成此记录的 Prefill；主线导航是在查看计算记录，不会逐算子暂停或重复执行推理。</p></section>`:''}<div class="journey-course-links"><span>需要更细的输入计算？</span><button type="button" data-open-course="0">独立学习 Tokenization</button><button type="button" data-open-course="1">独立学习 Embedding & Position</button></div></article>`;
 if(phase==='prefill')return '<article class="journey-page" data-journey-page="prefill"><h1>Prefill · Transformer Layer</h1><p role="status">等待本次真实 Prefill 记录完成。不会使用示例数据补齐。</p></article>';
 const info={
  first:{title:'第一个回答 Token',body:'主线中的 Final RMSNorm、Logits、概率与采样尚未组成完整教学页。本次先保留正确的阶段位置；这里没有执行采样，也没有生成回答 Token。',links:[[9,'Final RMSNorm & Logits'],[10,'Probability & Sampling']]},
  decode:{title:'Decode',body:'主线的 Decode 页面尚未完整接入。后续会展示新 Token 输入、历史 KV Cache 复用与新 KV 追加；本页不会启动 Decode 或假装已生成 Token。',links:[[11,'Autoregressive Generation']]},
  stop:{title:'停止与完整回答',body:'主线的停止条件、完整回答和生成记录尚未整合。本页保留 EOS、长度限制与回答展示的后续位置，不把示例文本当作实际生成结果。',links:[[11,'Autoregressive Generation']]},
 }[phase];
 return `<article class="journey-page journey-pending" data-journey-page="${phase}"><header><span class="journey-status">主线位置已建立 · 教学内容待接入</span><h1>${info?.title??current.label}</h1><p>${info?.body??''}</p></header><section><h2>仍然处于同一次推理主线</h2><p>${ready?`当前已有输入记录 #${record.id} 的 ${T} 个 Prompt 位置和完整 Prefill 结果。`:'等待真实模型记录。'}切换导航只改变查看位置，不会触发生成。</p></section><div class="journey-course-links"><span>已有独立课程可供查看（会切换到自由探索）：</span>${(info?.links??[]).map(([id,label])=>`<button type="button" data-open-course="${id}">独立学习 ${label}</button>`).join('')}</div><p class="journey-pending-note">本页是明确标注的主线占位，不代表上述阶段已完成。可随时返回 Prefill，继续查看原来的 Layer 与模块进度。</p></article>`;
}
export const INFERENCE_CSS=`
body:has(#lab[data-inference=true]) #header-context{display:none}
#lab[data-inference=true] .workspace-heading,#lab[data-inference=true] .workspace-options,#lab[data-inference=true] .scene-footnote,#lab[data-inference=true] .generation-dock,#lab[data-inference=true] #transport-explanation{display:none}
#lab[data-inference=true] #stage-input-context{display:block;padding:10px 22px 0;flex:none}
#lab[data-inference=true] .visualization-scroll{padding:10px 22px;display:block;overflow:auto}
#lab[data-inference=true] #stage-content{height:100%;min-height:0}
#lab[data-inference=true] .transport{padding:9px 18px;background:white}
#lab[data-inference=true] .transport-main{flex-wrap:nowrap;gap:10px}
#lab[data-inference=true] #execution-controls{margin-left:auto;min-width:0;flex:1}
#lab[data-inference=true] .transport-buttons{display:contents}
#lab[data-inference=true] #previous{order:0;flex:none}#lab[data-inference=true] #execution-controls{order:1}#lab[data-inference=true] #next{order:2;flex:none}
#lab[data-inference=true] .transport :is([data-playback-toggle],[data-step-restart],[data-stage-restart],.transport-mode-label,.transport-caption){display:none!important}
#lab[data-inference=true] .transport .button{font-size:12px;white-space:nowrap;padding-inline:10px}
.journey-breadcrumb{display:flex;align-items:center;gap:9px;color:var(--muted);font-size:12px;line-height:1.5;margin-bottom:6px}.journey-breadcrumb strong{font-weight:500;color:var(--violet-dark)}
.journey-progress{display:flex;justify-content:center;align-items:center;gap:7px;min-width:0}
.journey-progress button{display:flex;align-items:center;gap:5px;border:0;background:transparent;color:var(--muted);padding:4px 0;font:11px var(--sans);white-space:nowrap;cursor:pointer}
.journey-progress b{display:grid;place-items:center;width:18px;height:18px;border-radius:50%;background:var(--paper);font-weight:500}
.journey-progress [aria-current=step]{color:var(--violet-dark);font-weight:600}.journey-progress [aria-current=step] b{background:var(--violet);color:white}
.journey-module-page{display:block;text-align:center;font-size:10px;line-height:1.4;color:var(--muted);margin-top:2px}
.journey-page{height:100%;display:flex;flex-direction:column;justify-content:space-evenly;gap:16px;color:var(--ink)}
.journey-page h1{font-size:25px;margin:0 0 6px;line-height:1.4}.journey-page h2{font-size:17px;margin:0 0 12px}.journey-page p{font-size:14px;line-height:1.7;margin:0;color:var(--muted)}
.journey-input-path{display:grid;grid-template-columns:1fr auto 1fr auto 1fr;gap:16px;align-items:center;margin-bottom:14px}.journey-input-path>div{min-height:100px;background:var(--paper);border:1px solid var(--line);padding:14px;border-radius:5px}
.journey-input-path>span{color:var(--violet);font-size:22px}.journey-input-path p>span{display:inline-flex;flex-direction:column;gap:2px;margin:6px 5px 0 0;color:var(--violet-dark);padding:3px 6px;background:var(--violet-soft);border-radius:3px}.journey-input-path small{font:10px var(--mono)}
.journey-prompt>div{display:flex;gap:5px;flex-wrap:wrap;margin-bottom:10px}.journey-prompt>div>span{display:flex;gap:5px;align-items:center;border:1px solid var(--line);border-radius:3px;padding:3px 6px;font-size:12px}.journey-prompt small{font:10px var(--mono);color:var(--muted)}
.journey-course-links{display:flex;flex-wrap:wrap;align-items:center;gap:12px;font-size:13px;color:var(--muted)}.journey-course-links button{background:white;color:var(--violet-dark);border:1px solid var(--line);border-radius:4px;padding:7px 12px;font-size:13px;cursor:pointer}
.journey-pending{max-width:850px;justify-content:center;gap:30px}.journey-status{display:inline-block;padding:5px 10px;background:var(--violet-soft);color:var(--violet-dark);border-radius:4px;font-size:13px;margin-bottom:12px}.journey-page .journey-pending-note{font-size:12px}
@media(max-width:1200px){.journey-progress button span{font-size:10px}.journey-progress{gap:5px}}
@media(max-width:760px){#lab[data-inference=true] .transport-main{flex-wrap:wrap}#lab[data-inference=true] #execution-controls{order:3;flex:1 0 100%}.journey-progress{flex-wrap:wrap}.journey-input-path{grid-template-columns:1fr}.journey-page{height:auto}.journey-input-path>span{transform:rotate(90deg);justify-self:center}#lab[data-inference=true] #stage-content{height:auto}}
`;
