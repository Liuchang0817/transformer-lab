// Page 1 only: present recorded projections without recomputing or changing tensors.
import {escapeHTML as esc} from './matrix-view.js';

export function qkvDiagram({projection:p,c,query,head,a,lesson}){
 const token=lesson.tokens.find(t=>t.position===query)?.label??`位置 ${query}`;
 const roles=[['Q','Query · 查询','我想寻找什么信息？'],['K','Key · 匹配','我如何与其他 Query 匹配？'],['V','Value · 内容','我能够提供什么内容？']];
 return `<div class="qkv-flow" aria-label="同一个 Token 的输入 X 分成 Q、K、V 三条可学习投影路径">
  <div class="qkv-source"><strong>X</strong><span>当前 Token「<b>${esc(token)}</b>」的输入隐藏表示</span><small>当前层归一化后 · ${p.input.length} 维</small></div>
  <div class="qkv-branches">${roles.map(([name,role,question])=>`<div class="qkv-branch qkv-${name.toLowerCase()}" data-qkv-path="${name}">
   <div class="qkv-projection"><span>W<sub>${name}</sub></span><small>可学习投影 · + b<sub>${name}</sub></small></div>
   <span class="qkv-arrow" aria-hidden="true">↓</span>
   <div class="slide-role"><div class="qkv-role-title"><strong>${name}${name==='V'?'':'<sup>0</sup>'}</strong><span>${role}</span></div><p>${question}</p>
    <small class="qkv-state">${name==='V'?'不进行 RoPE 旋转':'RoPE 前'} · ${name==='Q'?`Query Head ${head+1}`:`共享 KV Head ${a.kv+1}`}</small>
    <div class="qkv-vector" aria-label="${name} 前五个真实分量"><span>[</span>${Array.from(p[name].subarray(0,5),(x,d)=>`<span class="qkv-component" data-raw-value="${x}" data-role="${name}" data-dim="${d}" title="真实值 ${x}">${Number(x.toPrecision(3))}</span>`).join('<span class="qkv-comma">, </span>')}<span>, …]</span></div>
   </div>
  </div>`).join('')}</div>
  <p class="qkv-dimension-note">这里只展示前 5 个分量，完整向量维度为 ${c.headDim}。<span>这是所选 Head 的表示；Q⁰ / K⁰ 为 RoPE 前，V 不旋转。</span></p>
  <p class="qkv-full-dimensions">完整投影：Q⁰ ${c.tensors.q_proj[0]} 维（${c.heads} 个头）；K⁰ / V ${c.tensors.k_proj[0]} / ${c.tensors.v_proj[0]} 维（各 ${c.kvHeads} 个共享头）。</p>
 </div>`;
}

export const QKV_CSS=`
/* Every rule is scoped to the first guided Attention page. */
body:has(.attention-guide[data-guide-step="1"]) .generation-dock{display:none}
.attention-lesson:has(.attention-guide[data-guide-step="1"]){gap:8px}
.attention-lesson:has(.attention-guide[data-guide-step="1"]) .attention-context{column-gap:12px;row-gap:8px}
.attention-lesson:has(.attention-guide[data-guide-step="1"]) .attention-context>h2{flex-basis:100%;margin:0 0 2px;font-size:26px;line-height:1.35;color:#182238}
.attention-lesson:has(.attention-guide[data-guide-step="1"]) .attention-context .attention-case{display:inline;font-size:14px;color:#526078}
.attention-lesson:has(.attention-guide[data-guide-step="1"]) .attention-context>label:not(.attention-token-select){margin-left:auto}
.attention-lesson:has(.attention-guide[data-guide-step="1"]) [data-attention-inspect],.attention-lesson:has(.attention-guide[data-guide-step="1"]) [data-attention-mode]{display:none}
.attention-lesson:has(.attention-guide[data-guide-step="1"]) .attention-token-strip button[aria-pressed=true]{background:#ede5ff;color:#6638c3;border-color:#9d7be2;outline:2px solid #b39aea;font-weight:700}
.attention-guide[data-guide-step="1"]{grid-template-rows:auto minmax(0,1fr) auto;gap:12px}
.attention-guide[data-guide-step="1"]>h2{display:none}
.attention-guide[data-guide-step="1"] .guide-rule{background:#f7f5fc;border-radius:10px;padding:16px 18px;gap:12px}
.attention-guide[data-guide-step="1"] .guide-formula{font-size:32px}
.attention-guide[data-guide-step="1"] .slide-projections{justify-content:space-around;gap:24px;flex-wrap:nowrap}
.attention-guide[data-guide-step="1"] .guide-caption{font-size:15px;line-height:1.5}
.attention-guide[data-guide-step="1"] .guide-visual{justify-content:center}
.attention-guide[data-guide-step="1"] .guide-result{display:grid;grid-template-columns:minmax(0,1fr);gap:10px;background:none;border:0;padding:0;font-family:inherit}
.attention-guide[data-guide-step="1"] .qkv-summary,.attention-guide[data-guide-step="1"] .qkv-next{display:grid;grid-template-columns:auto minmax(0,1fr);align-items:center;column-gap:20px;padding:12px 16px;border-radius:8px;background:#f7f5fc;font-size:15px;line-height:1.6}
.attention-guide[data-guide-step="1"] .qkv-summary strong,.attention-guide[data-guide-step="1"] .qkv-next strong{font-size:16px;color:#32274c}
.attention-guide[data-guide-step="1"] .qkv-summary p,.attention-guide[data-guide-step="1"] .qkv-next p{margin:0;font-size:15px;line-height:1.6}
.attention-guide[data-guide-step="1"] .qkv-next{background:#faf9fd}
.attention-guide[data-guide-step="1"] .qkv-next small{display:block;color:#695b85;font:14px/1.6 system-ui,sans-serif}
.attention-guide[data-guide-step="1"] .qkv-flow{width:100%}
.attention-guide[data-guide-step="1"] .qkv-source{display:flex;justify-content:center;align-items:center;gap:12px;position:relative;padding:0 0 24px;color:#3d3651;font-size:15px}
.attention-guide[data-guide-step="1"] .qkv-source>strong{font:italic 27px/1.1 Cambria,serif;color:#493978}
.attention-guide[data-guide-step="1"] .qkv-source small{color:#6b7283;font-size:13px}
.attention-guide[data-guide-step="1"] .qkv-source:after{content:'';position:absolute;bottom:0;left:50%;height:18px;border-left:2px solid #b9b0c9}
.attention-guide[data-guide-step="1"] .qkv-branches{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:24px;position:relative}
.attention-guide[data-guide-step="1"] .qkv-branches:before{content:'';position:absolute;left:calc((100% - 48px)/6);right:calc((100% - 48px)/6);top:0;border-top:2px solid #b9b0c9}
.attention-guide[data-guide-step="1"] .qkv-branch{--qkv-color:#7141bc;--qkv-tint:#f5f0fc;position:relative;padding-top:22px;min-width:0;color:var(--qkv-color);text-align:center}
.attention-guide[data-guide-step="1"] .qkv-k{--qkv-color:#256eac;--qkv-tint:#edf6fc}
.attention-guide[data-guide-step="1"] .qkv-v{--qkv-color:#267f57;--qkv-tint:#edf8f1}
.attention-guide[data-guide-step="1"] .qkv-branch:before{content:'';position:absolute;top:0;left:50%;height:22px;border-left:2px solid var(--qkv-color)}
.attention-guide[data-guide-step="1"] .qkv-projection{display:flex;align-items:center;justify-content:center;gap:10px}
.attention-guide[data-guide-step="1"] .qkv-projection>span{font:italic 27px/1.1 Cambria,serif}
.attention-guide[data-guide-step="1"] .qkv-projection small{font-size:13px}
.attention-guide[data-guide-step="1"] .qkv-arrow{display:block;font:25px/1.1 sans-serif;margin:2px 0 6px}
.attention-guide[data-guide-step="1"] .slide-role{display:block;padding:14px 8px 12px;border:0;border-top:3px solid var(--qkv-color);border-radius:6px;background:var(--qkv-tint);text-align:center}
.attention-guide[data-guide-step="1"] .qkv-role-title{display:flex;align-items:baseline;justify-content:center;gap:9px}
.attention-guide[data-guide-step="1"] .qkv-role-title strong{font:600 25px/1.1 Cambria,serif}
.attention-guide[data-guide-step="1"] .qkv-role-title sup{font-size:.65em;line-height:0}
.attention-guide[data-guide-step="1"] .qkv-role-title span{font-size:15px;font-weight:600}
.attention-guide[data-guide-step="1"] .slide-role p{font-size:16px;line-height:1.4;color:#27344a;margin:6px 0}
.attention-guide[data-guide-step="1"] .qkv-state{display:block;font-size:12px;line-height:1.4;color:#647087}
.attention-guide[data-guide-step="1"] .qkv-vector{display:block;min-height:24px;margin-top:8px;font:13px/1.8 Consolas,monospace;color:#27344a;font-variant-numeric:tabular-nums}
.attention-guide[data-guide-step="1"] .qkv-component{white-space:nowrap}
.attention-guide[data-guide-step="1"] .qkv-dimension-note{margin:13px 0 0;text-align:center;font-size:14px;line-height:1.6;color:#526078}
.attention-guide[data-guide-step="1"] .qkv-dimension-note span{margin-left:8px}
.attention-guide[data-guide-step="1"] .qkv-full-dimensions{margin:2px 0 0;text-align:center;font-size:13px;line-height:1.5;color:#6b7283}
@media(min-width:761px) and (max-height:800px){
 .attention-guide[data-guide-step="1"]{gap:8px}
 .attention-lesson:has(.attention-guide[data-guide-step="1"]) .attention-context>h2{font-size:24px}
 .attention-guide[data-guide-step="1"] .guide-rule{padding:10px 14px;gap:8px}
 .attention-guide[data-guide-step="1"] .guide-formula{font-size:30px}
 .attention-guide[data-guide-step="1"] .slide-role{padding:9px 6px!important}
 .attention-guide[data-guide-step="1"] .qkv-summary,.attention-guide[data-guide-step="1"] .qkv-next{padding:8px 12px;column-gap:14px}
 .attention-guide[data-guide-step="1"] .qkv-source{padding-bottom:20px}
 .attention-guide[data-guide-step="1"] .qkv-dimension-note{margin-top:8px}
 .attention-guide[data-guide-step="1"] .qkv-branch{padding-top:14px}
 .attention-guide[data-guide-step="1"] .qkv-branch:before{height:14px}
 .attention-guide[data-guide-step="1"] .qkv-projection>span{font-size:25px;line-height:1}
 .attention-guide[data-guide-step="1"] .qkv-projection sub{font-size:.7em;line-height:0}
 .attention-guide[data-guide-step="1"] .qkv-arrow{font-size:22px;line-height:1;margin:0 0 4px}
 .attention-guide[data-guide-step="1"] .qkv-vector{margin-top:6px}
}
@media(min-width:761px) and (max-width:1150px){
 .attention-guide[data-guide-step="1"] .qkv-branches{gap:12px}
 .attention-guide[data-guide-step="1"] .qkv-branches:before{left:calc((100% - 24px)/6);right:calc((100% - 24px)/6)}
 .attention-guide[data-guide-step="1"] .qkv-source{flex-wrap:wrap;gap:6px 10px}
 .attention-guide[data-guide-step="1"] .guide-result{grid-template-columns:1fr 1fr;align-items:start}
 .attention-guide[data-guide-step="1"] .qkv-summary,.attention-guide[data-guide-step="1"] .qkv-next{grid-template-columns:1fr;gap:3px;height:100%}
}
@media(min-width:761px) and (max-width:1150px) and (max-height:800px){
 .attention-guide[data-guide-step="1"] .qkv-source{padding-bottom:10px}
 .attention-guide[data-guide-step="1"] .qkv-source:after{height:10px}
 .attention-guide[data-guide-step="1"] .qkv-branch{padding-top:10px}
 .attention-guide[data-guide-step="1"] .qkv-branch:before{height:10px}
 .attention-guide[data-guide-step="1"] .qkv-arrow{font-size:20px;margin-bottom:0}
 .attention-guide[data-guide-step="1"] .slide-role{padding:6px!important}
 .attention-guide[data-guide-step="1"] .qkv-vector{line-height:1.6}
 .attention-guide[data-guide-step="1"] .qkv-dimension-note{margin-top:4px}
}
@media(max-width:760px){
 .attention-lesson:has(.attention-guide[data-guide-step="1"]) .attention-context>h2{font-size:22px}
 .attention-guide[data-guide-step="1"]{height:auto;grid-template-rows:auto auto auto}
 .attention-guide[data-guide-step="1"] .guide-formula{font-size:28px}
 .attention-guide[data-guide-step="1"] .slide-projections{flex-direction:row;flex-wrap:wrap;gap:14px 20px}
 .attention-guide[data-guide-step="1"] .guide-rule{padding:12px}
 .attention-guide[data-guide-step="1"] .qkv-source{flex-wrap:wrap;gap:5px 8px}
 .attention-guide[data-guide-step="1"] .qkv-source small{flex-basis:100%}
 .attention-guide[data-guide-step="1"] .qkv-branches{gap:7px}
 .attention-guide[data-guide-step="1"] .qkv-branches:before{left:calc((100% - 14px)/6);right:calc((100% - 14px)/6)}
 .attention-guide[data-guide-step="1"] .qkv-projection{flex-direction:column;gap:0}
 .attention-guide[data-guide-step="1"] .qkv-projection small{font-size:12px}
 .attention-guide[data-guide-step="1"] .slide-role{padding:10px 4px}
 .attention-guide[data-guide-step="1"] .qkv-role-title{flex-direction:column;align-items:center;gap:2px}
 .attention-guide[data-guide-step="1"] .qkv-role-title span{font-size:13px}
 .attention-guide[data-guide-step="1"] .slide-role p{font-size:15px;min-height:72px}
 .attention-guide[data-guide-step="1"] .qkv-vector{display:flex;flex-wrap:wrap;justify-content:center;font-size:13px;gap:0;line-height:1.8}
 .attention-guide[data-guide-step="1"] .qkv-component{flex-basis:80%}
 .attention-guide[data-guide-step="1"] .qkv-comma{display:none}
 .attention-guide[data-guide-step="1"] .qkv-state{min-height:54px}
 .attention-guide[data-guide-step="1"] .qkv-summary,.attention-guide[data-guide-step="1"] .qkv-next{grid-template-columns:1fr;gap:4px}
 .attention-guide[data-guide-step="1"] .qkv-dimension-note span{display:block;margin:0}
}
`;
