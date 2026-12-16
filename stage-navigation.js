// Teaching navigation only. Model stages, tensor indices and worker routes stay 0–11.
export const TEACHING_NAVIGATION = [
  {stage:0,label:'Tokenization',group:'输入处理'},
  {stage:1,label:'Embedding & Position'},
  {stage:2,label:'RMSNorm',group:'Transformer Layer × 24'},
  {stage:4,label:'Attention',members:[3,4,5,6]},
  {stage:7,label:'FFN RMSNorm'},
  {stage:8,label:'SwiGLU FFN'},
  {stage:9,label:'Final RMSNorm & Logits',group:'输出生成'},
  {stage:10,label:'Probability & Sampling'},
  {stage:11,label:'Autoregressive Generation'},
].map((item,i)=>({...item,number:i+1}));
export const ATTENTION_NAV_PAGES=['认识 Q/K/V','计算匹配分数','Causal Mask','Softmax','Attention × Value','多头拼接与残差'];
export const navigationStage = stage => TEACHING_NAVIGATION.find(item=>(item.members??[item.stage]).includes(stage));
export const INFERENCE_PHASES=[
 {id:'input',label:'输入准备',detail:'Tokenization · Embedding · Position'},
 {id:'prefill',label:'Prefill',detail:'完整 Prompt · 逐层计算 · KV Cache'},
 {id:'first',label:'第一个回答 Token',detail:'Final RMSNorm · Logits · 采样'},
 {id:'decode',label:'Decode',detail:'复用 Layer · KV Cache · 逐 Token 生成'},
 {id:'stop',label:'停止与完整回答',detail:'EOS · 长度限制 · 输出回答'},
];
export function navigationMarkup(){
 const button=(stage,number,label)=>`<button type="button" class="stage-nav-button" data-stage="${stage}" data-nav-main><span class="stage-number">${String(number).padStart(2,'0')}</span><span class="stage-name">${label}</span><span class="stage-state" aria-hidden="true"></span></button>`;
 const courses=TEACHING_NAVIGATION.map(item=>{
  const heading=item.group?`<div class="stage-group">${item.group}</div>`:'';
  const main=button(item.stage,item.number,item.label);
  if(item.stage!==4)return heading+main;
  return `${heading}<div class="attention-navigation">${main}<div class="attention-nav-pages" aria-label="Attention 六页课程">${ATTENTION_NAV_PAGES.map((label,i)=>`<button type="button" data-attention-page="${i+1}" disabled><span>${i+1}</span>${label}<small aria-hidden="true"></small></button>`).join('')}<details class="attention-compute-routes"><summary>可选计算视图</summary><small>这些计算已包含在上方课程中，可单独查看。</small>${[[3,'Q/K/V 投影'],[5,'Attention × Value'],[6,'输出投影与残差']].map(([stage,label])=>`<button type="button" data-stage="${stage}" data-nav-compute>${label}</button>`).join('')}</details></div></div>`;
 }).join('');
 return `<style>${NAVIGATION_CSS}</style><section class="inference-navigation" aria-label="一次完整的 LLM 推理"><h2>一次完整的 LLM 推理</h2>${INFERENCE_PHASES.map((p,i)=>`<button type="button" class="stage-nav-button inference-nav-button" data-inference-phase="${p.id}" ${p.id==='prefill'?'data-prefill-entry':''}><span class="stage-number">${i+1}</span><span class="stage-name"><b>${p.label}</b><small>${p.detail}</small></span></button>`).join('')}</section><section class="independent-navigation" aria-label="独立计算学习"><h2>独立计算学习 <small>自由探索</small></h2>${courses}</section>`;
}
const NAVIGATION_CSS=`
#stage-nav .inference-navigation,#stage-nav .independent-navigation{display:flex;flex-direction:column;flex:none}
#stage-nav :is(.inference-navigation,.independent-navigation)>h2{font:600 12px/1.5 var(--sans);margin:0 5px 8px;color:var(--ink)}
#stage-nav .independent-navigation{margin-top:17px;padding-top:13px;border-top:1px solid var(--line)}
#stage-nav .independent-navigation>h2 small{color:var(--muted);font-size:10px;font-weight:400;margin-left:6px}
#stage-nav .inference-nav-button{min-height:46px;align-items:center}
#stage-nav .inference-nav-button b{display:block;font-size:13px;font-weight:600}#stage-nav .inference-nav-button small{display:block;color:var(--muted);font-size:10px;margin-top:2px;font-weight:400}
#stage-nav .independent-navigation .stage-group{display:none}
#lab[data-nav=collapsed] #stage-nav h2{display:none}#lab[data-nav=collapsed] #stage-nav .independent-navigation{padding-top:8px;margin-top:8px}
@media(max-width:760px){#stage-nav .inference-navigation,#stage-nav .independent-navigation{flex-direction:row;gap:4px}#stage-nav .independent-navigation{margin:0;padding:0 0 0 5px;border-top:0;border-left:1px solid var(--line)}#stage-nav h2{display:none}}
#stage-nav .stage-nav-button{min-height:35px;padding-block:6px}
#stage-nav .attention-nav-pages{margin:0 2px 5px 26px;border-left:1px solid #dfd5ed;padding:3px 0 3px 8px}
#stage-nav .attention-nav-pages>button{display:flex;align-items:center;gap:7px;width:100%;border:0;background:transparent;text-align:left;padding:5px 5px;min-height:28px;border-radius:4px;color:#7b7288;font-size:12px;line-height:1.4;cursor:pointer}
#stage-nav .attention-nav-pages>button>span{font:10px var(--mono);width:12px;color:#a598b4;flex-shrink:0}
#stage-nav .attention-nav-pages>button>small{margin-left:auto;font-size:11px;color:#73927a}
#stage-nav .attention-nav-pages>button:disabled{cursor:default;opacity:.65}
#stage-nav .attention-nav-pages>button[aria-current=page]{background:#eee7fb;color:#654496;font-weight:600}
#stage-nav .attention-nav-pages>button:not(:disabled):hover{background:#f4eefb;color:#654496}
#stage-nav .attention-compute-routes{font-size:11px;color:#8c8098;margin-top:6px}
#stage-nav .attention-compute-routes summary{cursor:pointer;font-size:11px;padding:4px}
#stage-nav .attention-compute-routes>small{display:block;padding:4px 5px;line-height:1.5;font-size:10px}
#stage-nav [data-nav-compute]{display:block;width:100%;background:#faf8fd;border:0;border-radius:4px;text-align:left;font-size:11px;color:#7f6b92;padding:5px;margin-top:3px;cursor:pointer}
#stage-nav [data-nav-compute][aria-current=page]{color:#624387;background:#eee7f7}
#lab[data-nav=collapsed] .attention-nav-pages{display:none}
@media(max-width:1240px){#lab[data-inspector=open] .attention-nav-pages{display:none}}
@media(max-width:760px){#stage-nav .attention-navigation{display:contents}#stage-nav .attention-nav-pages{display:none}#stage-nav .stage-nav-button{min-height:32px;padding:5px}}
`;
