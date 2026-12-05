// View composition only. All numerical inputs are existing forward records.
import { rankedFor } from './computation-lesson.js';
import { teachingFrame, renderTeachingFrame } from './teaching-animation.js';
import { attentionRow, attentionContribution, samplingReason } from './inference-explorer.js';
const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const n=x=>Number.isFinite(x)?Number(x.toPrecision(5)).toString():x===-Infinity?'−∞':'—';
const pct=x=>`${(x*100).toFixed(2)}%`;
const arrow='<span class="diagram-arrow" aria-hidden="true">→</span>';
const action=(key,title,sub='',kind='')=>`<button type="button" class="compute-node ${kind}" data-inspect-node="${key}"><strong>${title}</strong><small>${sub}</small></button>`;
const caption=(title,sub)=>`<div class="visual-caption"><span>${title}</span><small>${sub}</small></div>`;
const clamp=(x,max)=>Math.max(0,Math.min(max,Number(x)||0));

function vector(key,title,values,o,{offset=0,width=32,kind=''}={}){
  const total=values?.length??(key==='H'?64:896),start=Math.floor(clamp(o.tensorComponent,total-1)/width)*width;
  const page=Array.from({length:Math.min(width,total-start)},(_,j)=>start+j);
  let max=0;for(const d of page)max=Math.max(max,Math.abs(values?.[d]??0));
  return `<div class="visual-vector ${kind}">${caption(title,`[${total}]${offset?` · 全局起点 ${offset}`:''}`)}<div class="vector-pixels">${page.map(d=>{
    const x=values?.[d],alpha=Number.isFinite(x)?.12+.8*Math.abs(x)/(max||1):.04;
    return `<button type="button" data-select-tensor="${key}" data-dimension="${d}" aria-label="${title} 分量 ${d} = ${n(x)}" aria-pressed="${o.symbol===key&&o.tensorComponent===d}" style="--intensity:${alpha};--sign:${x<0?'37,122,166':'107,78,185'};color:${alpha>.55?'#fff':'#47354f'}"><span>${o.depth==='intuition'?d:n(x)}</span></button>`;
  }).join('')}</div><small class="vector-range">${start}–${start+page.length-1} · ${values?'真实数值，点击查看分量':'等待模型数值'}</small></div>`;
}
function norm(o,a,row){
  const second=o.stage===7,final=o.stage===9;
  const input=final?row?.layers[23].output:second?a?.residual:a?.input;
  const r=final?row?.final:second?a?.rms2:a?.rms1;
  return `<div class="norm-diagram">${vector(second?'R':'x',second?'注意力残差 R':final?'第 24 层输出':'本层输入 X',input,o)}${arrow}${action('norm','RMSNorm',`÷ ${n(r?.divisor)} · × γ`,'active-node')}${arrow}${vector(final?'h':'y','归一化输出',r?.out,o)}</div><div class="visual-equation">${action('norm','896 项共用一个除数',`均方 ${n(r?.meanSquare)} · RMS ${n(r?.rms)} · ε = 10⁻⁶`)}</div>`;
}
function qkv(o,a){
  const h=o.head??0,kv=Math.floor(h/7),component=o.projectionComponent??0,start=Math.floor(component/8)*8;
  return `<div class="projection-diagram"><div class="projection-source">${vector('x','归一化输入 x',a?.rms1.out,o,{width:16})}<span class="branch-stem" aria-hidden="true"></span></div><div class="projection-branches">${[['Q',h,896,a?.qRaw,'qRaw'],['K',kv,128,a?.kRaw,'kRaw'],['V',kv,128,a?.v,'v']].map(([name,head,rows,values,key])=>`<section class="projection-lane ${name.toLowerCase()}-lane"><div class="projection-label"><b>${name}</b><span>${name==='Q'?'查询':'共享 KV 组'} · Head ${head+1}</span></div>${action(`W${name.toLowerCase()}`,`W${name.toLowerCase()}`,`[${rows}, 896] · 线性投影`)}${arrow}<div class="projection-values">${Array.from({length:8},(_,j)=>start+j).map(d=>`<button type="button" data-projection-cell="${name}:${d}" aria-pressed="${o.projectionName===name&&component===d}"><small>${d}</small><b>${n(values?.[head*64+d])}</b></button>`).join('')}</div><small>本头 [64]${name==='V'?' · 不施加 RoPE':` · <button type="button" class="text-button" data-inspect-node="rope">RoPE 旋转 ↗</button>`}</small></section>`).join('')}</div></div><div class="gqa-inline"><span>GQA</span>Q${h+1} → K${kv+1} / V${kv+1}<small>Q1–7 共享 KV1 · Q8–14 共享 KV2</small></div>`;
}
function attention(o,a,T){
  const query=o.row,head=o.head??0,key=clamp(o.explorer?.keyPosition??query,T-1),view=o.stage===5?'actual':o.explorer?.attentionView??'masked';
  const rs=Math.floor(query/12)*12,cs=Math.floor(key/12)*12;
  const queries=Array.from({length:Math.min(12,T-rs)},(_,i)=>rs+i),keys=Array.from({length:Math.min(12,T-cs)},(_,i)=>cs+i);
  const rows=queries.map(i=>attentionRow(o.rows,o.layerIndex,i,head,T));
  let max=0;for(const r of rows)for(const j of keys)if(Number.isFinite(r[view][j]))max=Math.max(max,Math.abs(r[view][j]));
  const data=attentionRow(o.rows,o.layerIndex,query,head,T),d=clamp(o.explorer?.outputDimension??o.tensorComponent,63);
  const heatmap=`<div class="heatmap-toolbar"><div class="heatmap-views">${[['raw','QKᵀ'],['scaled','÷ √64'],['masked','Mask'],['actual','Softmax']].map(([value,label])=>`<button type="button" data-attention-view="${value}" aria-pressed="${view===value}">${label}</button>`).join('')}</div><label>键窗口 <input type="number" data-key-window min="0" max="${T-1}" value="${key}"></label></div><div class="main-heatmap-scroll"><table class="main-heatmap"><caption>Query 行 × Key 列 · 查询头 ${head+1} → KV${Math.floor(head/7)+1} · 全矩阵 [${T}, ${T}]</caption><thead><tr><th>Q ＼ K</th>${keys.map(j=>`<th><small>${j}</small>${o.tokenById(o.trace.ids[j])}</th>`).join('')}</tr></thead><tbody>${queries.map((i,index)=>`<tr><th><small>${i}</small>${o.tokenById(o.trace.ids[i])}</th>${keys.map(j=>{const x=rows[index][view][j],masked=j>i&&['masked','actual'].includes(view);return `<td><button type="button" class="${masked?'masked':Math.abs(x)/(max||1)>.55?'strong-value':''}" data-attention-cell="${i}:${j}" aria-pressed="${i===query&&j===key}" aria-label="Query ${i} Key ${j} ${n(x)}${masked?' 被遮罩':''}" style="--heat:rgba(${x<0?'37,122,166':'105,76,185'},${.06+.74*Math.abs(Number.isFinite(x)?x:0)/(max||1)})">${masked?(view==='actual'?'0':'−∞'):o.depth==='intuition'&&view==='actual'?pct(x):n(x)}</button></td>`;}).join('')}</tr>`).join('')}</tbody></table></div>`;
  let aggregation='';
  if(o.stage===5){
    const c=attentionContribution(o.rows,o.layerIndex,query,head,d,T),maxTerm=Math.max(1e-12,...c.terms.map(t=>Math.abs(t.contribution)));
    aggregation=`<div class="contribution-strip">${caption(`Value 对 H[${d}] 的贡献`,`完整求和 ${n(c.sum)} · 实际 ${n(c.actual)}`)}<div class="contribution-bars">${c.terms.map(t=>`<button type="button" data-attention-key="${t.position}" aria-pressed="${t.position===key}" title="位置 ${t.position}：${n(t.weight)} × ${n(t.value)} = ${n(t.contribution)}"><i style="height:${Math.abs(t.contribution)/maxTerm*100}%" class="${t.contribution<0?'negative':''}"></i><small>${t.position}</small></button>`).join('')}</div>${vector('H','当前头输出 H',a?.mixed.slice(head*64,head*64+64),{...o,tensorComponent:d},{width:32})}</div>`;
  }
  return heatmap+`<div class="attention-selection"><span>Q${query} → K${key}</span><strong>${n(data[view][key])}</strong><small>${key>query?'未来位置不能进入实际聚合':'点击单元格检查点积与归一化'}</small><button type="button" class="text-button" data-inspector-tab="details">查看计算 ↗</button></div>`+aggregation;
}
function residual(o,a){
  return `<div class="head-composition">${Array.from({length:14},(_,h)=>`<button type="button" data-pick-head="${h}" aria-pressed="${h===o.head}"><small>H${h+1}</small><b>${n(a?.mixed[h*64])}</b><span>64</span></button>`).join('')}</div><div class="diagram-row">${action('H','concat','14 × 64 → 896')}${arrow}${action('O','Wₒ','[896, 896]')}${arrow}${action('R','＋ X','残差旁路保留本层输入')}</div><div class="residual-vectors">${vector('x','本层输入 X',a?.input,o)}<span>＋</span>${vector('O','注意力更新 O',a?.projected,o)}<span>＝</span>${vector('R','残差结果 R',a?.residual,o)}</div>`;
}
function ffn(o,a){
  const feature=clamp(o.explorer?.featureDimension??o.tensorComponent,4863),g=a?.gate[feature],u=a?.up[feature],s=Number.isFinite(g)?g/(1+Math.exp(-g)):undefined;
  return `<div class="ffn-diagram"><div class="ffn-input">${action('y','RMSNorm₂ 输出','896 维 · 同一位置')}</div><div class="ffn-fork"><div>${action('g','Gate projection','896 → 4864')}${arrow}${action('silu','SiLU(gate)',`${n(g)} → ${n(s)}`,'gate-node')}</div><div>${action('u','Up projection','896 → 4864')}${arrow}<div class="ffn-up-value">u[${feature}] = ${n(u)}</div></div></div><div class="ffn-product">${action('product','⊙',`特征 ${feature} · ${n(a?.activated[feature])}`,'active-node')}${arrow}${action('D','Down projection','4864 → 896')}${arrow}${action('Y','＋ R','送入下一层')}</div></div><div class="ffn-feature"><label>检查特征 r <input type="number" data-feature-dimension min="0" max="4863" value="${feature}"></label><span>SiLU(${n(g)}) × ${n(u)} = <strong>${n(a?.activated[feature])}</strong></span></div>${vector('D','Down 输出 D',a?.compressed,{...o,tensorComponent:o.explorer?.outputDimension??0})}`;
}
function candidates(o,sampling){
  const ranked=rankedFor(o.trace.logits,o.round.config),top=ranked.slice(0,10),max=Math.max(1e-12,...top.map(r=>Math.abs(r.logit)));
  const rows=top.map((r,i)=>{
    const width=sampling?r.prob*100:Math.abs(r.logit)/max*50;
    const left=sampling?0:r.logit<0?50-width:50;
    return `<button type="button" class="candidate-line ${sampling&&!r.keep?'filtered':''}" data-candidate="${r.id}" aria-pressed="${o.selection?.kind==='candidate'&&o.selection.id===r.id}"><span class="candidate-rank">${i+1}</span><strong>${o.tokenById(r.id)}</strong><div class="candidate-track ${sampling?'':'signed'}"><i style="width:${width}%;left:${left}%"></i>${sampling?`<b style="width:${r.filtered*100}%"></b>`:''}</div><span>${sampling?pct(r.prob):n(r.logit)}</span>${sampling?`<small>${r.keep?'保留':'过滤'}</small>`:''}</button>`;
  }).join('');
  const legend=sampling?'<span>紫：温度后概率</span><span>绿：筛选后概率</span><small>满宽 = 100%；完整有效词表参与归一化</small>':'中线为 0，左负右正；半宽对应当前最大绝对值。点击候选核对点积。';
  return `<div class="candidate-heading"><span>${sampling?'Token 概率分布':'末尾表示 → 全词表打分'}</span><button type="button" class="text-button" data-inspector-tab="sampling">T=${o.round.config.temperature} · ${esc(o.round.config.method)} ↗</button></div><div class="candidate-chart">${rows}</div><div class="chart-legend">${legend}</div>${sampling?`<div class="sampling-summary">${action('sample','一个 Token',o.round.chosen===undefined?'待真实生成':o.tokenById(o.round.chosen))}<span>温度改变分布 · Top-k / Top-p 筛选候选</span></div>`:`<div class="logit-source">${action('norm','最终 RMSNorm','最后位置 '+(o.trace.ids.length-1))}${arrow}${action('E','共享词嵌入 E','[151936, 896]')}${arrow}<strong>151665 个有效候选</strong></div>`}`;
}
function generation(o,T){
  const report=o.round.cache??o.cacheReport,history=o.history??[],chosen=o.round.chosen;
  return `<div class="autoregressive-loop"><div><small>本轮完整输入</small><b>${T} tokens</b><span>提示词 + 已有回答</span></div>${arrow}<div class="model-loop-node"><small>同一模型</small><b>Transformer × 24</b><span>各层参数固定 · 读取历史 K/V</span></div>${arrow}<button type="button" data-inspect-node="chosen" class="new-token"><small>下一个 Token</small><b>${chosen===undefined?'待生成':o.tokenById(chosen)}</b><span>${chosen===undefined?'点击下方「生成 1 Token」':`ID ${chosen}`}</span></button><div class="loop-back">↶ 追加到上下文，再预测下一个</div></div><div class="generation-timeline">${caption('生成时间线',`${history.length} 轮 · 点击 Token 回看输入与概率`)}<div>${history.map((r,i)=>`<button type="button" data-round="${i}" aria-pressed="${i===o.roundIndex}"><small>${i+1} · 输入 ${r.length}</small><strong>${o.tokenById(r.chosen)}</strong></button>`).join('')||'<p class="empty-hint">还没有生成 Token。点击下方「生成 1 Token」开始。</p>'}</div></div><button type="button" class="cache-summary-node" data-inspect-node="cache"><span class="cache-icon" aria-hidden="true">▤</span><div><strong>${report?.phase??'KV Cache'}</strong><small>${report?`新计算 ${report.processed} 个位置 · 复用 ${report.previousLength} 个位置`:'加载模型后读取真实缓存信息'}</small></div><b>${T} × 2 × 64</b><span>查看缓存 ↗</span></button>`;
}

export function renderWorkbenchVisual(o){
  if(o.teaching)return renderTeachingFrame(teachingFrame(o),o.stage<2?'':renderWorkbenchVisual({...o,teaching:false}));
  const T=o.trace?.ids.length??0,position=o.stage>=9?T-1:o.row,row=o.rows?.[position],a=row?.layers[o.layerIndex];
  let scene='';
  if([2,7].includes(o.stage))scene=norm(o,a,row);
  if(o.stage===3)scene=qkv(o,a);
  if([4,5].includes(o.stage)&&a)scene=attention(o,a,T);
  if(o.stage===6)scene=residual(o,a);
  if(o.stage===8)scene=ffn(o,a);
  if([9,10].includes(o.stage)&&o.trace?.logits)scene=candidates(o,o.stage===10);
  if(o.stage===11)scene=generation(o,T);
  if(!scene)scene=`<div class="structural-preview"><span class="preview-label">结构预览 · 数值尚未就绪</span><div class="diagram-row">${(o.route??['输入','当前运算','输出']).map((x,i)=>(i?arrow:'')+action('stage',x,'等待真实模型记录')).join('')}</div></div>`;
  const phases={2:['x','norm','norm','norm','norm','norm','y'],3:['x','x',['Wq','Wk','Wv'],['Wq','Wk','Wv'],['Wq','Wk','Wv'],'rope',['Wq','Wk','Wv']],4:['q','q','k','s','s','s','mask'],5:['s','s','s','A','V','H','H','H'],6:['H','H','O','x','R'],7:['R','norm','norm','norm','norm','norm','y'],8:['y',['g','u'],'silu','product','D','Y','Y'],9:['norm','norm','norm','E','E'],10:['p','p','p','p','p','sample','sample'],11:['stage','stage','cache','chosen','chosen','chosen','cache','cache']};
  const active=phases[o.stage]?.[o.step??0];
  for(const key of Array.isArray(active)?active:[active])if(key)scene=scene.replaceAll(`data-inspect-node="${key}"`,`data-inspect-node="${key}" data-active-phase="true"`).replaceAll(`data-select-tensor="${key}"`,`data-select-tensor="${key}" data-active-phase="true"`);
  return `<div class="workbench-visual" data-visual-stage="${o.stage}" data-depth="${o.depth}">${scene}</div>`;
}

export function renderSelectionDetail(o){
  const T=o.trace?.ids.length??0,pos=o.stage>=9?T-1:o.row,row=o.rows?.[pos],a=row?.layers[o.layerIndex],s=o.selection;
  if(s?.kind==='head')return {title:`查询头 Q${o.head+1}`,body:`<dl class="detail-pairs"><dt>Layer</dt><dd>${o.layerIndex+1} / 24</dd><dt>查询头</dt><dd>Q${o.head+1} / 14</dd><dt>共享键 / 值头</dt><dd>K${Math.floor(o.head/7)+1} / V${Math.floor(o.head/7)+1}</dd><dt>每头宽度</dt><dd>64</dd><dt>位置</dt><dd>${pos}</dd></dl><p class="learning-note">Q1–7 共享 KV1，Q8–14 共享 KV2。切换查询头会同步中央视图与数值检查。</p>`};
  if(s?.kind==='node'&&['product','silu'].includes(s.id)&&a){
    const d=clamp(o.explorer?.featureDimension??0,4863),g=a.gate[d],u=a.up[d],silu=g/(1+Math.exp(-g));
    return {title:s.id==='product'?'SwiGLU 逐元素门控':'SiLU 激活',body:`<dl class="detail-pairs"><dt>特征维度</dt><dd>${d} / 4864</dd><dt>Gate</dt><dd>${n(g)}</dd><dt>sigmoid(g)</dt><dd>${n(1/(1+Math.exp(-g)))}</dd><dt>SiLU(g)</dt><dd>${n(silu)}</dd><dt>Up</dt><dd>${n(u)}</dd><dt>实际 SiLU(g) × Up</dt><dd>${n(a.activated[d])}</dd></dl><button type="button" class="text-button" data-inspector-tab="advanced">读取真实分支权重 →</button>`};
  }
  if(s?.kind==='token'&&pos>=0&&o.trace?.ids[pos]!==undefined)return {title:`Token · 位置 ${pos}`,body:`<div class="selected-token-name">${o.tokenById(o.trace.ids[pos])}</div><dl class="detail-pairs"><dt>Token ID</dt><dd>${o.trace.ids[pos]}</dd><dt>序列位置</dt><dd>${pos}</dd><dt>Embedding</dt><dd>[896] · FP32 激活</dd></dl>${row?`<details class="token-embedding-details"><summary>展开词嵌入切片</summary>${vector('x','嵌入切片',row.token,{...o,depth:'calculation'},{width:16})}</details>`:'<p>模型准备后可检查真实 Embedding。</p>'}`};
  if(s?.kind==='attention'&&a){
    const j=clamp(o.explorer?.keyPosition??o.row,T-1),r=attentionRow(o.rows,o.layerIndex,o.row,o.head,T),d=clamp(o.explorer?.outputDimension??0,63),c=attentionContribution(o.rows,o.layerIndex,o.row,o.head,d,T).terms[j];
    return {title:`Attention · Q${o.row} → K${j}`,body:`<div class="object-relation"><b>${o.tokenById(o.trace.ids[o.row])}</b><span>→</span><b>${o.tokenById(o.trace.ids[j])}</b></div><div class="component-value"><small>实际 Softmax 权重</small><b>${pct(r.actual[j])}</b></div><dl class="detail-pairs"><dt>点积 Q·K（64 项）</dt><dd>${n(r.raw[j])}</dd><dt>Causal Mask 后</dt><dd>${n(r.masked[j])}</dd></dl><p class="learning-note">${j>o.row?'未来位置的实际权重与贡献均为 0。':'以上概率使用全部可访问位置计算。'}</p><details class="attention-calculation-details"><summary>展开归一化与 Value 贡献</summary><dl class="detail-pairs"><dt>缩放 ÷8</dt><dd>${n(r.scaled[j])}</dd><dt>exp(s − max)</dt><dd>${n(r.exp[j])}</dd><dt>全行指数分母</dt><dd>${n(r.denominator)}</dd><dt>行权重和</dt><dd>${n(r.actual.reduce((s,x)=>s+x,0))}</dd><dt>对 H[${d}] 的贡献</dt><dd>${n(c.weight)} × ${n(c.value)} = ${n(c.contribution)}</dd></dl><button type="button" class="text-button" data-inspector-tab="advanced">检查点积各分量与全部 V 贡献 →</button></details>`};
  }
  if(s?.kind==='candidate'&&o.trace?.logits){
    const rows=rankedFor(o.trace.logits,o.round.config),rank=rows.findIndex(r=>r.id===s.id),r=rows[rank];
    return {title:'输出候选 Token',body:`<div class="selected-token-name">${o.tokenById(s.id)}</div><dl class="detail-pairs"><dt>ID / 排名</dt><dd>${s.id} / ${rank+1}</dd><dt>真实 logit</dt><dd>${n(r.logit)}</dd><dt>温度缩放后</dt><dd>${n(r.scaled)}</dd><dt>Softmax</dt><dd>${pct(r.prob)}</dd><dt>筛选后概率</dt><dd>${pct(r.filtered)}</dd></dl><p class="selection-reason">${samplingReason(r,rank,rows,o.round.config)}</p><button type="button" class="text-button" data-inspector-tab="sampling">正式生成参数 →</button>${o.stage===9?'<button type="button" class="text-button" data-read-embedding>读取候选词向量 →</button>':''}`};
  }
  return {title:s?.title??'当前计算',body:`<p class="inspector-intuition">${o.intuition??''}</p><p class="learning-note">点击图中的 Token、向量分量、矩阵或运算节点，在这里查看对应数据。</p>`};
}
