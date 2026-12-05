import { LEARNING_CONTENT } from './learning-content.js';
import { renderInferenceExplorer, renderTensorStats, tensorDifference, attentionRow, attentionContribution } from './inference-explorer.js';
import { softmax, TOKEN_VOCAB } from './engine.js';
import { renderSelectionDetail } from './workbench-view.js';
import { stableSoftmax, dot, entropy, shiftExperiment, attentionExperiment, scalingExperiment, ropeExperiment, rmsExperiment, silu, siluDerivative, residualExperiment, temperatureExperiment } from './learning-math.js';

const esc = value => String(value).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const num = value => Number.isFinite(value) ? Number(value.toPrecision(5)).toString() : value === -Infinity ? '−∞' : '未读取';
const pct = value => `${(value * 100).toFixed(2)}%`;
const vector = values => values ? Array.from(values) : [];
const metric = (name, value) => `<div class="learning-metric"><small>${name}</small><b>${value}</b></div>`;
const info = text => `<p class="learning-note">${text}</p>`;
const headSlice = (v, head) => v?.slice(head * 64, (head + 1) * 64);
function context(o) {
  const position = o.stage >= 9 ? (o.trace?.ids.length ?? 1) - 1 : o.row;
  return { row: o.rows?.[position], a: o.rows?.[position]?.layers[o.layerIndex], position, head: o.head ?? 0, kv: Math.floor((o.head ?? 0) / 7), T: o.trace?.ids.length ?? o.lesson?.promptIds.length ?? 0 };
}
export function tensorDefinitions(o) {
  const { row, a, position, head, kv, T } = context(o), norms = o.norms?.blocks[o.layerIndex];
  const entry = (key, label, shape, values, note, getRows) => ({ key, label, shape, values: vector(values), note, getRows });
  const seq = (selector, limit = T) => () => o.rows?.slice(0, limit).map((row, i) => ({ label: `${i}`, values: vector(selector(row)) })) ?? [];
  const input = o.stage === 7 ? a?.residual : a?.input;
  const weightInfo = o.projectionInspection;
  const outputComponent = o.projectionComponent ?? 0;
  const inspected = weightInfo?.layer === o.layerIndex && weightInfo?.head === head && weightInfo?.component === outputComponent;
  const weightRow = inspected ? weightInfo.projections.Q.weights : outputComponent === 0 ? norms?.projections?.Q[head]?.weights : null;
  const candidateId=o.embeddingId??row?.logitExamples?.[0]?.id;
  const embedding=o.embeddingInspection&&o.embeddingInspection.id===candidateId?o.embeddingInspection.values:row?.logitExamples?.find(e=>e.id===candidateId)?.embedding;
  const all = {
    ids: entry('ids', 'Token ID 序列', `[${T}]`, o.trace?.ids ?? o.lesson?.promptIds, '完整模型输入包含系统提示和对话模板；编号是词表索引。'),
    E: o.stage===9?entry('E','词表打分使用的候选行 E[t,:]','[151936, 896]',embedding,`候选 ID ${candidateId??'—'}。${embedding?.length===896?'已读取整行，可核对完整点积。':'当前最多读取前四个分量，完整 logit 使用 896 项。'}`,()=>row?.logitExamples?.map(e=>({label:`ID ${e.id}`,values:vector(e.embedding)}))??[]):entry('E', '词嵌入表 E', '[151936, 896]', row?.token, `当前显示 ID ${o.trace?.ids[position] ?? '—'} 查到的完整一行；未传输完整词表矩阵。`, seq(row => row.token)),
    x: entry('x', '当前输入 x / X 的选中行', '[896]；序列 [T, 896]', o.stage === 1 ? row?.token : o.stage === 3 ? a?.rms1.out : input, '列向量约定：W 的形状为 [输出维, 输入维]，每个输出分量使用 W 的一行。', seq(r => o.stage === 1 ? r.token : o.stage === 3 ? r.layers[o.layerIndex].rms1.out : o.stage === 7 ? r.layers[o.layerIndex].residual : r.layers[o.layerIndex].input)),
    gamma: entry('gamma', o.stage === 7 ? '第二套学习参数 γ₂' : '第一套学习参数 γ₁', '[896]', o.stage === 7 ? norms?.rms2 : norms?.rms1, '同一层各位置共用参数；两次归一化参数各自独立。'),
    y: entry('y', '归一化输出 y', '[896]；序列 [T, 896]', [7,8].includes(o.stage) ? a?.rms2.out : a?.rms1.out, '不同位置分别计算均方根；不减均值。', seq(r => r.layers[o.layerIndex][[7,8].includes(o.stage) ? 'rms2' : 'rms1'].out)),
    Wq: entry('Wq', 'Q 投影矩阵的选中权重行', '[896, 896]；当前行 [896]', weightRow, `投影输出行 r=${head * 64 + outputComponent}。${inspected ? '已读取全部 896 个反量化权重。' : '当前仅有分量 0 的前四项示例；可读取完整权重行。'}`),
    Wk: entry('Wk', 'K 投影矩阵的选中权重行', '[128, 896]；当前行 [896]', inspected?weightInfo.projections.K.weights:outputComponent===0?norms?.projections?.K[kv]?.weights:null, `KV 头 ${kv+1}，输出行 r=${kv*64+outputComponent}。未旋转之前的投影权重。`),
    Wv: entry('Wv', 'V 投影矩阵的选中权重行', '[128, 896]；当前行 [896]', inspected?weightInfo.projections.V.weights:outputComponent===0?norms?.projections?.V[kv]?.weights:null, `KV 头 ${kv+1}，输出行 r=${kv*64+outputComponent}。V 不进行 RoPE。`),
    qRaw: entry('qRaw', 'Q 投影结果，未旋转', '[64]；整体 [T, 14, 64]', headSlice(a?.qRaw, head), '当前查询头的局部向量；RoPE 在投影之后执行。', seq(r => headSlice(r.layers[o.layerIndex].qRaw, head))),
    kRaw: entry('kRaw','K 投影结果，未旋转','[64]；整体 [T, 2, 64]',headSlice(a?.kRaw,kv),'当前共享 KV 头的原始 K。',seq(r=>headSlice(r.layers[o.layerIndex].kRaw,kv))),
    q: entry('q', '旋转后的查询向量 q', '[64]；整体 [T, 14, 64]', headSlice(a?.q, head), '固定当前查询位置，与不同键位置比较。', seq(r => headSlice(r.layers[o.layerIndex].q, head))),
    k: entry('k', '旋转后的键向量 k', '[64]；整体 [T, 2, 64]', headSlice(a?.k, kv), `查询头 ${head + 1} 使用 KV 头 ${kv + 1}。`, seq(r => headSlice(r.layers[o.layerIndex].k, kv))),
    K: entry('K', '当前 KV 头的键矩阵 K', `[${T}, 64]`, headSlice(a?.k, kv), '当前行取查询位置对应的 K；切到序列视图查看不同位置。', seq(r => headSlice(r.layers[o.layerIndex].k, kv))),
    v: entry('v', '当前 KV 头的 V', '[64]；整体 [T, 2, 64]', headSlice(a?.v, kv), 'V 不施加 RoPE；权重确定后再参与汇总。', seq(r => headSlice(r.layers[o.layerIndex].v, kv))),
    V: entry('V', '各位置提供的 V', `[${T}, 64]`, headSlice(a?.v, kv), '每个位置提供 64 维内容，按注意力权重逐项汇总。', seq(r => headSlice(r.layers[o.layerIndex].v, kv))),
    s: entry('s', '缩放并遮罩后的一行分数', `[${T}]；整体 [T, T]`, a ? attentionRow(o.rows,o.layerIndex,position,head,T).masked : [], '按运行时 FP32 分数存储重算；分数可以为负，尚未变成概率。'),
    mask: entry('mask', '因果遮罩 M 的当前行', `[${T}]；整体 [T, T]`, Array.from({ length: T }, (_, j) => j > position ? -Infinity : 0), '列位置 j≤行位置 i 时为 0，否则为 −∞。', () => Array.from({length:T}, (_, i) => ({label:`${i}`, values:Array.from({length:T}, (_, j) => j > i ? -Infinity : 0)}))),
    A: entry('A', '当前头的一行注意力权重', `[${position + 1}]；完整遮罩行 [${T}]`, a?.weights[head], '未来位置隐含为 0；完整一行总和约为 1。', seq((r) => r.layers[o.layerIndex].weights[head])),
    H: entry('H', '当前查询头的聚合输出', '[64]；所有头 [14, 64]', headSlice(a?.mixed, head), '逐项加权 V 后得到当前头的 64 维输出。', seq(r => headSlice(r.layers[o.layerIndex].mixed, head))),
    O: entry('O', '注意力输出投影 O', '[896]', a?.projected, '14 个头先拼接，再由 Wo 混合；输出与残差流同维。'),
    R: entry('R', '注意力残差结果 R', '[896]', a?.residual, '这是前馈网络前的旁路来源，R=X+O。'),
    g: entry('g', 'gate 投影 g', '[4864]', a?.gate, '这里查看激活前的 gate；SiLU 后再与 up 对应相乘。'),
    u: entry('u', 'up 投影 u', '[4864]', a?.up, '同一位置的另一条线性投影。'),
    D: entry('D', '前馈降维结果 D', '[896]', a?.compressed, 'down 将 4864 维门控表示投影回 896 维。'),
    Y: entry('Y', '本层输出 Y', '[896]', a?.output, 'Y=R+D，送入下一层；下一层的参数不同。'),
    h: entry('h', '序列末尾最终归一化表示', '[896]', row?.final.out, '用完整上下文末尾位置预测后一个 token。'),
    z: entry('z', '全词表 logits', '[151936]；有效 [151665]', o.stage>=9?o.trace?.logits:null, '当前只检视一个分量；采样排除词表的填充输出行。'),
    p: entry('p', '完整有效词表概率 p', '[151665]', o.stage===10&&(!o.symbol||o.symbol==='p')&&o.trace?.logits?softmax(Float32Array.from(o.trace.logits.subarray(0,TOKEN_VOCAB),x=>x/o.round.config.temperature)):null, '使用本轮温度和运行时相同的 FP32 温度缩放，对完整有效词表计算；尚未进行候选筛选。'),
    temperature: entry('temperature', '本轮保存的温度 τ', '标量', [o.round?.config?.temperature ?? .7], '此处显示真实采样设置。教学实验调温度不会修改该设置。'),
    chosen: entry('chosen', '本轮已选／候选 token', '标量', o.round?.chosen === undefined ? [] : [o.round.chosen], '预览选择在第 12 页才正式追加；回看不重复追加。'),
  };
  const keys = LEARNING_CONTENT[o.stage].formula.filter(Array.isArray).map(([key]) => key);
  if(o.workbench)keys.push(...({6:['H'],8:['y']}[o.stage]??[]));
  return [...new Set(keys)].map(key => all[key]);
}
function dataCells(values, start, width = 8) {
  return values.slice(start, start + width).map((v, i) => `<button type="button" data-tensor-component="${start + i}"><small>[${start + i}]</small><b>${num(v)}</b></button>`).join('');
}
export function renderTensorInspector(o, requested) {
  const entries = tensorDefinitions({...o,symbol:requested??o.symbol}), t = entries.find(t => t.key === requested) ?? entries[0];
  const index = Math.max(0, Math.min(o.tensorComponent ?? 0, Math.max(0, t.values.length - 1)));
  const windowStart = Math.floor(index / 8) * 8;
  let body;
  if (!t.values.length) body = info('此处尚无可检视的真实数值。准备模型后查看；权重行可通过下方按钮按需读取。');
  else if (['sequence','column'].includes(o.tensorScope) && t.getRows) {
    const rows = t.getRows(), selected = context(o).position, start = Math.max(0, Math.min(o.tensorRowStart ?? Math.floor(selected/12)*12, Math.max(0,rows.length-1)));
    const positions=Array.from({length:Math.min(12,rows.length-start)},(_,j)=>start+j), columns=o.tensorScope==='column'?[index]:Array.from({length:Math.min(8,t.values.length-windowStart)},(_,d)=>windowStart+d);
    let extent=0;for(const j of positions)for(const d of columns)if(Number.isFinite(rows[j].values[d]))extent=Math.max(extent,Math.abs(rows[j].values[d]));
    body = `<label class="tensor-row-start">行窗口起点 <input type="number" min="0" max="${Math.max(0,rows.length-1)}" value="${start}" data-tensor-row-start></label><div class="tensor-table-scroll"><table class="tensor-table"><thead><tr><th>位置／序列索引</th>${columns.map(d=>`<th>分量 ${d}</th>`).join('')}</tr></thead><tbody>${positions.map(j => `<tr class="${j===selected?'selected':''}"><th>${rows[j].label}</th>${columns.map(d=>{const v=rows[j].values[d]??(t.key==='A'?0:undefined);return `<td style="background:rgba(${v>=0?'106,77,197':'37,122,166'},${.05+.35*Math.abs(Number.isFinite(v)?v:0)/(extent||1)})"><button type="button" data-tensor-pick="${j}:${d}">${num(v)}</button></td>`;}).join('')}</tr>`).join('')}</tbody></table></div>${info('按实际序列索引显示最多 12 行；行窗口和维度均可指定。紫为正、蓝为负，范围按当前窗口缩放；未读取值显示为“未读取”。')}`;
  } else if (o.tensorScope === 'vector') body = `<div class="tensor-cells">${dataCells(t.values, windowStart)}</div>${info(`当前放大 [${windowStart}:${Math.min(t.values.length,windowStart+8)}]，共 ${t.values.length} 个已读取分量。点击数值可以定位到该分量。`)}`;
  else body = `<div class="component-value"><small>${t.key}[${index}]</small><b>${num(t.values[index])}</b></div>${info('这是当前符号在真实张量中的一个分量，符号与数据使用同一个位置、层和头。')}`;
  const baseline=o.tensorBaseline, difference=baseline?tensorDifference(t.values,baseline.values):null;
  const provenance=t.key==='H'&&context(o).a?attentionContribution(o.rows,o.layerIndex,context(o).position,o.head??0,index,o.trace.ids.length):null;
  const dtype=['ids','chosen'].includes(t.key)?'Number（整数 ID）':['s','mask','p','temperature'].includes(t.key)?'Number / FP64（只读派生）':'Float32（权重反量化 / 运行时激活；局部示例为 Number）';
  return `<header><div><strong>${t.label}</strong><p>${t.shape}</p><small>${['ids','chosen'].includes(t.key)?'整数 ID':dtype.startsWith('Float32')?'Float32 激活 / 反量化数值':'只读派生数值'}</small></div><label>分量 d <input type="number" min="0" max="${Math.max(0,t.values.length-1)}" value="${index}" data-tensor-index ${t.values.length?'':'disabled'}></label></header>${body}<details class="tensor-provenance"><summary>数据类型、来源与计算关系</summary>${info(dtype)}${info(t.note)}${provenance?info(`来源：H[${index}]=Σⱼ A[i,j]×V[j,${index}]；完整求和 ${num(provenance.sum)}，运行时 ${num(provenance.actual)}。在高级查看中选择键位置查看贡献。`):''}</details><details class="tensor-distribution"><summary>数值范围与分布 · 已读取切片</summary>${renderTensorStats(t.values)}</details><details class="tensor-comparison"><summary>切片比较</summary><div class="tensor-compare"><button type="button" class="tiny-button" data-capture-tensor ${t.values.length?'':'disabled'}>将当前切片设为对比基准</button>${baseline?`<button type="button" class="tiny-button" data-clear-tensor>清除基准</button>${info(`基准：${esc(baseline.label)}；第 ${baseline.round+1} 轮 / 层 ${baseline.layer+1} / 位置 ${baseline.row} / 头 ${baseline.head+1}。${difference?`最大绝对差 ${num(difference.max)}，差值 RMS ${num(difference.rms)}，遮罩变化 ${difference.changedMask} 处。当前分量差 ${num(difference.differences[index])}。`:'切片长度不同，不能逐元素比较。'}`)}`:''}</div></details>${o.stage===3?`<details class="tensor-weight-details"><summary>权重与乘加核对</summary>${projectionInspector(o,t.key)}</details>`:''}${o.stage===9&&t.key==='E'?embeddingReader(o):''}`;
}
function embeddingReader(o) {
  const {row}=context(o),id=o.embeddingId??row?.logitExamples?.[0]?.id,data=o.embeddingInspection;
  const complete=data&&data.id===id?data.values:null;
  const error=complete?Math.abs(dot(vector(complete),vector(row.final.out))-o.trace.logits[id]):null;
  return `<div class="projection-read"><label>词表候选 Token ID <input type="number" min="0" max="151664" value="${id??0}" data-embedding-id></label><button type="button" class="tiny-button" data-read-embedding ${row?'':'disabled'}>读取完整候选词向量</button>${complete?`<div class="projection-proof">${metric('完整 E[t,:]·h',num(dot(vector(complete),vector(row.final.out))))}${metric('实际 logit',num(o.trace.logits[id]))}${metric('浮点差异',num(error))}</div>`:info('选择一个有效候选 ID，读取共享词嵌入矩阵的整行。该读取不改变模型。')}</div>`;
}
function projectionInspector(o, symbol) {
  const { a, head } = context(o), c = o.projectionComponent ?? 0, data = o.projectionInspection;
  const current = data?.layer===o.layerIndex && data?.head===head && data?.component===c;
  const name=symbol==='Wk'||symbol==='kRaw'?'K':symbol==='Wv'||symbol==='v'?'V':'Q';
  const example = current ? data.projections[name] : c===0 ? o.norms?.blocks[o.layerIndex]?.projections?.[name][name==='Q'?head:Math.floor(head/7)] : null;
  let proof = '';
  if (a && example) {
    const output=name==='Q'?a.qRaw:name==='K'?a.kRaw:a.v,offset=(name==='Q'?head:Math.floor(head/7))*64;
    const products = Array.from(example.weights,(w,d)=>w*a.rms1.out[d]), sum=products.reduce((s,v)=>s+v,0), actual=output[offset+c];
    proof = `<div class="projection-proof">${metric(current?'896 项乘积之和':'前 4 项乘积之和',num(sum))}${metric('偏置',num(example.bias))}${metric('模型实际输出',num(actual))}${current?metric('数值误差 |Σ+b−q⁰|',num(Math.abs(sum+example.bias-actual))):metric('剩余 892 项与舍入差额',num(actual-sum-example.bias))}</div>`;
  }
  return `<div class="projection-read"><label>当前 ${name} 头的输出分量 r <input type="number" min="0" max="63" value="${c}" data-projection-component></label><button type="button" class="tiny-button" data-read-projection ${a?'':'disabled'}>读取这一分量的完整权重行</button>${info('只读取训练好的权重，不更新参数。点击 Wq/Wk/Wv 切换核对三条投影；计算动画放大 Q 路径。反量化权重与完整 896 项求和可能存在微小浮点次序差。')}${proof}</div>`;
}

function range(name, label, min, max, step, value) {
  return `<label class="lab-range">${label} <output data-lab-value="${name}">${value}</output><input type="range" data-lab-param="${name}" min="${min}" max="${max}" step="${step}" value="${value}"></label>`;
}
function experimentSettings(o) {
  const p=o.lab??{}, {position,T}=context(o);
  if ([2,7].includes(o.stage)) return range('scale','把输入整体乘 a',.2,3,.1,p.scale??1);
  if (o.stage===3 || o.stage===1) return range('pair','分量对 r（r 与 r+32）',0,31,1,p.pair??0)+range('queryPosition','查询旋转位置 m（固定原始 Q）',0,Math.max(0,T-1),1,p.queryPosition??position)+range('keyPosition','键的位置 n',0,Math.max(0,T-1),1,p.keyPosition??Math.max(0,position-1))+range('translation','同时平移 m、n',0,20,1,p.translation??0);
  if (o.stage===4) return range('dimension','独立统计实验的维度 dₖ',4,256,4,p.dimension??64)+range('delta','真实 q[0] 的单层改变量',-3,3,.1,p.delta??0)+range('limit','对照遮罩允许到位置 j',0,Math.max(0,T-1),1,p.limit??position)+`<label class="lab-check"><input type="checkbox" data-lab-param="unscaled" ${p.unscaled?'checked':''}>单层对照：取消 √64 缩放</label>`;
  if (o.stage===5) return range('shift','所有有效分数同时加 c',-100,100,1,p.shift??0)+range('scoreDelta','仅当前位置的分数加 Δ',-5,5,.1,p.scoreDelta??0);
  if (o.stage===6) return range('alpha','残差分支系数 α',0,2,.05,p.alpha??1);
  if (o.stage===8) return range('gateDelta','仅 gate[0] 加 Δ',-6,6,.1,p.gateDelta??0);
  if ([9,10].includes(o.stage)) return range('temperature','教学实验温度 τ',.2,2,.1,p.temperature??o.round?.config?.temperature??.7);
  return '';
}
function bars(title, a, b, names, max = 1, signed = false) {
  const count=Math.min(a.length,24), extent=Math.max(max,...a.map(Math.abs),...b.map(Math.abs),1e-12);
  return `<div class="lab-bars"><h5>${title}</h5><div class="lab-legend"><span>紫：原始／未缩放</span><span>绿：实验／已缩放</span></div>${Array.from({length:count},(_,i)=>`<div><small>${names?.[i]??i}</small><section><div class="lab-bar-track ${signed?'signed':''}"><i style="left:${signed?50-Math.max(0,-a[i])/extent*50:0}%;width:${Math.abs(a[i])/extent*(signed?50:100)}%"></i></div><div class="lab-bar-track changed ${signed?'signed':''}"><i style="left:${signed?50-Math.max(0,-b[i])/extent*50:0}%;width:${Math.abs(b[i])/extent*(signed?50:100)}%"></i></div></section><b>${num(a[i])}<br>${num(b[i])}</b></div>`).join('')}</div>`;
}
function plane(vectors, labels) {
  const extent=Math.max(1e-6,...vectors.map(v=>Math.hypot(...v)))*1.2, p=v=>[110+v[0]/extent*85,100-v[1]/extent*75], colors=['#8059bb','#3d9a7e','#c27b36'];
  return `<svg class="math-plane" viewBox="0 0 220 210" role="img" aria-label="两个真实分量组成的二维局部投影"><path d="M15 100H205M110 15V185" stroke="#d5cfe1"/><text x="199" y="115">x</text><text x="116" y="18">y</text>${vectors.map((v,i)=>{const [x,y]=p(v);return `<line x1="110" y1="100" x2="${x}" y2="${y}" stroke="${colors[i]}" stroke-width="3"/><circle cx="${x}" cy="${y}" r="3" fill="${colors[i]}"/><text x="${x+4}" y="${y-4}" fill="${colors[i]}">${labels[i]}</text>`;}).join('')}<text x="10" y="204">局部等比例坐标 · 范围 ±${num(extent)}</text></svg>`;
}
function siluPlot(g, u) {
  const lo=Math.min(-6,g-1),hi=Math.max(6,g+1),X=x=>25+(x-lo)/(hi-lo)*270;
  const values=Array.from({length:100},(_,i)=>{const x=lo+(hi-lo)*i/99;return[x,silu(x)*u];});
  const magnitude=Math.max(1,...values.map(v=>Math.abs(v[1]))),Y=y=>95-y/magnitude*70;
  const path=values.map(([x,y],i)=>`${i?'L':'M'}${X(x)},${Y(y)}`).join(' ');
  return `<svg class="gate-plot" viewBox="0 0 320 200" role="img" aria-label="固定 up，gate 变化对应的门控输出曲线"><path d="M25 95H300M${X(0)} 15V175" stroke="#d5cfe1"/><path d="${path}" fill="none" stroke="#8059bb" stroke-width="2"/><circle cx="${X(g)}" cy="${Y(silu(g)*u)}" r="5" fill="#3d9a7e"/><text x="25" y="194">横轴 gate [${num(lo)}, ${num(hi)}]；纵轴 SiLU(gate) × 固定 up</text></svg>`;
}
const scaleCache=new Map();
export function renderLabOutput(o) {
  const {a,row,position,head,kv,T}=context(o),p=o.lab??{};
  if (!a) return info('加载真实模型后即可使用此实验。推导与学习目标可先阅读。');
  if ([2,7].includes(o.stage)) {
    const input=vector(o.stage===7?a.residual:a.input),gamma=vector(o.norms.blocks[o.layerIndex][o.stage===7?'rms2':'rms1']);
    const r=rmsExperiment(input,gamma,p.scale??1);
    return `<div class="learning-metrics">${metric('真实 ε','10⁻⁶')}${metric('输出最大差异',num(r.error))}</div>${bars('前四项归一化输出对照',r.original.slice(0,4),r.changed.slice(0,4),null,0,true)}${info('正尺度在 ε=0 时严格抵消；真实 ε 非零，因此这里只展示近似不变性。')}`;
  }
  if (o.stage===3 || o.stage===1) {
    const pair=p.pair??0,key=Math.min(T-1,p.keyPosition??Math.max(0,position-1)),translate=p.translation??0,m=p.queryPosition??position;
    const q=[a.qRaw[head*64+pair],a.qRaw[head*64+pair+32]],krow=o.rows[key].layers[o.layerIndex],k=[krow.kRaw[kv*64+pair],krow.kRaw[kv*64+pair+32]];
    const base=ropeExperiment(q,k,m,key,pair),changed=ropeExperiment(q,k,m+translate,key+translate,pair);
    return `<div class="plane-pair">${plane([q,k],['Q⁰','K⁰'])}${plane([changed.q,changed.k],['Q′','K′'])}</div><div class="learning-metrics">${metric('旋转前点积',num(dot(q,k)))}${metric('按 m、n 旋转后点积',num(base.dot))}${metric('同时平移后',num(changed.dot))}${metric('相对位置公式结果',num(changed.relativeDot))}${metric('查询 / 键角度（rad）',`${num((m+translate)*base.frequency)} / ${num((key+translate)*base.frequency)}`)}${metric('共同平移点积差异',num(Math.abs(base.dot-changed.dot)))}</div>${info(`只固定并旋转这一对真实原始 Q/K，不重算内容。原始 Q 取位置 ${position}，原始 K 取位置 ${key}；实验旋转位置 m=${m+translate}，n=${key+translate}，n−m=${key-m}，角频率=${num(base.frequency)}。左图为旋转前，右图为实验旋转后。改变旋转位置属于局部数学对照，不改变真实推理。这是局部两分量贡献，不是完整 64 维分数。`)}`;
  }
  if (o.stage===4) {
    const dimension=p.dimension??64;if(!scaleCache.has(dimension))scaleCache.set(dimension,scalingExperiment(dimension));
    const sample=scaleCache.get(dimension),baseline=attentionExperiment(o.rows.slice(0,T),o.layerIndex,position,head),changed=attentionExperiment(o.rows.slice(0,T),o.layerIndex,position,head,{delta:p.delta??0,limit:p.limit??position,scaled:!p.unscaled});
    const visible=[...new Set([0,Math.max(0,position-1),position,Math.min(T-1,position+1)])];
    const bins=Array.from({length:13},(_,i)=>i-6),hist=xs=>bins.map(bin=>xs.filter(x=>x>=bin-.5&&x<bin+.5).length/xs.length);
    return `<h5>独立统计实验 · 固定种子，384 对标准正态向量</h5><div class="learning-metrics">${metric('理论未缩放方差',dimension)}${metric('样本未缩放方差',num(sample.rawVariance))}${metric('理论缩放后方差',1)}${metric('样本缩放后方差',num(sample.scaledVariance))}</div>${bars('同一坐标尺度的点积分布（区间 −6.5～6.5，尾部未画出）',hist(sample.raw),hist(sample.scaled),bins.map(String),1)}<h5>当前真实头 · 仅重算这一层的聚合</h5>${bars('选中位置的权重对照',visible.map(j=>baseline.weights[j]),visible.map(j=>changed.weights[j]),visible.map(j=>`位置 ${j}`),1)}<div class="learning-metrics">${metric('原始权重熵 / bit',num(baseline.entropy))}${metric('实验权重熵 / bit',num(changed.entropy))}${metric('原 H[0]',num(baseline.output[0]))}${metric('实验 H[0]',num(changed.output[0]))}</div>${info('统计维度滑块只改变独立模拟；真实模型始终使用 64 维与 √64。单层对照可读取预填充中已知的未来位置，仅用于观察信息泄漏，不会写入缓存或作为正常回答生成。')}`;
  }
  if (o.stage===5) {
    const scores=attentionExperiment(o.rows.slice(0,T),o.layerIndex,position,head).scores;
    const shift=shiftExperiment(scores,p.shift??0),modified=scores.map((s,j)=>s+(j===position?(p.scoreDelta??0):0));
    const after=stableSoftmax(modified),visible=[...new Set([0,Math.max(0,position-1),position,Math.min(T-1,position+1)])];
    const out=after.reduce((sum,w,j)=>sum+w*o.rows[j].layers[o.layerIndex].v[kv*64],0);
    return `<div class="learning-metrics">${metric('整体平移的最大概率误差',num(shift.error))}${metric('单项改变前 A[i]',pct(shift.original[position]))}${metric('单项改变后 A[i]',pct(after[position]))}${metric('改变后 H[0]',num(out))}</div>${bars('紫：原权重；绿：只改一个分数后的权重',visible.map(j=>shift.original[j]),visible.map(j=>after[j]),visible.map(j=>`位置 ${j}`),1)}${info('公共常数加到所有有效分数；未来位置保持 −∞。单项改动通过共同分母影响整行权重，聚合仍使用所有可访问位置。')}`;
  }
  if(o.stage===6){const input=vector(a.input),update=vector(a.projected),out=residualExperiment(input,update,p.alpha??1);return plane([input.slice(0,2),update.slice(0,2),out.slice(0,2)],['X','O','X+αO'])+bars('前四项残差输出：紫为真实 α=1，绿为实验',vector(a.residual.slice(0,4)),out.slice(0,4),null,0,true)+info('二维图只投影前两个分量；全部 896 项逐项相加。α=0 回到原始 X，α=1 与实际残差相加一致（允许浮点舍入差）。');}
  if(o.stage===8){const g=a.gate[0]+(p.gateDelta??0),u=a.up[0];return siluPlot(g,u)+`<div class="learning-metrics">${metric('真实 gate[0]',num(a.gate[0]))}${metric('实验 gate[0]',num(g))}${metric('固定 up[0]',num(u))}${metric('实验门控结果',num(silu(g)*u))}${metric('局部导数 ∂h/∂g',num(u*siluDerivative(g)))}</div>`+info('只改变一个门控分量并观察局部输出；未将实验结果送入 down 投影或后续层。');}
  if([9,10].includes(o.stage)){
    if(!o.trace.logits)return info('准备 logits 后可做全词表温度实验。');
    const tau=p.temperature??o.round.config.temperature,base=temperatureExperiment(o.trace.logits,o.round.config.temperature),changed=temperatureExperiment(o.trace.logits,tau),aa=base.top.map(r=>r.probability),bb=changed.top.map(r=>r.probability);
    aa.push(base.other);bb.push(changed.other);
    return `<div class="learning-metrics">${metric('本轮原温度',o.round.config.temperature)}${metric('实验温度',tau)}${metric('原全词表熵 / bit',num(base.entropy))}${metric('实验全词表熵 / bit',num(changed.entropy))}</div>${bars('完整有效词表概率：少量候选＋其他',aa,bb,[...base.top.map(r=>o.tokenById(r.id)),'其他候选'],1)}${info('所有 151665 个有效 token 参与 Softmax 与熵计算。图中其他候选合并；未施加 Top-k/Top-p。该滑块不修改右侧真实采样设置，也不承诺某次回答会更长或更正确。')}`;
  }
  if(o.stage===11)return `<div class="axis-comparison"><div><strong>层轴：一轮内部</strong><p>位置 ${position} → 第 1 层 → … → 第 24 层</p><small>结构重复；各层参数不同</small></div><div><strong>轮次轴：上下文增长</strong><p>第 ${o.roundIndex+1} 轮 → 追加一个 token → 第 ${o.roundIndex+2} 轮</p><small>同一模型参数；新增位置，旧 K/V 可复用</small></div></div>`;
  return info('本页以真实分词／查表与分步推导为主；使用计算页逐项追踪实际输入和输出。');
}

export function renderLearningPanel(o) {
  if(o.workbench)return renderWorkbenchLearning(o);
  const content=LEARNING_CONTENT[o.stage], entries=tensorDefinitions(o), selected=entries.some(t=>t.key===o.symbol)?o.symbol:entries[0].key;
  const depth=o.depth??'intuition',step=Math.min(o.derivationStep??0,content.derivation.length-1);
  const formula=content.formula.map(part=>Array.isArray(part)?`<button type="button" data-symbol-key="${part[0]}" aria-pressed="${selected===part[0]}">${part[1]}</button>`:`<span>${esc(part)}</span>`).join('');
  const common=`<section class="symbol-workbench"><div class="learning-formula" aria-label="点击公式中的符号检视实际张量">${formula}</div><div class="tensor-shapes">${entries.map(t=>`<button type="button" data-symbol-key="${t.key}" data-tensor="${t.key}" class="${t.key===selected?'selected':''}"><b>${t.key}</b><span>${t.shape}</span></button>`).join('')}</div><div class="tensor-zoom" role="group" aria-label="查看张量尺度">${[['component','一个分量'],['vector','一条向量'],['sequence','矩阵 / 热力图'],['column','指定列']].map(([key,label])=>`<button type="button" data-tensor-scope="${key}" aria-pressed="${(o.tensorScope??'component')===key}">${label}</button>`).join('')}</div><div class="tensor-inspector" data-symbol-display>${renderTensorInspector(o,selected)}</div></section>`;
  let body='';
  if(depth==='intuition')body=`<section class="learning-intuition"><p class="learning-goal">本页目标：${content.goal}</p><div class="concept-route">${content.route.map((text,i)=>`${i?'<span aria-hidden="true">→</span>':''}<div>${text}</div>`).join('')}</div><p>${content.intuition}</p><div class="operation-key"><span>Σ 乘积相加 → 标量</span><span>⊙ 对应分量相乘 → 向量</span><span>concat 顺序接长 → 保留各分量</span></div></section>`;
  if(depth==='derivation')body=`<section class="learning-derivation"><div class="derive-controls"><button type="button" class="tiny-button" data-derive-dir="-1" ${step===0?'disabled':''}>上一条</button><span>推导 ${step+1} / ${content.derivation.length}</span><button type="button" class="tiny-button" data-derive-dir="1" ${step===content.derivation.length-1?'disabled':''}>下一条</button></div><ol>${content.derivation.slice(0,step+1).map(([title,formula,note],i)=>`<li class="${i===step?'current':''}"><strong>${title}</strong><div class="derived-equation">${esc(formula)}</div><p>${note}</p></li>`).join('')}</ol></section>`;
  const settings=experimentSettings(o);
  const experiments=depth==='derivation'?`<section class="learning-experiment"><header><strong>教学对照实验</strong><button type="button" class="tiny-button" data-lab-reset>恢复原始条件</button></header><p class="experiment-boundary">独立数学实验或当前层局部重算。模型参数、缓存、真实生成设置保持原值。</p><div class="lab-settings">${settings}</div><div data-experiment-output>${renderLabOutput(o)}</div></section>`:'';
  const [question,answers,correct,reason]=content.quiz;
  const quiz=`<details class="learning-quiz" ${o.quizAnswer===undefined?'':'open'}><summary>检验一下：${question}</summary><div role="group" aria-label="选择预测后查看解释">${answers.map((answer,i)=>`<button type="button" class="tiny-button" data-quiz-answer="${i}" data-quiz-correct="${correct}" aria-pressed="${o.quizAnswer===i}">${answer}</button>`).join('')}</div><p data-quiz-feedback>${o.quizAnswer===undefined?'先做预测，再看解释。':`${o.quizAnswer===correct?'预测正确。':'可以再想一步。'}${reason}`}</p></details>`;
  const source=`<p class="learning-source">原理参考：<a href="${content.source[1]}" target="_blank" rel="noopener">${content.source[0]} ↗</a>；实际形状与参数以项目千问权重为准。</p>`;
  const explorer=renderInferenceExplorer(o);
  return {controls:`<div class="learning-depth" role="group" aria-label="学习深度">${[['intuition','直觉：理解作用'],['calculation','计算：追踪数据'],['derivation','推导：验证机制']].map(([key,label])=>`<button type="button" data-learning-depth="${key}" aria-pressed="${key===depth}">${label}</button>`).join('')}</div><p class="learning-context">第 ${o.roundIndex+1} 轮 · ${o.stage<=8?`第 ${o.layerIndex+1}/24 层 · 位置 ${o.row} · 查询头 ${(o.head??0)+1}`:`上下文末尾位置 ${context(o).position}`} · 三种深度共享当前计算记录</p>`,panel:body+(depth==='intuition'?`<details class="intuition-inspection"><summary>展开真实数值与张量探索</summary>${explorer}${common}</details>`:explorer+common)+experiments+quiz+source};
}

function renderWorkbenchLearning(o){
  const content=LEARNING_CONTENT[o.stage],entries=tensorDefinitions(o),selected=entries.some(t=>t.key===o.symbol)?o.symbol:entries[0].key;
  const detail=renderSelectionDetail({...o,intuition:content.intuition}),tab=o.inspectorTab??'details';
  const formula=`<div class="learning-formula">${content.formula.map(part=>Array.isArray(part)?`<button type="button" data-symbol-key="${part[0]}" aria-pressed="${selected===part[0]}">${part[1]}</button>`:`<span>${esc(part)}</span>`).join('')}</div>`;
  const tensor=`<details class="related-tensors"><summary>切换当前计算的张量 · ${selected}</summary><div class="tensor-picker">${entries.map(t=>`<button type="button" data-symbol-key="${t.key}" aria-pressed="${selected===t.key}">${t.key}</button>`).join('')}</div></details><div class="tensor-zoom">${[['component','分量'],['vector','向量'],['sequence','行切片'],['column','列切片']].map(([key,label])=>`<button type="button" data-tensor-scope="${key}" aria-pressed="${(o.tensorScope??'component')===key}">${label}</button>`).join('')}</div><div data-symbol-display>${renderTensorInspector(o,selected)}</div>`;
  let panel='';
  if(tab==='details')panel=o.selection?.kind==='node'&&['product','silu'].includes(o.selection.id)?detail.body:o.selection?.kind==='tensor'||o.selection?.kind==='node'&&entries.some(t=>t.key===o.symbol)?tensor:detail.body;
  if(tab==='math'){
    const step=Math.min(o.derivationStep??0,content.derivation.length-1),[title,equation,note]=content.derivation[step];
    panel=formula+`<div class="derive-controls"><button type="button" class="tiny-button" data-derive-dir="-1" ${step===0?'disabled':''}>←</button><span>${step+1} / ${content.derivation.length}</span><button type="button" class="tiny-button" data-derive-dir="1" ${step===content.derivation.length-1?'disabled':''}>→</button></div><h3>${title}</h3><p class="derived-equation">${esc(equation)}</p><p>${note}</p><button type="button" class="text-button" data-inspector-tab="experiment">用数值实验验证 →</button>`;
  }
  if(tab==='experiment')panel=`<p class="experiment-boundary">独立教学对照，不修改权重、缓存或正式生成参数。</p><button type="button" class="text-button" data-lab-reset>恢复原始条件</button><div class="lab-settings">${experimentSettings(o)}</div><div data-experiment-output>${renderLabOutput(o)}</div>${o.stage===10?`<details><summary>候选筛选与重复抽样对照</summary>${renderInferenceExplorer({...o,inspector:true})}</details>`:''}`;
  if(tab==='advanced'){
    const tool=o.inspectorTool==='input'?'input':'source';
    panel=`<label class="setting-label">高级查看 <select data-inspector-tool><option value="source"${tool==='source'?' selected':''}>局部来源、权重与实现</option><option value="input"${tool==='input'?' selected':''}>本轮完整输入</option></select></label>`+(tool==='source'?renderInferenceExplorer({...o,inspector:true}):o.inputHTML??'');
    const [question,answers,correct,reason]=content.quiz;
    panel+=`<details class="learning-quiz"><summary>检验理解：${question}</summary>${answers.map((answer,i)=>`<button type="button" class="tiny-button" data-quiz-answer="${i}" aria-pressed="${o.quizAnswer===i}">${answer}</button>`).join('')}<p>${o.quizAnswer===undefined?'选择后查看解释':`${o.quizAnswer===correct?'正确。':'再想一步。'}${reason}`}</p></details>`;
  }
  if(tab==='about')panel=`<h3>探索一个 Token 的计算路径</h3><p>从底部「下一步」开始，选择左侧阶段，点击中央对象检查数值。顶部可以切换 Layer 和 Token。</p><p>模型使用逐行 INT8 权重，激活与缓存来自浏览器 Worker。输入固定为「你叫什么名字」。</p><p>「教学步骤」解释当前计算；上方独立的「真实生成」追加回答 Token。历史回放从教学栏下拉菜单进入。公式、实验与高级来源在检查器中按需查看。</p><p>结构与实验说明见 <a href="./README.md" target="_blank" rel="noopener">README</a>。</p>`;
  if(tab!=='sampling')panel+=`<p class="learning-source"><a href="${content.source[1]}" target="_blank" rel="noopener">${content.source[0]} ↗</a></p>`;
  return {title:tab==='details'?(o.selection?.kind==='tensor'?entries.find(t=>t.key===selected).label:detail.title):({math:'数学推导',experiment:'教学实验',advanced:'高级查看',sampling:'采样参数',about:'关于实验'}[tab]),controls:`<div class="learning-depth" role="group" aria-label="可视化显示">${[['intuition','概览'],['calculation','数值']].map(([key,label])=>`<button type="button" data-learning-depth="${key}" aria-pressed="${key===(o.depth==='derivation'?'calculation':o.depth)}">${label}</button>`).join('')}</div>`,panel};
}
