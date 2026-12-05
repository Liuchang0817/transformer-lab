// Read-only, local provenance over actual forward records. Counterfactual
// experiments stay in learning-lab.js and never write to these records.
import { HEAD_WIDTH, HEADS, KV_HEADS, WIDTH, distribution, randomAt, choose } from './engine.js';
import { rankedFor } from './computation-lesson.js';

const esc = value => String(value).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const n = x => Number.isFinite(x) ? Number(x.toPrecision(7)).toString() : x === -Infinity ? '−∞' : '—';
const pct = x => `${(x * 100).toFixed(4)}%`;
const clamp = (x, max) => Math.max(0, Math.min(max, Math.trunc(Number(x) || 0)));
const metric = (label, value) => `<div class="learning-metric"><small>${label}</small><b>${value}</b></div>`;
const note = text => `<p class="learning-note">${text}</p>`;
const table = (labels, rows, caption = '') => `<div class="explorer-scroll"><table class="tensor-table">${caption ? `<caption>${caption}</caption>` : ''}<thead><tr>${labels.map(x => `<th scope="col">${x}</th>`).join('')}</tr></thead><tbody>${rows.map(row => `<tr>${row.map(x => `<td>${x}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const number = (field, label, value, max) => `<label>${label} <input type="number" data-explorer-field="${field}" value="${value}" min="0" max="${max}" step="1"></label>`;

export function tensorStats(values, bins = 12) {
  let min = Infinity, max = -Infinity, sum = 0, squares = 0, count = 0, masked = 0;
  for (const x of values) {
    if (!Number.isFinite(x)) { masked++; continue; }
    min = Math.min(min, x); max = Math.max(max, x); sum += x; squares += x * x; count++;
  }
  const histogram = Array(bins).fill(0);
  if (count) for (const x of values) if (Number.isFinite(x)) histogram[Math.min(bins - 1, Math.floor((x - min) / (max - min || 1) * bins))]++;
  return { min: count ? min : null, max: count ? max : null, mean: count ? sum / count : null, rms: count ? Math.sqrt(squares / count) : null, count, masked, histogram };
}

export function tensorDifference(values, baseline) {
  if (values.length !== baseline.length) return null;
  let max = 0, squares = 0, count = 0, changedMask = 0;
  const differences = Array.from(values, (x, d) => {
    if (!Number.isFinite(x) || !Number.isFinite(baseline[d])) { if (x !== baseline[d]) changedMask++; return null; }
    const delta = x - baseline[d]; max = Math.max(max, Math.abs(delta)); squares += delta * delta; count++; return delta;
  });
  return { max, rms: count ? Math.sqrt(squares / count) : 0, changedMask, differences };
}

const attentionCache = new WeakMap();
export function attentionRow(rows, layer, query, head, length = rows.length) {
  const a = rows[query].layers[layer], kv = Math.floor(head / (HEADS / KV_HEADS));
  let cached = attentionCache.get(a);
  if (!cached) { cached = new Map(); attentionCache.set(a, cached); }
  const key = `${head}:${length}`;
  if (cached.has(key)) return cached.get(key);
  const raw = Array.from({ length }, (_, j) => {
    const k = rows[j].layers[layer].k;
    let sum = 0; for (let d = 0; d < HEAD_WIDTH; d++) sum += a.q[head * HEAD_WIDTH + d] * k[kv * HEAD_WIDTH + d];
    return sum;
  });
  // Match the runtime's FP32 score storage before exponentiation.
  const scaled = raw.map(x => Math.fround(x / Math.sqrt(HEAD_WIDTH)));
  const masked = scaled.map((x, j) => j > query ? -Infinity : x);
  let max = -Infinity; for (const x of masked) max = Math.max(max, x);
  const exp = masked.map(x => Math.exp(x - max)), denominator = exp.reduce((s, x) => s + x, 0);
  const actual = Array.from({ length }, (_, j) => a.weights[head][j] ?? 0);
  const result = { raw, scaled, masked, exp, denominator, max, actual, kv,
    // The runtime stores each exponential in FP32, divides by its FP64 sum,
    // then writes probabilities back to FP32.
    reconstructed: exp.map(x => Math.fround(Math.fround(x) / denominator)) };
  // Limit alternate heads/windows retained on a single forward row.
  if (cached.size >= 3) cached.delete(cached.keys().next().value);
  cached.set(key, result);
  return result;
}

export function attentionContribution(rows, layer, query, head, dimension, length = rows.length) {
  const a = rows[query].layers[layer], kv = Math.floor(head / 7);
  const terms = Array.from({ length }, (_, j) => ({ position: j, weight: a.weights[head][j] ?? 0, value: rows[j].layers[layer].v[kv * 64 + dimension],
    contribution: (a.weights[head][j] ?? 0) * rows[j].layers[layer].v[kv * 64 + dimension] }));
  return { terms, sum: terms.reduce((s, x) => s + x.contribution, 0), actual: a.mixed[head * 64 + dimension] };
}

export function renderTensorStats(values) {
  const s = tensorStats(values), peak = Math.max(1, ...s.histogram);
  return `<div class="tensor-statistics"><div class="learning-metrics">${metric('已读取 / 非有限项', `${s.count} / ${s.masked}`)}${metric('最小值 / 最大值', `${n(s.min)} / ${n(s.max)}`)}${metric('均值 / RMS', `${n(s.mean)} / ${n(s.rms)}`)}</div><div class="tensor-histogram" role="img" aria-label="已读取数值的等宽直方图，范围 ${n(s.min)} 至 ${n(s.max)}">${s.histogram.map((count, i) => `<i style="height:${count / peak * 100}%" title="区间 ${i + 1}：${count} 项"></i>`).join('')}</div>${note('统计与分布仅覆盖已读取的切片；−∞ 遮罩等非有限项单独计数。')}</div>`;
}

function projections(o, a, head, dim) {
  const kv = Math.floor(head / 7), start = Math.floor(dim / 8) * 8, component = o.projectionComponent ?? dim;
  const data = o.projectionInspection;
  const current = data?.layer === o.layerIndex && data?.head === head && data?.component === component;
  const cards = [['Q', a.qRaw, a.q, head, '14 × 64'], ['K', a.kRaw, a.k, kv, '2 × 64'], ['V', a.v, a.v, kv, '2 × 64']].map(([name, raw, rotated, h, shape]) => `<section class="qkv-inspect ${name.toLowerCase()}-color"><h5>${name} · 头 ${h + 1} / ${name === 'Q' ? 14 : 2}</h5>${note(`整体 ${shape}；本头 64 维`)}<div class="explorer-scroll"><table class="tensor-table"><thead><tr><th>分量</th><th>投影输出</th><th>${name === 'V' ? 'V 不旋转' : 'RoPE 后'}</th></tr></thead><tbody>${Array.from({ length: 8 }, (_, j) => start + j).map(d => `<tr><th><button class="tiny-button" type="button" data-projection-cell="${name}:${d}" aria-pressed="${d === component}">[${d}]</button></th><td>${n(raw[h * 64 + d])}</td><td>${n(rotated[h * 64 + d])}</td></tr>`).join('')}</tbody></table></div></section>`).join('');
  const name = o.projectionName ?? 'Q', record = current ? data.projections[name] : null;
  const inputIndex = clamp(o.explorer?.inputDimension, 895), from = Math.floor(inputIndex / 8) * 8;
  let proof = note('点击任意分量后读取完整权重行，查看该输出来自全部 896 个输入分量的乘加。');
  if (record) {
    let sum = 0; for (let d = 0; d < WIDTH; d++) sum += a.rms1.out[d] * record.weights[d];
    const actual = (name === 'Q' ? a.qRaw : name === 'K' ? a.kRaw : a.v)[record.row];
    proof = `<div class="explorer-fields">${number('inputDimension', '输入维度 t', inputIndex, 895)}</div>` + table(['t', 'x[t]', `${name} 权重 W[r,t]`, '乘积', '截至 t 的累计和'], Array.from({ length: 8 }, (_, j) => from + j).map(d => {
      let prefix = 0; for (let t = 0; t <= d; t++) prefix += a.rms1.out[t] * record.weights[t];
      return [d, n(a.rms1.out[d]), n(record.weights[d]), n(a.rms1.out[d] * record.weights[d]), n(prefix)];
    }), `真实反量化权重 [${record.shape.join(', ')}] 的第 ${record.row} 行`) + `<div class="learning-metrics">${metric('全部 896 项之和', n(sum))}${metric('偏置 b[r]', n(record.bias))}${metric('实际输出', n(actual))}${metric('|Σ+b−实际值|', n(Math.abs(sum + record.bias - actual)))}</div>`;
  }
  return note(`GQA：Q${head + 1} → K${kv + 1} / V${kv + 1}；Q1–Q7 共享 KV1，Q8–Q14 共享 KV2。`) + `${o.inspector?'':`<div class="qkv-inspection-grid">${cards}</div>`}<div class="explorer-fields"><strong>来源：${name} 头内分量 ${component}</strong><button type="button" class="tiny-button" data-read-projection>读取完整 Q/K/V 权重行</button></div>${proof}`;
}

function attention(o, a, head, dim, query, T) {
  const key = clamp(o.explorer?.keyPosition ?? query, T - 1), view = o.explorer?.attentionView ?? 'actual';
  const data = attentionRow(o.rows, o.layerIndex, query, head, T);
  const rowStart = Math.floor(query / 12) * 12, colStart = Math.floor(key / 12) * 12;
  const queries = Array.from({ length: Math.min(12, T - rowStart) }, (_, i) => rowStart + i);
  const keys = Array.from({ length: Math.min(12, T - colStart) }, (_, i) => colStart + i);
  const gridRows = queries.map(i => attentionRow(o.rows, o.layerIndex, i, head, T));
  let extent = 0; for (const r of gridRows) for (const j of keys) if (Number.isFinite(r[view][j])) extent = Math.max(extent, Math.abs(r[view][j]));
  const cells = `<div class="explorer-scroll"><table class="attention-inspection"><caption>查询行 Q × 键列 K · 全矩阵 [${T}, ${T}]，当前窗口最多 12 × 12</caption><thead><tr><th>Q ＼ K</th>${keys.map(j => `<th>${j}</th>`).join('')}</tr></thead><tbody>${queries.map((i, index) => `<tr><th>${i}</th>${keys.map(j => {
    const x = gridRows[index][view][j], masked = j > i && ['masked', 'actual'].includes(view);
    const color = x >= 0 ? '106,77,197' : '37,122,166';
    return `<td><button type="button" data-attention-cell="${i}:${j}" class="${masked ? 'masked' : ''}" aria-label="查询位置 ${i}，键位置 ${j}，${n(x)}${j > i ? '，未来位置' : ''}" aria-pressed="${i === query && j === key}" style="--heat:rgba(${color},${.06 + .74 * Math.abs(Number.isFinite(x) ? x : 0) / (extent || 1)})" title="Q 位置 ${i} / K 位置 ${j}：${n(x)}${j > i ? '；未来位置' : ''}">${masked ? view === 'actual' ? '0' : '−∞' : n(x)}</button></td>`;
  }).join('')}</tr>`).join('')}</tbody></table></div>`;
  const q = a.q.subarray(head * 64, head * 64 + 64), k = o.rows[key].layers[o.layerIndex].k.subarray(data.kv * 64, data.kv * 64 + 64);
  const productStart = Math.floor(dim / 8) * 8;
  const contributions = attentionContribution(o.rows, o.layerIndex, query, head, dim, T);
  const sum = data.actual.reduce((s, x) => s + x, 0), term = contributions.terms[key];
  if(o.inspector)return note(`Q 位置 ${query}，K 位置 ${key}；点积使用全部 64 项，分母使用整行有效位置。`)+table(['d','Q[d]','K[d]','乘积'],Array.from({length:8},(_,j)=>productStart+j).map(d=>[d,n(q[d]),n(k[d]),n(q[d]*k[d])]))+`<div class="learning-metrics">${metric('点积',n(data.raw[key]))}${metric('指数分母',n(data.denominator))}${metric('权重和',n(sum))}${metric(`实际 H[${dim}]`,n(contributions.actual))}</div><details><summary>所有位置的 V 贡献</summary>${table(['位置','A','V','A×V'],contributions.terms.map(t=>[t.position,n(t.weight),n(t.value),n(t.contribution)]))}</details>`;
  return `<div class="explorer-fields">${number('keyPosition', '键位置 j / 列窗口', key, T - 1)}<label>热力图数值 <select data-explorer-field="attentionView">${[['raw','QKᵀ 原始点积'],['scaled','÷√64 后'],['masked','Causal Mask 后'],['actual','实际 Softmax 权重']].map(([v, label]) => `<option value="${v}"${v === view ? ' selected' : ''}>${label}</option>`).join('')}</select></label></div>${note('紫色：正分数或概率；蓝色：负分数；斜线：未来遮罩。颜色按当前窗口最大幅值缩放，数值保留原值。Mask 前的未来分数由真实 Q/K 只读重算，仅供检查。')}${cells}<p class="selected-provenance">当前单元格：Q「${o.tokenById(o.trace.ids[query])}」位置 ${query} → K「${o.tokenById(o.trace.ids[key])}」位置 ${key} · ${key > query ? '未来位置，被遮罩' : '可访问'}</p><div class="learning-metrics">${metric('64 项点积', n(data.raw[key]))}${metric('缩放因子', '1 / √64 = 0.125')}${metric('遮罩后', n(data.masked[key]))}${metric('稳定指数 exp(s−max)', n(data.exp[key]))}${metric('完整行分母 Σ exp', n(data.denominator))}${metric('实际 A[i,j]', n(data.actual[key]))}${metric('完整行权重和', n(sum))}${metric('重算与运行时最大差异', n(Math.max(...data.actual.map((x, j) => Math.abs(x - data.reconstructed[j])))))}</div><details><summary>点积来源：当前维度附近的 8 项（完整计算使用 64 项）</summary>${table(['d', 'Q[d]', 'K[d]', 'Q[d]×K[d]'], Array.from({ length: 8 }, (_, j) => productStart + j).map(d => [d, n(q[d]), n(k[d]), n(q[d] * k[d])]))}</details><details ${o.stage === 5 ? 'open' : ''}><summary>聚合来源：H[${dim}] = Σ A[i,j] × V[j,${dim}]</summary><div class="learning-metrics">${metric('选中 token 的贡献', `${n(term.weight)} × ${n(term.value)} = ${n(term.contribution)}`)}${metric('全部位置贡献之和', n(contributions.sum))}${metric('实际 H[d]（FP32）', n(contributions.actual))}${metric('求和误差', n(Math.abs(contributions.sum - contributions.actual)))}</div>${table(['键位置 j', '实际 A[i,j]', `V[j,${dim}]`, '加权贡献'], contributions.terms.map(t => [`<button type="button" class="tiny-button" data-attention-key="${t.position}" aria-pressed="${t.position === key}">${t.position} · ${o.tokenById(o.trace.ids[t.position])}</button>`, n(t.weight), n(t.value), n(t.contribution)]), '含模板在内的所有位置；未来贡献为 0')}</details>`;
}

function norm(o, a, row, dim) {
  const last = o.stage === 9, second = o.stage === 7;
  const input = last ? row.layers[23].output : second ? a.residual : a.input;
  const r = last ? row.final : second ? a.rms2 : a.rms1;
  const gamma = last ? o.norms.final : o.norms.blocks[o.layerIndex][second ? 'rms2' : 'rms1'];
  return `<div class="learning-metrics">${metric('全部 896 项平方和', n(input.reduce((s, x) => s + x * x, 0)))}${metric('均方', n(r.meanSquare))}${metric('RMS（不含 ε）', n(r.rms))}${metric('实际除数 √(均方+10⁻⁶)', n(r.divisor))}</div>` + table(['d', '输入 x[d]', 'x[d]²', '归一化 x / 除数', '学习参数 γ[d]', '实际输出'], [[dim, n(input[dim]), n(input[dim] ** 2), n(r.normalized[dim]), n(gamma[dim]), n(r.out[dim])]]) + `<details><summary>比较归一化前后完整数值分布</summary><h5>输入</h5>${renderTensorStats(input)}<h5>乘 γ 后的输出</h5>${renderTensorStats(r.out)}</details>`;
}

function ffn(o, a, dim) {
  const feature = clamp(o.explorer?.featureDimension ?? dim, 4863), data = o.linearInspection;
  const g = a.gate[feature], u = a.up[feature], activated = g / (1 + Math.exp(-g));
  let proof = note('可读取 gate、up 或 down 的实际权重行，核对完整输入点积。');
  if (data?.layer === o.layerIndex) {
    const input = data.name === 'down_proj' ? a.activated : a.rms2.out;
    const output = data.name === 'down_proj' ? a.compressed : data.name === 'gate_proj' ? a.gate : a.up;
    let total = 0; for (let d = 0; d < input.length; d++) total += input[d] * data.weights[d];
    const selected = clamp(o.explorer?.inputDimension, input.length - 1), start = Math.floor(selected / 8) * 8;
    proof = `<p>已读取 ${esc(data.name)} 第 ${data.component} 行 · Shape [${data.shape}]</p><div class="explorer-fields">${number('inputDimension', '检查输入维度', selected, input.length - 1)}</div>` + table(['输入维度', '输入值', '实际权重', '乘积'], Array.from({ length: Math.min(8, input.length - start) }, (_, j) => start + j).map(d => [d, n(input[d]), n(data.weights[d]), n(input[d] * data.weights[d])])) + `<div class="learning-metrics">${metric(`${input.length} 项乘加`, n(total))}${metric('实际输出', n(output[data.component]))}${metric('误差', n(Math.abs(total - output[data.component])))}</div>`;
  }
  return `<div class="explorer-fields">${number('featureDimension', '升维特征 r', feature, 4863)}</div><div class="concept-route"><div>y₂ [896] → gate [4864]<br>g[${feature}] = ${n(g)}</div><span>⊙</span><div>y₂ [896] → up [4864]<br>u[${feature}] = ${n(u)}</div><span>→</span><div>down [896]<br>D[${dim}] = ${n(a.compressed[dim])}</div></div>` + table(['gate', 'sigmoid(gate)', 'SiLU(gate)', 'up', 'SiLU × up', '实际门控值'], [[n(g), n(1 / (1 + Math.exp(-g))), n(activated), n(u), n(activated * u), n(a.activated[feature])]]) + `<div class="explorer-fields">${[['gate_proj',`读取 gate[${feature}] 权重`],['up_proj',`读取 up[${feature}] 权重`],['down_proj',`读取 down[${dim}] 权重`]].map(([name, label]) => `<button type="button" class="tiny-button" data-read-linear="${name}">${label}</button>`).join('')}</div>${proof}`;
}

export function samplingReason(row, rank, rows, config) {
  if (config.method === 'greedy') return rank === 0 ? '最高分，贪心保留' : '低于最高分';
  if (config.method === 'sample') return '完整有效词表保留';
  if (config.method.includes('k') && rank >= config.k) return `排名 ${rank + 1} > k=${config.k}`;
  if (config.method === 'top-k') return `排名 ${rank + 1} ≤ k=${config.k}`;
  if (config.p === 1) return config.method === 'top-k-p' ? 'p=1：保留 Top-k 集合内全部候选' : 'p=1：保留全部有效候选';
  const before = row.cumulative - row.prob;
  const mass = config.method === 'top-k-p' ? rows.slice(0, config.k).reduce((s, r) => s + r.prob, 0) : 1;
  return `${row.keep ? '保留' : '过滤'}：此前累计${config.method === 'top-k-p' ? '（Top-k 内归一化）' : ''} ${pct(before / mass)} ${row.keep ? '<' : '≥'} p=${config.p}${row.keep && row.cumulative / mass >= config.p ? '；本项跨过阈值' : ''}`;
}

let samplingCache;
function sampling(o) {
  const p = o.explorer?.sampling ?? {}, config = { ...o.round.config, ...p };
  const base = rankedFor(o.trace.logits, o.round.config), key = JSON.stringify(config);
  const changed = !Object.keys(p).length ? base : samplingCache?.logits === o.trace.logits && samplingCache.key === key ? samplingCache.rows : distribution(o.trace.logits, config);
  if(Object.keys(p).length) samplingCache={logits:o.trace.logits,key,rows:changed};
  const baseline = new Map(base.slice(0, 16).map(r => [r.id, r]));
  const repeat = clamp(o.explorer?.sampleCount, 64), samples = Array.from({ length: repeat }, (_, i) => ({ random: randomAt(config.seed, i), id: choose(changed, randomAt(config.seed, i)) }));
  const kept = changed.filter(r => r.keep), mass = kept.reduce((s, r) => s + r.prob, 0);
  return `<p class="experiment-boundary">采样对照：使用本轮真实 logits，独立调整参数并重复抽样；下方样本不写入回答。正式生成使用右侧设置；历史轮次保留原设置。</p><div class="explorer-fields"><label>温度 T <input type="number" data-sampling-param="temperature" min="0.2" max="2" step="0.1" value="${config.temperature}"></label><label>策略 <select data-sampling-param="method">${[['greedy','贪心'],['sample','完整分布采样'],['top-k','Top-k'],['top-p','Top-p'],['top-k-p','Top-k → Top-p']].map(([v, label]) => `<option value="${v}"${v === config.method ? ' selected' : ''}>${label}</option>`).join('')}</select></label><label>Top-k <input type="number" min="1" max="151665" step="1" data-sampling-param="k" value="${config.k}"></label><label>Top-p <input type="number" min="0.01" max="1" step="0.01" data-sampling-param="p" value="${config.p}"></label></div>${note('Temperature 先改变完整分布；Top-k 保留排名前 k 项；Top-p 保留累计达到 p 的最小前缀。组合策略先 Top-k，再在其归一化分布上 Top-p。')}<div class="learning-metrics">${metric('本轮 / 对照温度', `${o.round.config.temperature} / ${config.temperature}`)}${metric('保留候选数', kept.length)}${metric('保留的原概率质量', pct(mass))}${metric('过滤后概率和', n(kept.reduce((s, r) => s + r.filtered, 0)))}</div>${table(['排名 / Token', '真实 logit', '本轮 p → 对照 p', '对照过滤后 p′', '保留 / 过滤原因'], changed.slice(0, 16).map((r, i) => [`${i + 1} · ${o.tokenById(r.id)}<small> ID ${r.id}</small>`, n(r.logit), `<span class="comparison-prob"><i style="width:${(baseline.get(r.id)?.prob ?? 0) * 100}%"></i><b style="width:${r.prob * 100}%"></b></span>${pct(baseline.get(r.id)?.prob ?? 0)} → ${pct(r.prob)}`, pct(r.filtered), samplingReason(r, i, changed, config)]))}<div class="explorer-fields"><button type="button" class="tiny-button" data-repeat-sample ${repeat >= 64 ? 'disabled' : ''}>重复采样（${repeat} / 64）</button><button type="button" class="tiny-button" data-sampling-reset>恢复本轮参数</button></div><div class="sample-history">${samples.map((s, i) => `<span title="种子 ${config.seed}，序号 ${i}；u=${n(s.random)}">${i + 1}. ${o.tokenById(s.id)} <small>u=${n(s.random)}</small></span>`).join('') || '点击重复采样，比较同一概率分布下的抽样结果。'}</div>`;
}

function cache(o, T, head, dim) {
  const kv = Math.floor(head / 7), position = clamp(o.explorer?.cachePosition ?? T - 1, T - 1), report = o.round.cache ?? o.cacheReport;
  const data = o.cacheInspection, valid = data?.layer === o.layerIndex && data?.head === kv && data?.position === position;
  const old = Math.min(T, o.roundIndex === 0 ? 0 : T - 1), row = o.rows[position].layers[o.layerIndex];
  return `<div class="learning-metrics">${metric('本轮输入', `${T} 个 token`)}${metric('执行方式', report?.phase ?? (o.roundIndex === 0 ? 'Prefill（前向记录）' : 'Decode（前向记录）'))}${metric('本轮新计算位置数', report?.processed ?? (o.roundIndex === 0 ? T : 1))}${metric('可复用旧位置数', report?.previousLength ?? old)}</div><div class="cache-timeline" role="img" aria-label="${T} 个缓存位置，${old} 个复用位置">${Array.from({ length: T }, (_, j) => `<button type="button" data-cache-position="${j}" class="${j < old ? 'reused' : 'fresh'}" aria-pressed="${j === position}" title="位置 ${j}：${j < old ? '历史 K/V 复用' : '本轮计算'}">${j}</button>`).join('')}</div>${note('Prefill 遍历完整提示词建立缓存（当前 JS 内核逐位置处理）；Decode 仅计算新增位置的 24 层 Q/K/V，读取历史 K/V。旧位置因因果遮罩不依赖后来 token，故可复用；注意力仍需读取全部历史键值。')}<p>每层 K、V Shape 均为 [${T}, 2, 64]，FP32；24 层逻辑存储 ${(T * 24 * 2 * 2 * 64 * 4 / 1024).toFixed(1)} KiB。容量根据真实形状计算，未计 JavaScript 对象开销。</p><div class="explorer-fields">${number('cachePosition', '缓存位置', position, T - 1)}<span>查询头 ${head + 1} → KV 头 ${kv + 1}</span><button type="button" class="tiny-button" data-read-cache>读取 Worker 中这一项真实 Cache</button></div>${table(['来源', `K[${dim}]（已旋转）`, `V[${dim}]（未旋转）`], [['本轮前向激活记录', n(row.k[kv * 64 + dim]), n(row.v[kv * 64 + dim])], ...(valid ? [['Worker 实际缓存副本', n(data.k[dim]), n(data.v[dim])]] : [])])}${valid ? note(`Worker 当前缓存长度 ${data.length}；历史回放只检查前 ${T} 项，不回滚或写入 Cache。选中 K/V 与记录的误差：${n(Math.abs(data.k[dim] - row.k[kv * 64 + dim]))} / ${n(Math.abs(data.v[dim] - row.v[kv * 64 + dim]))}。`) : note('前向记录中的 K/V 是内核写入缓存的同一数值。点击读取可进一步核对 Worker 实际内容；此处没有模拟缓存数据。')}${o.history?.length ? `<div class="round-comparison"><h5>生成历史与参数对比</h5>${table(['轮次', '输入长度', '生成 Token', '温度 / 策略', 'k / p'], o.history.map((r, i) => [`<button type="button" class="tiny-button" data-round="${i}" aria-pressed="${i === o.roundIndex}">第 ${i + 1} 轮</button>`, r.length, o.tokenById(r.chosen), `${r.config.temperature} / ${esc(r.config.method)}`, `${r.config.k} / ${r.config.p}`]))}</div>` : ''}`;
}

const sources = [
  ['qwen2-tokenizer.js', 'encode → tokenize → BPE merges', '与字节数及合并轮数有关；当前实现逐轮搜索相邻对'],
  ['qwen2-runtime.js', 'forward: embedding[id * WIDTH + d]', '一次查表 O(d)，不构造 one-hot'],
  ['qwen2-runtime.js', 'rmsNorm: meanSquare → divisor → normalized → out', '每位置 O(d)，学习参数 γ 有 d 项'],
  ['qwen2-runtime.js', 'matvec → applyRoPE → inspectProjection', '投影 O(d²)，旋转 O(d)；GQA 的 K/V 输出仅 128 维'],
  ['qwen2-runtime.js', 'forward: scores[j] = sum / √HEAD_DIM', '当前位置每个 Q 头 O(T·dₕ)，Prefill 全序列 O(T²·d)'],
  ['qwen2-runtime.js', 'forward: probs → cache[j].v × probs[j] → mixed', '每位置聚合 O(T·d)，每行概率和约为 1'],
  ['qwen2-runtime.js', 'matvec(mixed, o_proj) → add(input, projected)', '投影 O(d²)，残差 O(d)；形状必须相同'],
  ['qwen2-runtime.js', 'rmsNorm(residual, post_attention_layernorm)', 'O(d)；参数独立于注意力前归一化'],
  ['qwen2-runtime.js', 'gate/up → silu(gate) × up → down → add', 'O(d·d_ff)；门控逐项计算 O(d_ff)'],
  ['qwen2-runtime.js', 'logits: matvec(row.final.out, embedding)', '全词表投影 O(V·d)，输入输出共享词嵌入'],
  ['engine.js', 'distribution → randomAt → choose', '全词表 Softmax O(V)，当前排序 O(V log V)'],
  ['qwen2-worker.js', 'prefill: reset + forward(ids)；append: forward(new)', '缓存空间 O(L·T·2·H_KV·dₕ)，避免重复计算旧位置投影'],
];

function runComparison(o) {
  return `<div class="round-comparison"><h5>比较不同设置生成的实际回答</h5><div class="explorer-fields"><button type="button" class="tiny-button" data-save-run ${o.history?.length?'':'disabled'}>保存当前回答对比</button><button type="button" class="tiny-button" data-clear-runs>清除对比</button></div>${note('最多保存 4 次实际生成的回答，保留到刷新页面前。保存后重置实验、调整右侧采样设置并重新生成，再保存比较。每项保留逐轮设置；若中途改过参数，会如实列出。单轮重复采样请使用第 11 阶段。')}${o.savedRuns?.length?table(['记录','真实回答','采样设置（逐轮）'],o.savedRuns.map((r,i)=>[`${i+1} · ${r.count} token · ${r.done?'结束':'未结束'}`,esc(r.text)||'（等待完整字节）',`<details><summary>展开 ${r.configurations.length} 轮设置</summary>${r.configurations.map((c,j)=>`<p>${j+1}: T=${c.temperature}，${esc(c.method)}，k=${c.k}，p=${c.p}，seed=${c.seed}</p>`).join('')}</details>`])):''}</div>`;
}

export function renderInferenceExplorer(o) {
  const T = o.trace?.ids.length ?? 0, query = o.stage >= 9 ? T - 1 : o.row;
  const row = o.rows?.[query], a = row?.layers[o.layerIndex], head = o.head ?? 0;
  const dimensionMax = [3,4,5,11].includes(o.stage) ? 63 : 895;
  const dim = clamp(o.stage===3 ? o.projectionComponent : o.stage===8 ? o.explorer?.outputDimension??0 : [4,5].includes(o.stage) && !['q','H'].includes(o.symbol) ? o.explorer?.outputDimension ?? 0 : o.tensorComponent, dimensionMax);
  let body = '';
  if (a) {
    if (o.stage === 3) body = projections(o, a, head, dim);
    if ([4,5].includes(o.stage)) body = attention(o, a, head, dim, query, T);
    if ([2,7,9].includes(o.stage)) body = norm(o, a, row, dim);
    if (o.stage === 8) body = ffn(o, a, dim);
    if (o.stage === 10 && o.trace.logits) body = sampling(o);
    if (o.stage === 11) body = cache(o, T, head, dim) + runComparison(o);
    if (o.stage === 6) body = table(['d', '本层输入 X', '输出投影 O', 'X + O', '实际残差 R'], [[dim, n(a.input[dim]), n(a.projected[dim]), n(a.input[dim] + a.projected[dim]), n(a.residual[dim])]]) + note(`头拼接 H 的维度 ${dim} 来自查询头 ${Math.floor(dim / 64) + 1}、头内分量 ${dim % 64}；输出投影后再与本层输入相加。`);
  }
  const source = sources[o.stage];
  return `${body ? `<section class="inference-explorer"><header><strong>真实计算探索器</strong><span>与三种学习深度同步</span></header>${o.stage !== 10 ? `<div class="explorer-fields">${number('dimension', '检查输出维度 d', dim, dimensionMax)}</div>` : ''}${body}</section>` : ''}<details class="implementation-note"><summary>实现对应与计算复杂度</summary><p><a href="./${source[0]}" target="_blank" rel="noopener">${source[0]}</a></p><code>${esc(source[1])}</code>${note(source[2])}${note('L=层数，T=上下文长度，d=896，dₕ=64，d_ff=4864，V=词表大小。这里提供局部来源核对，不宣称完整可微计算图。')}</details>`;
}
