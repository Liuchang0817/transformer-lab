import { WIDTH, HEADS, KV_HEADS, HEAD_WIDTH, LAYERS, MAX_NEW, TOKEN_VOCAB, distribution, randomAt, choose } from './engine.js';
import { EOS, END_OF_TEXT } from './qwen2-tokenizer.js';

export const COMPUTATION_STEPS = {
  2: ['计算均方根', '统一缩放', '乘学习权重'],
  3: ['输入乘权重', '乘积求和与偏置', '展开 Q / K / V', '拆分注意力头', '旋转 Q 和 K', '交给注意力打分'],
  4: ['取出 Q 和 K', '与前方位置打分', '与当前位置打分', '查看未来位置的对照分数', '除以 √64', '遮住未来位置'],
  5: ['指数变换', '除以指数总和', '权重乘 V', '汇总头输出'],
  6: ['拼接 14 个头', '输出投影', '加回注意力前输入'],
  7: ['计算新的均方根', '统一缩放', '乘第二套学习权重'],
  8: ['gate / up 双路升维', 'SiLU 激活 gate', '逐项门控', 'down 降维', '残差相加与层间传递'],
  9: ['最终 RMSNorm', '取最后一个位置', '与候选词向量点积', '得到全词表 logits'],
  10: ['温度调整', '全词表 Softmax', '筛选并重新归一化', '选出下一个 token'],
  11: ['接收选中 token', '拼接与解码', '检查停止条件', '准备下一轮上下文'],
};

const n = x => Number.isFinite(x) ? Number(x.toPrecision(3)).toString() : x === -Infinity ? '−∞' : '—';
const percent = x => `${(x * 100).toFixed(3)}%`;
const arr = x => Array.from(x);
const arrow = '<span class="calc-arrow" aria-hidden="true">→</span>';
const note = (seen, why, formula = '') => `<p><strong>眼前的变化</strong><br>${seen}</p><p><strong>为什么这样算</strong><br>${why}</p>${formula ? `<details class="formula-details"><summary>展开计算公式</summary><p class="formula">${formula}</p></details>` : ''}`;
const box = (title, body, kind = '') => `<div class="calc-box ${kind}"><small>${title}</small><div>${body}</div></div>`;
const line = (...items) => `<div class="calc-line">${items.join(arrow)}</div>`;
const hint = text => `<p class="scene-hint">${text}</p>`;
const result = text => `<div class="calc-handoff reveal"><strong>本页输出 →</strong> ${text}</div>`;
function vec(title, values, offset = 0, actual = values.length) {
  return box(`${title} · ${actual} 维`, `<div class="calc-components">${arr(values).slice(0, 4).map((v, i) => `<span><small>分量 ${offset + i}</small><b>${n(v)}</b></span>`).join('')}<i>…</i></div>`);
}
const station = (id, title, value, kind = '') => `<div class="operation-station ${kind}" data-node="${id}"><small>${title}</small><b>${value}</b></div>`;
const transfer = (from, to, value) => `<span hidden data-transfer-from="${from}" data-transfer-to="${to}" data-transfer-value="${value}"></span>`;
const exact = (title, data) => `<details class="lesson-details"><summary>${title} · 查看完整精度</summary><pre>${JSON.stringify(data, null, 2)}</pre></details>`;
const purpose = text => `<p class="calc-purpose">${text}</p>`;
function residualPath(input, update, output, ready, prefix = '', updateReady = ready) {
  return `<div class="residual-route"><div class="route-label">同一位置 · 原表示沿旁路保留</div><div class="residual-grid">${station('skip-start', `${prefix}原表示`, n(input[0]))}<div class="skip-wire">保持原值 →</div>${station('skip-end', '旁路分量 0', n(input[0]), 'identity')}<div class="branch-wire">↓ 进入计算分支</div><div></div><div class="plus-sign">＋</div>${station('update', '计算得到的更新', updateReady ? n(update[0]) : '等待计算')}<div class="operation-wire">→ 汇合</div>${station('residual-result', '相加后的分量 0', ready ? n(output[0]) : '等待相加', ready ? 'arrived' : '')}</div>${ready ? transfer('skip-start', 'skip-end', n(input[0])) + transfer('skip-end', 'residual-result', n(input[0])) + transfer('update', 'residual-result', n(update[0])) : ''}</div>`;
}
function pairs(title, columns, rows) {
  return `<div class="calc-table"><small>${title}</small><table class="lesson-values"><thead><tr>${columns.map(c => `<th>${c}</th>`).join('')}</tr></thead><tbody>${rows.map((cells, i) => `<tr class="reveal" style="--delay:${i * 100}ms">${cells.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
const four = fn => Array.from({ length: 4 }, (_, d) => fn(d));
const headPart = (v, h) => v.subarray(h * HEAD_WIDTH, (h + 1) * HEAD_WIDTH);

function normScene(o, second = false) {
  const { layer: a, step: s, norms, layerIndex } = o;
  const input = second ? a.residual : a.input;
  const norm = second ? a.rms2 : a.rms1;
  const weight = norms.blocks[layerIndex][second ? 'rms2' : 'rms1'];
  const content = [vec(second ? '第 7 页残差结果 R' : '本层输入 X', input)];
  const notes = [
    note('先接住这个位置的 896 维向量。', 'RMSNorm 按每个位置分别计算。这里不会减均值，也没有平移参数。'),
    note(`将每个分量平方后求平均，得到 ${n(norm.meanSquare)}；均方根为 ${n(norm.rms)}。`, '平方让正负分量都贡献大小；均方根概括整条向量的典型尺度。', 'm = Σ x[d]² / 896；RMS = √m'),
    note(`每个分量都除以 ${n(norm.divisor)}。`, '同一向量共用一个除数，因此分量间的比例不变。ε = 0.000001 避免除零。', 'z[d] = x[d] / √(m + ε)'),
    note(`将缩放结果逐项乘以本层${second ? '第二' : '第一'}套学习权重 γ。`, second ? '这套参数独立于注意力前的 RMSNorm；输入已包含注意力带来的更新。' : '模型学到各分量应保留的尺度，结果送入 Q/K/V 投影。', 'y[d] = z[d] × γ[d]'),
  ];
  if (s === 1) content.push(pairs('放大前 4 项；均方使用全部 896 项', ['d', 'x[d]', 'x[d]²'], four(d => [d, n(input[d]), n(input[d] ** 2)])), line(box('全部平方取平均', n(norm.meanSquare)), box('开平方', n(norm.rms))));
  if (s >= 2) content.push(pairs('同一个除数作用于每项', ['x[d]', '÷ √(m+ε)', 'z[d]'], four(d => [n(input[d]), n(norm.divisor), n(norm.normalized[d])])));
  if (s >= 3) content.push(pairs('逐项相乘', ['z[d]', 'γ[d]', 'y[d]'], four(d => [n(norm.normalized[d]), n(weight[d]), n(norm.out[d])])), result(`${WIDTH} 维归一化向量，交给${second ? '第 9 页 SwiGLU' : '第 4 页 Q / K / V 投影'}。`));
  return [content.join(''), notes[s]];
}

function projection(o) {
  const { layer: a, step: s, head: h, row: i } = o;
  const kv = Math.floor(h / 7), component = o.outputComponent ?? 0, inspection = o.weightInspection;
  const current = inspection?.layer === o.layerIndex && inspection?.head === h && inspection?.component === component;
  const example = current ? { weights: Array.from(inspection.projections.Q.weights.slice(0, 4)), bias: inspection.projections.Q.bias } : component === 0 ? o.norms.blocks[o.layerIndex].projections.Q[h] : null;
  const x = a.rms1.out, terms = example?.weights.map((w, d) => w * x[d]) ?? [];
  const partial = terms.reduce((sum, v) => sum + v, 0), output = a.qRaw[h * 64 + component];
  const notes = [
    note('保留上一页的向量，先只追踪 Q 的一个输出分量。', '投影用模型训练得到的权重，对输入重新做加权组合。每个输出分量使用自己的一组权重。'),
    note('前 4 个输入分量分别乘以对应权重，乘积沿连线进入下方。', '这里放大 4 项；真实的一个 Q 分量需要全部 896 项。权重已经训练好，演示时不会再训练。', '乘积[d] = 输入[d] × 权重[d]'),
    note(`把全部乘积相加，再加偏置，得到 Q 的分量 ${h * 64 + component}：${n(output)}。`, '可见 4 项只贡献一部分，另外 892 项也参与同一次求和。完整输出来自实际模型计算。', 'Q₀[r] = Σ x[d]Wq[r,d] + bq[r]'),
    note('把这一分量放回 Q；同一输入也分别进入 K、V 的投影。', 'Q 和 K 共同决定匹配分数；V 提供后续真正被加权汇总的数据。它们都由同一输入计算，权重各不相同。'),
    note(`Q 按顺序分为 14 组，K、V 各分为 2 组，每组 64 维。当前 Q 头 ${h + 1} 连接 KV 头 ${kv + 1}。`, '拆头是分组，数值不变。7 个 Q 头共享一组 K、V，称为分组查询注意力（GQA）。'),
    note(`位置 ${i} 决定旋转角度；把 Q、K 的第 0、32 分量看成平面上的一对坐标。`, 'RoPE 旋转位置编码让之后的匹配分数受到相对位置影响。实际有 32 对坐标，各用自己的角度；V 不旋转。'),
    note('当前头的 Q、K、V 已准备好，下一页只先使用 Q、K。', '先算出从各位置汇总多少，再让 V 参与汇总。'),
  ];
  const content = [purpose('同一个输入，怎样变成用来打分的 Q、K 和用来汇总的 V？'), vec('上页 RMSNorm 1 输出', x)];
  if (!example && s <= 2) return [content.join('') + hint(`已选 Q 头 ${h + 1} 的分量 ${component}，实际投影值 ${n(output)}。请在公式检视区读取这一分量的完整权重行，再展开乘加过程。`), notes[s]];
  if (s <= 2) {
    content.push(`<div class="projection-work"><div class="operation-grid">${four(d => `<div class="operation-column">${station(`x-${d}`, `输入 ${d}`, n(x[d]), 'identity')}<span class="operator">×</span>${station(`w-${d}`, `学习权重 ${d}`, n(example.weights[d]))}<span class="operator">↓</span>${station(`product-${d}`, '乘积', s >= 1 ? n(terms[d]) : '等待相乘')}</div>`).join('')}</div><div class="sum-wire">↓ 四项汇合；其余 892 项也在这里参与</div>${station('projection-sum', `Q 头 ${h + 1} 的分量 ${component}`, s >= 2 ? n(output) : '等待完整求和与加偏置', s >= 2 ? 'arrived' : '')}</div>`);
    if (s === 1) content.push(four(d => transfer(`x-${d}`, `product-${d}`, n(x[d]))).join(''));
    if (s === 2) content.push(four(d => transfer(`product-${d}`, 'projection-sum', n(terms[d]))).join(''), hint(`前四项和 ${n(partial)}；偏置 ${n(example.bias)}。其余项与舍入的合计差额 ${n(output - partial - example.bias)}。`));
    content.push(exact('本次投影的真实局部数据', { input: arr(x.slice(0, 4)), weights: example.weights, products: terms, bias: example.bias, partial, output }));
  }
  if (s >= 3) content.push(`<div class="qkv-branches">${[['Q', a.qRaw, 'q-color', '用于查询打分'], ['K', a.kRaw, 'k-color', '与 Q 配对打分'], ['V', a.v, 'v-color', '等待权重后汇总']].map(([name, v, color, role]) => `<div class="${color}">${station(`projection-${name}`, `${name} · ${v.length} 维`, n(v[(name === 'Q' ? h : kv) * 64]))}<small>${role}</small></div>`).join('')}</div>`);
  if (s >= 4) content.push(`<div class="gqa-groups">${[0, 1].map(group => `<div><div class="calc-heads">${Array.from({ length: 7 }, (_, j) => { const head = group * 7 + j; return `<span class="${head === h ? 'active' : ''}">Q${head + 1}<small>64 维</small></span>`; }).join('')}</div><p>↓ 共用 K${group + 1}、V${group + 1} · 各 64 维</p></div>`).join('')}</div>`);
  if (s >= 5) {
    const rotate = (name, raw, out, offset) => {
      const r0 = raw[offset], r1 = raw[offset + 32], v0 = out[offset], v1 = out[offset + 32];
      const scale = 36 / (Math.hypot(r0, r1) || 1);
      return `<div class="rope-pair"><small>${name} · 位置 ${i} · 第 0 对</small><svg viewBox="0 0 120 110" role="img" aria-label="${name} 两个分量按位置旋转"><path d="M10 55H110M60 5V105" stroke="#d5d1e3"/><line x1="60" y1="55" x2="${60 + r0 * scale}" y2="${55 - r1 * scale}" stroke="#aaa" stroke-dasharray="3 3"/><g style="transform-origin:60px 55px;--rope-angle:${i % (2 * Math.PI)}rad"><line x1="60" y1="55" x2="${60 + r0 * scale}" y2="${55 - r1 * scale}" stroke="#7658c4" stroke-width="3" class="rope-turn"/></g></svg><span>(${n(r0)}, ${n(r1)}) → (${n(v0)}, ${n(v1)})</span></div>`;
    };
    content.push(`<div class="rope-pairs">${rotate('Q', a.qRaw, a.q, h * 64)}${rotate('K', a.kRaw, a.k, kv * 64)}</div>`, hint('虚线是旋转前，实线是旋转后；仅放大第 0、32 分量，V 保持不动。'));
  }
  if (s === 6) content.push(result(`Q 头 ${h + 1} → 与各位置 KV 头 ${kv + 1} 的 K 打分；V 保留到第 6 页。`));
  return [content.join(''), notes[s]];
}

function attentionData(o) {
  const { layer: a, trace, row: i, head: h } = o;
  const kv = Math.floor(h / 7), offset = kv * 64;
  const q = headPart(a.q, h);
  const scores = trace.layers[o.layerIndex].k.map(k => arr(q).reduce((sum, v, d) => sum + v * k[offset + d], 0));
  const allowed = scores.slice(0, i + 1).map(v => Math.fround(v / 8));
  const max = Math.max(...allowed);
  const exp = scores.map((v, j) => j > i ? 0 : Math.exp(allowed[j] - max));
  const sum = exp.reduce((total, v) => total + v, 0);
  const weights = a.weights[h];
  // Keep every position in the computation. Only the diagram is abbreviated.
  const positions = [...new Set([0, Math.max(0, i - 1), i, Math.min(trace.ids.length - 1, i + 1)])].sort((a, b) => a - b);
  return { kv, offset, q, scores, max, exp, sum, weights, positions };
}

function scoresScene(o) {
  const { layer: a, trace, step: s, row: i, tokenName } = o;
  const d = attentionData(o), before = Math.max(0, i - 1), future = Math.min(trace.ids.length - 1, i + 1);
  const active = s === 2 ? before : s === 3 ? i : s === 4 ? future : -1;
  const notes = [
    note('保留上页同一个 Q；下方各位置保留自己的 K 和 V。', '这页决定从哪些位置汇总多少信息。先由 Q 和 K 计算分数，V 暂时等待。'),
    note(`Q 固定在位置 ${i}，其他位置分别提供 KV 头 ${d.kv + 1} 的 K。`, '一次配对比较两条 64 维向量：对应分量相乘，再把乘积相加。'),
    note(`Q 先与位置 ${before} 的 K 配对，得到 ${n(d.scores[before])}。`, '这里的点积是匹配分数，尚未变成权重，也不是词语重要性的通用判断。'),
    note(`Q 不动，换成当前位置 ${i} 的 K，得到 ${n(d.scores[i])}。`, '当前位置也允许读取自己的信息，所以自己同样参与打分。'),
    note(future > i ? `再看右侧位置 ${future} 的对照分数：${n(d.scores[future])}。` : '当前已是末尾，没有未来位置。', '未来分数仅用来解释遮罩，不能进入实际聚合。序列末尾没有未来项时，跳过这个对照。'),
    note('同一排点积分数原地除以 8。', '每个头有 64 维。除以 √64 能控制分数尺度，避免 Softmax 过于集中；不改变分数排序。'),
    note('当前位置右侧盖上遮罩，分数变成 −∞；自己和左侧仍保留。', '生成下一个 token 时不能提前读取未来。下一页 Softmax 会把这些被遮住的位置变成 0 权重。'),
  ];
  const content = [purpose('当前这个位置可以从哪里读取信息？先用 Q、K 打分。'), station('query', `固定 Q · ${tokenName(i)} · 头 ${o.head + 1}`, '64 维查询向量', 'q-color')];
  content.push(`<div class="attention-lanes">${d.positions.map(j => {
    const scored = s >= 5 || (s >= 2 && j === before) || (s >= 3 && j === i) || (s >= 4 && j === future);
    return `<div class="attention-lane ${j === active ? 'working' : ''} ${s >= 6 && j > i ? 'masked-lane' : ''}"><div class="lane-origin">${tokenName(j)}<small>位置 ${j}${j === i ? ' · 当前' : j > i ? ' · 未来' : ' · 在前'}</small></div>${station(`key-${j}`, `K · 头 ${d.kv + 1}`, '64 维', 'k-color')}<span class="operation-wire">→</span>${station(`score-${j}`, s >= 5 ? '÷ 8 后的分数' : '匹配分数', s >= 6 && j > i ? '−∞' : scored ? n(d.scores[j] / (s >= 5 ? 8 : 1)) : '等待配对')}${station(`waiting-v-${j}`, 'V 暂存', '下一页使用', 'v-color')}${s >= 6 && j > i ? '<span class="mask-cover">未来位置 · 禁止读取</span>' : ''}</div>`;
  }).join('')}</div>`);
  if (active >= 0 && (s !== 4 || future > i)) {
    content.push(transfer('query', `key-${active}`, 'Q'), pairs('放大这一次配对：4 项示意，完整点积使用 64 项', ['Q[d]', 'K[d]', '乘积'], four(k => [n(d.q[k]), n(trace.layers[o.layerIndex].k[active][d.offset + k]), n(d.q[k] * trace.layers[o.layerIndex].k[active][d.offset + k])])));
  }
  content.push(hint(`图中省略了部分位置；实际逐一计算全部 ${trace.ids.length} 个位置，遮罩后保留前 ${i + 1} 个位置。`));
  if (s === 6) content.push(result(`这同一排分数交给第 6 页；未来位置将获得 0 权重。${i === trace.ids.length - 1 ? '当前是序列末尾，无未来项可遮罩。' : ''}`));
  return [content.join(''), notes[s]];
}

function aggregate(o) {
  const { layer: a, step: s, row: i, tokenName } = o;
  const d = attentionData(o), visibleMass = d.positions.reduce((sum, j) => sum + (d.weights[j] ?? 0), 0);
  const notes = [
    note('接住上一页同一行分数；未来位置仍被遮住。', '下一步把分数变成非负权重，才能按比例汇总各位置的 V。'),
    note('每个分数先减去有效位置的最大值，再取指数。', '指数把有效分数变成正数，−∞ 的指数为 0。减最大值只为数值稳定，不改变最终权重。', 'e[j] = exp(s[j] − max(s))'),
    note(`每个指数值除以全部有效位置的指数总和 ${n(d.sum)}，得到权重。`, '这叫 Softmax。完整一行权重总和为 1；被遮住的位置为 0，后续不会贡献内容。', 'A[j] = e[j] / Σ e[k]'),
    note('K 已完成打分任务。现在各位置拿出自己的 V，每个分量都乘以该位置权重。', '权重决定 V 对结果的贡献比例。下方只放大分量 0，其余 63 个分量执行相同操作。', '贡献[j,d] = A[j] × V[j,d]'),
    note('所有允许位置的贡献汇入当前头，组成新的 64 维向量。', '注意力输出是 V 的加权和，不是把权重最大的那个 token 直接复制过来。其他查询头独立执行同样的操作。', 'H[d] = Σ A[j] × V[j,d]'),
  ];
  const content = [purpose('把匹配分数变成汇总比例，再真正取出各位置的内容。')];
  content.push(`<div class="attention-lanes">${d.positions.map(j => {
    const v = o.trace.layers[o.layerIndex].v[j][d.offset], weight = d.weights[j] ?? 0;
    return `<div class="attention-lane ${j > i ? 'masked-lane' : ''}"><div class="lane-origin">${tokenName(j)}<small>位置 ${j}</small></div>${station(`score-${j}`, s === 0 ? '上页分数' : s === 1 ? '取指数' : 'Softmax 权重', s === 0 ? j > i ? '−∞' : n(d.scores[j] / 8) : s === 1 ? n(d.exp[j]) : percent(weight), 'k-color')}${s >= 2 ? `<div class="linear-prob"><i style="width:${weight * 100}%"></i><small>0 → 100%</small></div>` : ''}${s >= 3 ? `${station(`value-${j}`, 'V 分量 0', n(v), 'v-color')}<span class="operator">×</span>${station(`contribution-${j}`, '加权贡献', n(weight * v))}${s === 3 && weight > 0 ? transfer(`value-${j}`, `contribution-${j}`, n(v)) : ''}` : ''}</div>`;
  }).join('')}</div>`);
  if (s >= 2) content.push(hint(`完整一行共 ${i + 1} 个有效位置，权重和为 ${n(arr(d.weights).reduce((a, b) => a + b, 0))}。未展开位置占 ${percent(Math.max(0, 1 - visibleMass))}；上方条长按真实权重线性显示。`));
  if (s >= 4) {
    content.push(station('head-sum', `全部 ${i + 1} 个位置汇合 · 当前头分量 0`, n(a.mixed[o.head * 64]), 'arrived'), ...d.positions.filter(j => j <= i).map(j => transfer(`contribution-${j}`, 'head-sum', n(d.weights[j] * o.trace.layers[o.layerIndex].v[j][d.offset]))), vec(`同一头的完整输出`, headPart(a.mixed, o.head)), result(`头 ${o.head + 1} 的 64 维结果 → 第 7 页，与其他 13 个头的结果拼接。`));
  }
  return [content.join(''), notes[s]];
}

function combine(o) {
  const { layer: a, step: s } = o;
  const content = [purpose('把各头的更新合起来，再加回一直保留的原表示。'), residualPath(a.input, a.projected, a.residual, s >= 3, '注意力前', s >= 2), `<div class="calc-heads">${Array.from({ length: HEADS }, (_, j) => `<span data-node="head-output-${j}" class="${j === o.head ? 'active' : ''}">头 ${j + 1}<small>${n(a.mixed[j * 64])} …<br>64 维</small></span>`).join('')}</div>`];
  const notes = [
    note('同一 token 的 14 条头输出已经到齐。', '每个头提供 64 个分量。此处的残差旁路一直保留本层进入注意力前的原始输入 X。'),
    note('头 1 至头 14 按顺序接成一条 896 维向量。', '拼接保留每个头的全部分量；这里还没有相加或平均。', 'H = concat(H₁,…,H₁₄)'),
    note('拼接向量经过学习得到的输出投影，得到 896 维更新 O。', '输出投影混合各头的信息，将其转回残差流使用的表示。', 'O = Wo·H'),
    note('旁路线绕过归一化和整个注意力计算，将本层原始输入 X 加回来。', '逐项相加使本层在原表示上增加更新。加回来的是 RMSNorm 1 之前的 X。', 'R[d] = X[d] + O[d]'),
  ];
  if (s >= 1) content.push(station('concat-heads', '14 × 64 维 · 按顺序接起来，不相加', '896 维'), vec('拼接 H', a.mixed));
  if (s === 1) content.push(...Array.from({ length: HEADS }, (_, j) => transfer(`head-output-${j}`, 'concat-heads', `头 ${j + 1} · 64 维`)));
  if (s >= 2) content.push(line(box('Wo · 896 → 896', '学习到的输出投影'), vec('注意力更新 O', a.projected)));
  if (s >= 3) content.push(`<div class="calc-residual reveal">${pairs('同一分量对齐后相加', ['X[d]', '+ O[d]', '= R[d]'], four(d => [n(a.input[d]), n(a.projected[d]), n(a.residual[d])]))}</div>`, result('896 维残差结果 R → 第 8 页第二次 RMSNorm。'));
  return [content.join(''), notes[s]];
}

function feedForward(o) {
  const { layer: a, step: s, layerIndex } = o;
  const content = [purpose('各位置分别加工表示，再把更新加回原表示。'), residualPath(a.residual, a.compressed, a.output, s === 5, '第 7 页', s >= 4), vec('第 8 页 RMSNorm 2 输出', a.rms2.out)];
  const notes = [
    note('接住当前 token 第二次归一化后的向量。', 'SwiGLU 是带门控的前馈网络：一条路径提供内容，另一条路径调节各分量的通过量。各位置分别使用同一套权重计算。'),
    note('896 维输入同时进入 gate 和 up 两个投影，各扩展为 4864 维。', '两个投影有独立的学习权重，输出分量一一配对。', 'g = Wgate·y；u = Wup·y'),
    note('gate 的每个分量经过 SiLU；up 路径暂存。', 'SiLU 是平滑的非线性函数。负数也可能输出小负值，门控不是简单的开或关。', 'SiLU(g) = g / (1 + exp(−g))'),
    note('激活后的 gate 与 up 对应分量相乘，得到 4864 维门控结果。', '这一步是逐项乘法，不是向量点积；两个路径共同决定哪些特征被增强或削弱。', 'h[d] = SiLU(g[d]) × u[d]'),
    note('down 投影将 4864 维门控结果变回 896 维更新。', '维度恢复后，才能与这一层前馈前保留的残差向量 R 相加。', 'D = Wdown·h'),
    note(`加回第 7 页的 R，得到第 ${layerIndex + 1} 层输出。`, layerIndex < LAYERS - 1 ? `它将成为第 ${layerIndex + 2} 层的输入，继续重复注意力、前馈和两次残差。各层权重不同。` : '这是第 24 层输出，下一页进入最终 RMSNorm 和词表打分。', 'Y[d] = R[d] + D[d]'),
  ];
  content.push(`<div class="ff-network">${station('ff-input', '本位置输入 · 896 维', n(a.rms2.out[0]), 'identity')}<div class="qkv-branches">${station('ff-gate', 'gate 投影 · 4864 维', s >= 1 ? n(a.gate[0]) : '等待投影')}${station('ff-up', 'up 投影 · 4864 维', s >= 1 ? n(a.up[0]) : '等待投影')}</div>${s >= 2 ? station('ff-silu', 'gate 分量 0 经 SiLU', n(a.gate[0] / (1 + Math.exp(-a.gate[0])))) : ''}${s >= 3 ? station('ff-product', '与 up 对应分量相乘 · 4864 维', n(a.activated[0]), 'arrived') : ''}${s >= 4 ? station('ff-down', 'down 投影 · 恢复 896 维', n(a.compressed[0]), 'arrived') : ''}</div>`);
  if (s === 1) content.push(transfer('ff-input', 'ff-gate', '896 维输入'), transfer('ff-input', 'ff-up', '同一输入'));
  if (s === 2) content.push(transfer('ff-gate', 'ff-silu', n(a.gate[0])));
  if (s === 3) content.push(transfer('ff-silu', 'ff-product', n(a.gate[0] / (1 + Math.exp(-a.gate[0])))), transfer('ff-up', 'ff-product', n(a.up[0])));
  if (s === 4) content.push(transfer('ff-product', 'ff-down', '完整 4864 维'));
  content.push(hint('各站点放大分量 0。投影使用完整输入；逐项门控才是同编号分量相乘。各位置独立计算，使用同一层的同一套参数。'));
  if (s === 5) content.push(`<div class="layer-stack">${Array.from({ length: 24 }, (_, j) => `<span class="${j === layerIndex ? 'active' : ''}">${j + 1}</span>`).join('')}</div><div class="calc-residual">${pairs('残差相加', ['R[d]', '+ D[d]', '= Y[d]'], four(d => [n(a.residual[d]), n(a.compressed[d]), n(a.output[d])]))}</div>`, result(layerIndex < 23 ? `第 ${layerIndex + 1} 层的 Y → 第 ${layerIndex + 2} 层输入。后续层结构相同、参数不同。导览将直接查看第 24 层的真实结果；探索模式可逐层继续。<button type="button" class="tiny-button" data-final-layer>查看第 24 层</button>` : '第 24 层输出 → 第 10 页最终归一化与打分。'));
  return [content.join(''), notes[s]];
}

function finalScores(o) {
  const { trace, step: s, rows, tokenName } = o;
  const last = trace.ids.length - 1, row = rows[last];
  const content = [purpose('把上下文末尾的表示变成“下一个 token 可以是谁”的分数。'), vec(`第 24 层输出 · 最后位置 ${last}`, row.layers[23].output)];
  const notes = [
    note(`这里接住第 24 层的输出。预测下一 token 使用最后位置 ${last} 的表示。`, '该位置已通过 24 层因果注意力汇总它能访问的上下文。第一轮最后位置属于 assistant 模板，后续轮次则是刚生成的 token。'),
    note('每个位置用独立于各层的最终 RMSNorm 参数归一化，下方放大最后位置。', '仍然是求均方、统一缩放、乘学习权重；使用最终参数 γfinal。', 'h = γfinal ⊙ Y / √(mean(Y²) + ε)'),
    note(`从序列中取出最后位置 ${last}（${tokenName(last)}）的 h。`, '语言模型在此位置的输出用来预测它之后的一个 token；不会平均所有位置的向量。'),
    note('用 h 与候选 token 的词向量逐项相乘、求和，得到候选分数。', '输出投影与输入词嵌入共享权重。下表仅展示前 4 项贡献，右侧 logit 使用全部 896 项。', 'logit[t] = Σ h[d] × E[t,d]'),
    note('同样的点积扩展到词表所有行，得到一整条 logits。', 'logit 是尚未转成概率的分数，可以为负，也不要求总和为 1。当前模型有 151936 行输出，其中 151665 个 token 可解码；填充行在采样前排除。'),
  ];
  if (s >= 1) content.push(line(box('最终归一化', `均方 ${n(row.final.meanSquare)}<br>除数 ${n(row.final.divisor)}`), vec('最终 RMSNorm 输出 h', row.final.out)));
  if (s >= 2) content.push(station('last-h', `取末尾 ${tokenName(last)} · h 分量 0`, n(row.final.out[0]), 'identity'));
  if (s >= 3) content.push(`<div class="candidate-projections">${(row.logitExamples ?? []).slice(0, 3).map(({ id, embedding }) => `<div class="attention-lane"><div class="lane-origin">候选 ${o.tokenById(id)} · 词表中的一行</div>${station(`candidate-${id}`, '词向量分量 0', n(embedding[0]))}<span class="operator">× h[0] →</span>${station(`candidate-product-${id}`, '第 0 项贡献', n(row.final.out[0] * embedding[0]))}<span class="operation-wire">全部 896 项相加 →</span>${station(`logit-${id}`, 'logit · 尚非概率', n(trace.logits[id]), 'arrived')}${transfer('last-h', `candidate-product-${id}`, n(row.final.out[0]))}</div>`).join('')}</div>`, hint('画面仅放大分量 0 的乘法；完整 logit 使用 896 项，不能把单项贡献当成最终分数。'));
  if (s === 4) content.push(result('全词表 logits（151936 项）→ 第 11 页温度、概率与采样。'));
  return [content.join(''), notes[s]];
}

// Bound the large candidate table to the last viewed round.
let rankCache;
export function rankedFor(logits, config) {
  const key = JSON.stringify([config.temperature,config.method,config.k,config.p]);
  if (rankCache?.logits === logits && rankCache.key === key) return rankCache.rows;
  const rows = distribution(logits, config);
  rankCache = { logits, key, rows };
  return rows;
}

function sampling(o) {
  const { round, step: s, tokenById, roundIndex } = o;
  const ranked = rankedFor(o.trace.logits, round.config);
  const random = round.random ?? randomAt(round.config.seed, roundIndex);
  const picked = round.chosen ?? choose(ranked, random), chosen = ranked.find(r => r.id === picked);
  const kept = ranked.filter(r => r.keep), mass = kept.reduce((sum, r) => sum + r.prob, 0);
  const shown = ranked.slice(0, 5);
  if (!shown.includes(chosen)) shown.push(chosen);
  const strategy = { greedy: '贪心：保留最高分', sample: '完整有效词表采样', 'top-k': `Top-k：保留前 ${round.config.k} 个`, 'top-p': `Top-p：累计概率达到 ${round.config.p} 的最小候选前缀`, 'top-k-p': `先 Top-k=${round.config.k}，再在保留集合归一化后取 Top-p=${round.config.p}` }[round.config.method];
  const content = [pairs('从上页 logits 开始；主图放大少量候选', ['候选', 'logit', ...(s >= 1 ? ['÷ T'] : []), ...(s >= 2 ? ['概率'] : []), ...(s >= 3 ? ['筛选后'] : [])], shown.map(r => [tokenById(r.id), n(r.logit), ...(s >= 1 ? [n(r.scaled)] : []), ...(s >= 2 ? [percent(r.prob)] : []), ...(s >= 3 ? [r.keep ? percent(r.filtered) : '排除'] : [])]))];
  const notes = [
    note('接住最后位置预测出的全词表 logits。', '右侧采样设置决定本轮的温度、筛选方式与随机种子。回放已生成轮次时，使用该轮保存的设置。'),
    note(`所有可解码 token 的 logit 都除以温度 T = ${round.config.temperature}。`, '较低温度通常使概率更集中，较高温度使其更分散。排序不变，概率差距会改变。', 'z[t] = logit[t] / T'),
    note('对整个有效词表做 Softmax；图中只是局部候选。', '减去最大值、取指数，再除以所有有效 token 的指数之和。不能只用画面上的几个候选作为分母。', 'p[t] = exp(z[t] − max(z)) / Σ exp(z[k] − max(z))'),
    note(`${strategy}。本轮保留 ${kept.length} 个候选，原始概率质量为 ${percent(mass)}。`, '筛选后，将保留项的概率除以保留概率总和。这样保留范围内的概率重新加到 1；被排除项变成 0。', 'p′[t] = 保留 ? p[t] / 保留质量 : 0'),
    note(`本轮${round.chosen === undefined ? '待写入' : '已选中'} token：${tokenById(picked)}。`, round.config.method === 'greedy' ? '贪心直接选择最高分，不进行随机抽取。' : `固定种子得到 u = ${n(random)}，它落在哪个累积概率区间，就选择那个 token。候选范围与最终选择用不同样式标出。`),
  ];
  if (s >= 2) content.push(`<div class="calc-prob-bars">${shown.map(r => `<div class="${s >= 3 && !r.keep ? 'excluded' : ''} ${s === 4 && r.id === picked ? 'picked' : ''}"><span>${tokenById(r.id)}${s === 4 && r.id === picked ? ' · 最终选中' : s >= 3 && r.keep ? ' · 保留' : ''}</span><i style="--weight:${(s >= 3 ? r.filtered : r.prob) * 100}%"></i><b>${percent(s >= 3 ? r.filtered : r.prob)}</b></div>`).join('')}</div>`, hint('条长按真实概率线性显示；整条宽度代表 100%，未显示候选同样参与计算。'));
  if (s === 4) {
    const high = ranked.slice(0, ranked.indexOf(chosen) + 1).reduce((sum, r) => sum + r.filtered, 0);
    if (round.config.method !== 'greedy') {
      const low = high - chosen.filtered;
      content.push(`<div class="sampling-ruler"><small>按筛选后概率划分的 0–1 区间；标记落在哪里，就选中谁</small><div class="probability-ruler"><i style="left:${low * 100}%;width:${chosen.filtered * 100}%" title="选中 token 的区间"></i><b style="left:${random * 100}%">▼</b></div><div class="ruler-labels"><span>0</span><span>u = ${n(random)}</span><span>1</span></div></div>`);
    }
    content.push(box('最终选择', `${tokenById(picked)} · ID ${picked}${round.config.method === 'greedy' ? '' : `<br>u=${n(random)} ∈ [${n(high - chosen.filtered)}, ${n(high)})`}`, 'picked'), result(`一个 Token ID ${picked} → 第 12 页拼接与循环。${round.chosen === undefined ? '下一页在「拼接与解码」时将它写入序列。' : '回放此轮已保存的选择。'}`));
  }
  return [content.join(''), notes[s]];
}

function sequence(o) {
  const { round, step: s, tokenById, trace, promptLength, decode, roundIndex } = o;
  const ranked = rankedFor(trace.logits, round.config);
  const picked = round.chosen ?? choose(ranked, randomAt(round.config.seed, roundIndex));
  const stopped = picked === EOS || picked === END_OF_TEXT;
  const limit = roundIndex + 1 >= MAX_NEW;
  const existing = trace.ids.slice(promptLength);
  const before = decode(existing, true), after = stopped ? before : decode([...existing, picked], true);
  const content = [box(`第 ${roundIndex + 1} 轮输入上下文 · ${trace.ids.length} 个 token`, `问题：你叫什么名字<br>已生成回答：${o.escape(before) || '（空）'}`)];
  const notes = [
    note('这里接住上一页选择的一个 token，先保留原上下文。', '生成以 token 为单位；一个 token 未必对应一个汉字，必须按字节序列连续解码。'),
    note(`选中的 token 是 ${tokenById(picked)}，ID ${picked}。`, '候选范围可能有许多 token，但这一轮只追加其中一个。'),
    note(stopped ? '收到结束标记，回答文本不再追加可见字符。' : `将 ID ${picked} 追加到位置 ${trace.ids.length}，并重新解码回答文本。`, '解码整段 token 序列才能正确处理跨 token 的 UTF-8 字节；流式解码会暂存未完整的字符。'),
    note(stopped ? '本轮遇到结束标记，停止生成。' : limit ? `已达到 ${MAX_NEW} 个新 token 的上限，停止生成。` : '本轮未遇到结束标记，也未达到上限，可以继续。', '停止判断基于选中的 token 和生成长度；结束标记不显示成回答正文。'),
    note(stopped || limit ? '生成流程到此结束，可以选择之前的轮次回看。' : '新 token 成为上下文末尾，下一轮用它的输出预测再下一个 token。', '项目使用 KV 缓存保存旧位置的 K/V；新增位置经过 24 层计算时读取这些缓存，无需重新计算旧位置。'),
  ];
  if (s >= 1) content.push(station('selected-token', '上一页只选中这一个', `${tokenById(picked)} · ID ${picked}`, 'picked'));
  if (s >= 2) content.push(line(box('原上下文', `${trace.ids.length} 个 token，包含模板、问题与已有回答`), station('appended-token', `新位置 ${trace.ids.length}`, tokenById(picked), 'identity')), transfer('selected-token', 'appended-token', '选中 token'), box('更新后的回答文本', o.escape(after) || (stopped ? '（空回答）' : '（等待完整字符）')));
  if (s >= 3) content.push(box('停止条件', stopped ? '遇到结束 token → 停止' : limit ? `${MAX_NEW} 个新 token → 停止` : `已生成 ${roundIndex + 1} / ${MAX_NEW} 个 token → 继续`));
  if (s === 4) content.push(result(stopped || limit ? '本轮回答已结束。' : `下一轮完整上下文有 ${trace.ids.length + 1} 个 token。点击下方「开始下一轮」跟踪新增位置 ${trace.ids.length}。`));
  return [content.join(''), notes[s]];
}

export function renderComputation(o) {
  const names = COMPUTATION_STEPS[o.stage];
  const controls = `<div class="substep-stepper" role="group" aria-label="计算子步骤"><button type="button" data-lesson-step="0"${o.step === 0 ? ' aria-current="step"' : ''}>输入</button>${names.map((name, i) => `<button type="button" data-lesson-step="${i + 1}"${o.step === i + 1 ? ' aria-current="step"' : ''}${i + 1 > o.step + 1 ? ' disabled' : ''}><span>${i + 1}</span>${name}</button>`).join('')}</div>`;
  const scene = { 2: () => normScene(o), 3: () => projection(o), 4: () => scoresScene(o), 5: () => aggregate(o), 6: () => combine(o), 7: () => normScene(o, true), 8: () => feedForward(o), 9: () => finalScores(o), 10: () => sampling(o), 11: () => sequence(o) };
  const [visual, explanation] = scene[o.stage]();
  const focus = o.stage <= 8 ? o.row : o.trace.ids.length - 1;
  return `${controls}<div class="calc-tracking"><span class="identity-chip" data-focus="${focus}">${o.tokenName(focus)}</span><span>第 ${o.roundIndex + 1} 轮${o.stage <= 8 ? ` · 第 ${o.layerIndex + 1} / 24 层${o.stage >= 3 && o.stage <= 6 ? ` · 查询头 ${o.head + 1} / 14` : ''}` : ' · 用末尾位置预测下一 token'}</span></div><div class="substep-body"><div class="substep-anim subscene" id="lesson-scene" data-stage="${o.stage}" data-step="${o.step}">${visual}</div><aside class="substep-explain" aria-live="polite">${explanation}<p class="reading-guide">看懂眼前变化后再点下一步。主图数值显示约 3 位有效数字，完整精度见展开详情。</p></aside></div>`;
}
