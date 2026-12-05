// Read-only logical matrices. No inference, sampling, or mutable model state.
export const integer = (x, min, max) => Math.max(min, Math.min(max, Math.trunc(Number(x) || 0)));
export function matrix({id, name = id, shape, dtype = 'Float32 激活', get, ...metadata}) {
  if (!Array.isArray(shape) || shape.length !== 2 || !shape.every(n => Number.isInteger(n) && n > 0)) throw new RangeError('矩阵 Shape 必须为两个正整数');
  return Object.freeze({id, name, shape: Object.freeze([...shape]), dtype, get, ...metadata});
}
export function denseMatrix(id, values, shape, {layout = 'row-major', strides, offset = 0, ...options} = {}) {
  const [m, n] = shape, [rs, cs] = strides ?? (layout === 'column-major' ? [1, m] : [n, 1]);
  if (offset < 0 || rs < 0 || cs < 0 || offset + (m - 1) * rs + (n - 1) * cs >= values.length) throw new RangeError('矩阵存储范围不足');
  return matrix({id, shape, ...options, layout, strides: [rs, cs], get: (i, j) => values[offset + i * rs + j * cs]});
}
export function at(a, i, j) {
  if (![i, j].every(Number.isInteger) || i < 0 || j < 0 || i >= a.shape[0] || j >= a.shape[1]) throw new RangeError('矩阵索引超出范围');
  return a.get(i, j);
}
export function transpose(a, id = `${a.id}-T`) {
  return matrix({id, name: `${a.name}ᵀ`, shape: [a.shape[1], a.shape[0]], dtype: a.dtype, source: a, transposed: true, get: (i, j) => at(a, j, i)});
}
export function bounds(a, range = {}) {
  const row = integer(range.row, 0, a.shape[0] - 1), col = integer(range.col, 0, a.shape[1] - 1);
  return {row, col, rows: integer(range.rows ?? 8, 1, a.shape[0] - row), cols: integer(range.cols ?? 8, 1, a.shape[1] - col)};
}
export function sliceMatrix(a, range) {
  const r = bounds(a, range), values = new Float64Array(r.rows * r.cols);
  for (let i = 0; i < r.rows; i++) for (let j = 0; j < r.cols; j++) values[i * r.cols + j] = at(a, r.row + i, r.col + j);
  return {...r, values, shape: [r.rows, r.cols]};
}
export function elementwise(id, a, b, operation) {
  if (a.shape.some((n, i) => n !== b.shape[i])) throw new RangeError('逐元素运算要求相同 Shape');
  return matrix({id, shape: a.shape, dtype: '只读派生 / Float64', get: (i, j) => operation(at(a, i, j), at(b, i, j))});
}
export const addMatrix = (a, b) => elementwise('sum', a, b, (x, y) => x + y);
export const multiplyElements = (a, b) => elementwise('product', a, b, (x, y) => x * y);
export const scaleMatrix = (a, factor) => matrix({id: `${a.id}-scaled`, shape: a.shape, dtype: '只读缩放 / Float64', get: (i, j) => at(a, i, j) * factor});
export const causalMask = a => matrix({id: `${a.id}-mask`, shape: a.shape, dtype: '因果 Mask / Float64', get: (i, j) => j > i ? -Infinity : at(a, i, j)});
export function softmaxRow(values, runtimePrecision = false) {
  let max = -Infinity;
  for (const x of values) max = Math.max(max, x);
  const exp = Float64Array.from(values, x => max === -Infinity ? 0 : Math.exp(x - max));
  let denominator = 0; for (const x of exp) denominator += x;
  const probability = Float64Array.from(exp, x => denominator ? runtimePrecision ? Math.fround(Math.fround(x) / denominator) : x / denominator : 0);
  return {max, exp, denominator, probability};
}
export function softmaxMatrix(a) {
  const cache = new Map();
  return matrix({id: `${a.id}-softmax`, shape: a.shape, dtype: '逐行 Softmax / Float64', get(i, j) {
    if (!cache.has(i)) cache.set(i, softmaxRow(Float64Array.from({length: a.shape[1]}, (_, k) => at(a, i, k))).probability);
    return cache.get(i)[j];
  }});
}
export function dotTrace(a, b, i, j, {bias = 0, actual} = {}) {
  if (a.shape[1] !== b.shape[0]) throw new RangeError('矩阵乘法内维度不一致');
  at(a, i, 0); at(b, 0, j);
  const n = a.shape[1], left = new Float64Array(n), right = new Float64Array(n), products = new Float64Array(n), prefix = new Float64Array(n + 1);
  for (let k = 0; k < n; k++) {
    left[k] = at(a, i, k); right[k] = at(b, k, j);
    products[k] = left[k] * right[k]; prefix[k + 1] = prefix[k] + products[k];
  }
  const result = prefix[n] + bias;
  return {i, j, n, left, right, products, prefix, bias, result, actual, difference: actual === undefined ? undefined : result - actual};
}
// Every original element participates in a bin mean; this is never point sampling.
export function overview(a, maxRows = 96, maxCols = 128) {
  const [m, n] = a.shape, rows = Math.min(m, maxRows), cols = Math.min(n, maxCols);
  const sums = new Float64Array(rows * cols), counts = new Uint32Array(rows * cols), masked = new Uint32Array(rows * cols);
  let min = Infinity, max = -Infinity;
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) {
    const x = a.get(i, j), b = Math.floor(i * rows / m) * cols + Math.floor(j * cols / n);
    if (!Number.isFinite(x)) {masked[b]++; continue;}
    sums[b] += x; counts[b]++; min = Math.min(min, x); max = Math.max(max, x);
  }
  const values = Float32Array.from(sums, (x, i) => counts[i] ? x / counts[i] : -Infinity);
  let extent = 0; for (const x of values) if (Number.isFinite(x)) extent = Math.max(extent, Math.abs(x));
  return {shape: [m, n], rows, cols, values, masked, counts, min, max, extent, aggregation: rows === m && cols === n ? '逐元素' : '全矩阵分块均值（全部元素参与）'};
}
export function gqaHead(head, config) {
  const {heads, kvHeads} = config;
  if (![heads, kvHeads].every(Number.isInteger) || heads < kvHeads || heads % kvHeads || !Number.isInteger(head) || head < 0 || head >= heads) throw new RangeError('GQA 头配置或查询头超出范围');
  return Math.floor(head / (heads / kvHeads));
}
export function attentionMatrices(rows, layer, head, config, length = rows.length) {
  const {headDim} = config, kv = gqaHead(head, config), cache = new Map();
  const Q = matrix({id: 'Q-head', name: `Q${head + 1}`, shape: [length, headDim], get: (i, j) => rows[i].layers[layer].q[head * headDim + j]});
  const K = matrix({id: 'K-head', name: `K${kv + 1}`, shape: [length, headDim], get: (i, j) => rows[i].layers[layer].k[kv * headDim + j]});
  const V = matrix({id: 'V-head', name: `V${kv + 1}`, shape: [length, headDim], get: (i, j) => rows[i].layers[layer].v[kv * headDim + j]});
  const row = i => {
    if (cache.has(i)) return cache.get(i);
    const raw = new Float64Array(length), scaled = new Float32Array(length), masked = new Float64Array(length);
    for (let j = 0; j < length; j++) {
      let sum = 0; for (let d = 0; d < headDim; d++) sum += Q.get(i, d) * K.get(j, d);
      raw[j] = sum; scaled[j] = sum / Math.sqrt(headDim); masked[j] = j > i ? -Infinity : scaled[j];
    }
    const sm = softmaxRow(masked, true), actual = rows[i].layers[layer].weights[head];
    const record = {raw, scaled, masked, ...sm, actual}; cache.set(i, record); return record;
  };
  const scores = key => matrix({id: key, name: ({raw: 'QKᵀ', scaled: 'Score / √d', masked: 'Masked Score', actual: 'Attention Weight'})[key], shape: [length, length], dtype: key === 'actual' ? 'Float32 运行时概率' : '只读复算 / FP32 分数', attention: true, probability: key === 'actual', causal: ['masked', 'actual'].includes(key), get: (i, j) => row(i)[key][j] ?? 0});
  const H = matrix({id: 'H-head', name: `H${head + 1}`, shape: [length, headDim], get: (i, j) => rows[i].layers[layer].mixed[head * headDim + j]});
  return {Q, K, KT: transpose(K), V, H, raw: scores('raw'), scaled: scores('scaled'), masked: scores('masked'), actual: scores('actual'), row, kv};
}
