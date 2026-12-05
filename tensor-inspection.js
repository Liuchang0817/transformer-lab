// Worker-only, bounded read-only access to actual stored weights.
import {matrix, overview} from './tensor-data.js';
const MAX_CELLS = 65536;
const validInteger = (x, min, max) => Number.isInteger(x) && x >= min && x <= max;
export function describeModel(model) {
  const block = model.blocks[0], headDim = model.rope[0].cos.length * 2;
  return {width: model.embedding.columns, vocab: model.embedding.rows, layers: model.blocks.length,
    heads: block.q_proj[0].rows / headDim, kvHeads: block.k_proj[0].rows / headDim, headDim,
    intermediate: block.gate_proj[0].rows,
    tensors: Object.fromEntries(['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'].map(name => [name, [block[name][0].rows, block[name][0].columns]]))};
}
function weightFor(model, name, layer) {
  if (name === 'embedding') return [model.embedding];
  if (!validInteger(layer, 0, model.blocks.length - 1) || !['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'].includes(name)) throw new RangeError('权重名称或层索引无效');
  return model.blocks[layer][name];
}
export function createTensorInspection(model) {
  const cache = new Map();
  return function inspect({name, layer = 0, mode = 'slice', transposed = false, row = 0, col = 0, rows = 8, cols = 8, maxRows = 96, maxCols = 128} = {}) {
    const [w, bias] = weightFor(model, name, layer), shape = transposed ? [w.columns, w.rows] : [w.rows, w.columns];
    const effective = (i, j) => {
      const r = transposed ? j : i, c = transposed ? i : j;
      return Math.fround(w.weight[r * w.columns + c] * w.scale[r]);
    };
    if (mode === 'overview') {
      if (![maxRows,maxCols].every(x => validInteger(x, 1, 256)) || maxRows * maxCols > MAX_CELLS) throw new RangeError('概览尺寸超出上限');
      const key = `${name}:${layer}:${transposed}:${maxRows}:${maxCols}`;
      if (cache.has(key)) return cache.get(key);
      const result = {...overview(matrix({id: name, shape, get: effective}), maxRows, maxCols), name, layer, transposed, storedShape: [w.rows, w.columns], dtype: 'INT8 存储 → 逐行 scale 反量化 Float32'};
      if (cache.size >= 12) cache.delete(cache.keys().next().value);
      cache.set(key, result); return result;
    }
    if (mode !== 'slice' || !validInteger(row,0,shape[0]-1) || !validInteger(col,0,shape[1]-1) || !validInteger(rows,1,shape[0]-row) || !validInteger(cols,1,shape[1]-col) || rows * cols > MAX_CELLS) throw new RangeError('切片索引或数据量超出范围（最多 65536 项）');
    const values = new Float32Array(rows * cols), quantized = new Int8Array(values.length), scales = new Float32Array(values.length);
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
      const r = transposed ? col + j : row + i, c = transposed ? row + i : col + j, p = i * cols + j;
      quantized[p] = w.weight[r * w.columns + c]; scales[p] = w.scale[r]; values[p] = effective(row + i, col + j);
    }
    return {name, layer, transposed, shape, storedShape: [w.rows, w.columns], row, col, rows, cols, values, quantized, scales,
      bias: bias ? Float32Array.from({length: transposed ? cols : rows}, (_, i) => bias[(transposed ? col : row) + i]) : null,
      dtype: 'Float32 有效权重；INT8 与 scale 单独返回'};
  };
}
