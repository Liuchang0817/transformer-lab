import { loadQwen2 } from './qwen2-runtime.js';
import { describeModel, createTensorInspection } from './tensor-inspection.js';

let model;
let inspectTensor;
self.onmessage = async ({ data: { request, action, ids } }) => {
  try {
    if (action === 'load') {
      model = await loadQwen2(progress => self.postMessage({ progress }));
      inspectTensor = createTensorInspection(model);
      self.postMessage({ request, norms: model.norms, tensorConfig: describeModel(model) });
      return;
    }
    if (!model) throw new Error('Qwen2 权重尚未加载');
    if(action==='inspectRope'){
      const [position,pair]=ids??[],table=model.rope[position];
      if(!Number.isInteger(position)||!Number.isInteger(pair)||!table||pair<0||pair>=table.cos.length)throw new RangeError('RoPE 位置或配对超出范围');
      const cos=table.cos[pair],sin=table.sin[pair],angle=(Math.atan2(sin,cos)+Math.PI*2)%(Math.PI*2);
      self.postMessage({request,rope:{position,pair,cos,sin,angle}});return;
    }
    if (action === 'inspectTensor') {
      self.postMessage({request, tensor: inspectTensor(ids?.[0])});
      return;
    }
    if (action === 'inspectProjection') {
      self.postMessage({ request, inspection: model.inspectProjection(...ids) });
      return;
    }
    if (action === 'inspectEmbedding') {
      self.postMessage({ request, embedding: model.inspectEmbedding(ids[0]) });
      return;
    }
    if (action === 'inspectLinear') {
      self.postMessage({ request, linear: model.inspectLinear(...ids) });
      return;
    }
    if (action === 'inspectCache') {
      self.postMessage({ request, cacheInspection: model.inspectCache(...ids) });
      return;
    }
    if (!['prefill', 'append'].includes(action) || !Array.isArray(ids) || !ids.length) throw new Error('无效的推理请求');
    if (action === 'prefill') model.reset();
    const previousLength = model.length;
    const rows = ids.map((id, index) => {
      const row = model.forward(id);
      if (action === 'prefill') self.postMessage({ progress: { phase: 'prefill', done: index + 1, total: ids.length } });
      return row;
    });
    const logits = model.logits(rows.at(-1));
    self.postMessage({ request, rows, logits, cache: { ...model.cacheSummary(), phase: action === 'prefill' ? 'Prefill' : 'Decode', previousLength, processed: ids.length } });
  } catch (error) {
    self.postMessage({ request, error: error.message });
  }
};
