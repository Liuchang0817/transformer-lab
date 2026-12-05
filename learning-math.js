// Pure mathematics for explicitly labelled teaching experiments.
// No function mutates weights, activations, sampling settings or the KV cache.
export function stableSoftmax(scores) {
  scores = Array.from(scores);
  const max = scores.reduce((m, x) => Math.max(m, x), -Infinity);
  if (max === -Infinity) return scores.map(() => 0);
  const exp = scores.map(x => x === -Infinity ? 0 : Math.exp(x - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  return exp.map(x => x / sum);
}
export const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
export const entropy = p => -p.reduce((sum, x) => sum + (x > 0 ? x * Math.log2(x) : 0), 0);
export const variance = xs => { const mean = xs.reduce((a, b) => a + b, 0) / xs.length; return xs.reduce((s, x) => s + (x - mean) ** 2, 0) / xs.length; };
export function shiftExperiment(scores, shift) {
  const original = stableSoftmax(scores), changed = stableSoftmax(scores.map(x => x + shift));
  return { original, changed, error: Math.max(...original.map((x, i) => Math.abs(x - changed[i]))) };
}
export function attentionExperiment(rows, layerIndex, position, head, settings = {}) {
  const offset = Math.floor(head / 7) * 64, q = Array.from(rows[position].layers[layerIndex].q.slice(head * 64, (head + 1) * 64));
  const component = Math.max(0, Math.min(63, Math.trunc(settings.component ?? 0)));
  q[component] += settings.delta ?? 0;
  const limit = settings.limit ?? position, divisor = settings.scaled === false ? 1 : 8;
  const raw = rows.map(row => dot(q, Array.from(row.layers[layerIndex].k.slice(offset, offset + 64))));
  const scores = raw.map((score, j) => j > limit ? -Infinity : score / divisor);
  const weights = stableSoftmax(scores);
  const output = Array.from({ length: 64 }, (_, d) => weights.reduce((sum, weight, j) => sum + weight * rows[j].layers[layerIndex].v[offset + d], 0));
  return { raw, scores, weights, output, entropy: entropy(weights), limit, component, q };
}
export function scalingExperiment(dimension, count = 384) {
  let seed = 7391;
  const uniform = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return ((seed >>> 0) + 1) / 4294967297; };
  const normal = () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
  const raw = Array.from({ length: count }, () => { let sum = 0; for (let i = 0; i < dimension; i++) sum += normal() * normal(); return sum; });
  const scaled = raw.map(x => x / Math.sqrt(dimension));
  return { dimension, raw, scaled, rawVariance: variance(raw), scaledVariance: variance(scaled) };
}
export function rotatePair(pair, angle) {
  return [pair[0] * Math.cos(angle) - pair[1] * Math.sin(angle), pair[0] * Math.sin(angle) + pair[1] * Math.cos(angle)];
}
export function ropeExperiment(q, k, m, n, pair = 0) {
  const frequency = 1000000 ** (-2 * pair / 64);
  const qr = rotatePair(q, m * frequency), kr = rotatePair(k, n * frequency);
  return { q: qr, k: kr, dot: dot(qr, kr), relativeDot: dot(q, rotatePair(k, (n - m) * frequency)), frequency };
}
export function rmsExperiment(input, gamma, scale, epsilon = 1e-6) {
  input = Array.from(input);
  const normalize = values => { const divisor = Math.sqrt(dot(values, values) / values.length + epsilon); return values.map((x, i) => x / divisor * gamma[i]); };
  const original = normalize(input), changedInput = input.map(x => x * scale), changed = normalize(changedInput);
  return { original, changedInput, changed, error: Math.max(...original.map((x, i) => Math.abs(x - changed[i]))) };
}
export const sigmoid = x => 1 / (1 + Math.exp(-x));
export const silu = x => x * sigmoid(x);
export const siluDerivative = x => sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x));
export const residualExperiment = (input, update, alpha) => input.map((x, i) => x + alpha * update[i]);
const vocabularyRanks = new WeakMap();
export function temperatureExperiment(logits, temperature, vocab = 151665) {
  const valid = Array.from(logits.slice(0, vocab)), probabilities = stableSoftmax(valid.map(x => x / temperature));
  const cached = vocabularyRanks.get(logits);
  let indices = cached?.vocab === vocab ? cached.indices : null;
  if (!indices) { indices = Array.from({ length: vocab }, (_, i) => i).sort((a, b) => logits[b] - logits[a] || a - b).slice(0, 4); vocabularyRanks.set(logits, { vocab, indices }); }
  const top = indices.map(id => ({ id, logit: logits[id], probability: probabilities[id] }));
  return { probabilities, top, other: Math.max(0, 1 - top.reduce((sum, r) => sum + r.probability, 0)), entropy: entropy(probabilities) };
}
