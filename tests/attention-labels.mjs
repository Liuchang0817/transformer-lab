import assert from 'node:assert/strict';
import {attentionProjectionText,attentionSemanticText} from '../attention-lesson.js';
const config={heads:14,kvHeads:2,headDim:64,tensors:{q_proj:[896,896],k_proj:[128,896],v_proj:[128,896]}};
const text=attentionProjectionText(config,33,7);
for(const part of ['[T,896]','[T,128]','14 个 Query Heads','2 个 KV Heads','[T,64]','448–511','64–127'])assert.ok(text.includes(part),part);
const different=attentionProjectionText({heads:8,kvHeads:4,headDim:16,tensors:{q_proj:[128,128],k_proj:[64,128],v_proj:[64,128]}},9,6);
assert.ok(different.includes('8 个 Query Heads × 16 维'));assert.ok(different.includes('[T,128]'));assert.ok(different.includes('48–63'));assert.ok(!different.includes('896'));
assert.equal(attentionSemanticText('C[i,j] = Σ A[i,k] × B[k,j]','score'),'Score[i,j] = Σ Q[i,k] × K[j,k]');
assert.equal(attentionSemanticText('A[24,3] × B[3,26] = -0.12345; Σ=9.876','score'),'Q[24,3] × K[26,3] = -0.12345; Σ=9.876');
assert.equal(attentionSemanticText('C[i,j] = Σ A[i,k] × B[k,j]','aggregate'),'O[i,d] = Σ A[i,k] × V[k,d]');
assert.equal(attentionSemanticText('A[24,3] × B[3,9] = -0.12345; Σ=9.876','aggregate'),'A[24,3] × V[3,9] = -0.12345; Σ=9.876');
for(const mode of ['score','aggregate']){
 const once=attentionSemanticText('C[i,j] = A[i,k] × B[k,j]',mode);assert.equal(attentionSemanticText(once,mode),once,'render hooks must be idempotent');
 const before='<td>-0.000345</td><td>0.67891</td><b>9.1234</b>',after=attentionSemanticText(before,mode);assert.equal(after,before,'numeric HTML is byte-identical');
}
assert.equal(attentionSemanticText('X[i,j] + Y[i,j]','residual'),'X[i,j] + Y[i,j]');
assert.equal(attentionSemanticText('SiLU(Gate[i,j]) × Up[i,j]','swiglu'),'SiLU(Gate[i,j]) × Up[i,j]','unrelated operations and actual SiLU semantics stay unchanged');
console.log('PASS: runtime full/head dimensions and GQA column slices, Q[i,k]×K[j,k], A[i,k]×V[k,d], numeric payload unchanged, idempotent labels, no unrelated-stage substitutions.');
