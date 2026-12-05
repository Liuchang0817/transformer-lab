import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
const messages=[];let resetCount=0;
const model={length:0,rope:[{cos:[1,.5],sin:[0,.8660254]}],norms:{final:[1]},reset(){this.length=0;resetCount++;},forward(id){this.length++;return {id};},logits(row){return [row.id,0];},
  inspectProjection(...ids){return {indices:ids};},inspectEmbedding(id){return {id};},inspectLinear(...ids){return {indices:ids};},inspectCache(...ids){return {indices:ids};},
  cacheSummary(){return {length:this.length,layers:24,kvHeads:2,headDim:64,dtype:'Float32Array',bytes:this.length*24*2*2*64*4};}};
const source=(await readFile(new URL('../qwen2-worker.js',import.meta.url),'utf8')).replace(/^import .*;\r?\n/gm,'');
const self={postMessage(message){messages.push(message);}};
vm.runInNewContext(source,{self,describeModel:()=>({width:896,heads:14,kvHeads:2,headDim:64}),createTensorInspection:()=>query=>({query,shape:[896,896]}),loadQwen2:async progress=>{progress({phase:'ready'});return model;}});
const ask=async(request,action,ids)=>{messages.length=0;await self.onmessage({data:{request,action,ids}});const reply=messages.find(m=>m.request===request);assert.ok(reply);return reply;};
assert.match((await ask(1,'append',[1])).error,/尚未加载/);
assert.ok((await ask(2,'load')).norms);
assert.equal((await ask(2,'load')).tensorConfig.heads,14);
const prefill=await ask(3,'prefill',[1,2,3]);
assert.equal(resetCount,1);assert.equal(prefill.cache.phase,'Prefill');assert.equal(prefill.cache.processed,3);assert.equal(prefill.cache.previousLength,0);assert.equal(prefill.cache.length,3);
assert.equal(messages.filter(m=>m.progress?.phase==='prefill').length,3);
const decode=await ask(4,'append',[4]);assert.equal(decode.cache.phase,'Decode');assert.equal(decode.cache.previousLength,3);assert.equal(decode.cache.length,4);assert.equal(decode.rows.length,1);
for(const [action,key,args] of [['inspectProjection','inspection',[0,7,17]],['inspectEmbedding','embedding',[1]],['inspectLinear','linear',[0,'down_proj',17]],['inspectCache','cacheInspection',[0,1,2]]]){
  assert.ok((await ask(5,action,args))[key]);assert.equal(model.length,4,'inspection is read-only');
}
assert.ok((await ask(5,'inspectTensor',[{name:'q_proj',mode:'overview'}])).tensor);
assert.equal(model.length,4,'new bounded tensor API is read-only');
const rope=(await ask(5,'inspectRope',[0,1])).rope;assert.equal(rope.position,0);assert.equal(rope.pair,1);assert.ok(Math.abs(rope.angle-Math.PI/3)<1e-6);
assert.match((await ask(5,'inspectRope',[512,0])).error,/超出范围/);assert.equal(model.length,4);
assert.match((await ask(6,'bad',[1])).error,/无效/);assert.match((await ask(7,'append',[])).error,/无效/);
await ask(8,'prefill',[2]);assert.equal(model.length,1);assert.equal(resetCount,2);
console.log('PASS: Worker load/prefill/decode/inspection request correlation, progress, cache metadata, read-only inspection and reset protocol.');
