import assert from 'node:assert/strict';
import { cachedResponse, saveResponse, forgetResponse, modelJSON, shardCacheURL, hasCachedQwen2 } from '../model-cache.js';
const memory=new Map();
globalThis.caches={async open(){return {
  async match(url){return memory.get(String(url))?.clone();},
  async put(url,response){memory.set(String(url),response.clone());},
  async delete(url){return memory.delete(String(url));},
};}};
const url=new URL('https://example.test/model.json');let calls=0;
const fetcher=async()=>{calls++;return new Response('{"value":42}');};
assert.deepEqual(await modelJSON(url,fetcher),{value:42});
assert.deepEqual(await modelJSON(url,fetcher),{value:42});assert.equal(calls,1);
await saveResponse(url,new Response('broken JSON'));
assert.deepEqual(await modelJSON(url,fetcher),{value:42});assert.equal(calls,2,'damaged JSON cache is refetched');
await forgetResponse(url);assert.equal(await cachedResponse(url),undefined);
const base=new URL('../qwen2.5/q8-v1/',import.meta.url),manifest={format:'qwen2-row-int8-v1',shards:Array.from({length:25},(_,i)=>({file:`${i}.bin`,sha256:`hash${i}`,bytes:4}))};
await saveResponse(new URL('weights.json',base),Response.json(manifest));
assert.equal(await hasCachedQwen2(),false);
for(const shard of manifest.shards)await saveResponse(shardCacheURL(base,shard),new Response('abcd',{headers:{'content-length':'4'}}));
assert.equal(await hasCachedQwen2(),true);
await saveResponse(shardCacheURL(base,manifest.shards[0]),new Response('a',{headers:{'content-length':'1'}}));
assert.equal(await hasCachedQwen2(),false);
assert.notEqual(String(shardCacheURL(base,{file:'same.bin',sha256:'a'})),String(shardCacheURL(base,{file:'same.bin',sha256:'b'})));
globalThis.caches={async open(){throw new Error('storage disabled');}};
assert.equal(await saveResponse(url,new Response('x')),false);assert.equal(await cachedResponse(url),undefined);
assert.deepEqual(await modelJSON(url,fetcher),{value:42});await forgetResponse(url);
await assert.rejects(modelJSON(url,async()=>new Response('',{status:404})),/404/);
console.log('PASS: model JSON cache hit, damaged cache recovery, versioned shards, cache completeness and unavailable storage fallback.');
