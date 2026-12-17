// Orchestration only: original sampler, original stop predicate and one-token append.
import {randomAt,choose} from './engine.js';
import {rankedFor} from './computation-lesson.js';
import {generationStop} from './autoregressive-lesson.js';

export const pendingSelection=s=>s.history.at(-1)?.pending?s.history.at(-1):null;
export function sampleRecord({logits,config,ids,cache,index}){
 const saved={...config},random=randomAt(saved.seed,index),ranked=rankedFor(logits,saved),chosen=choose(ranked,random),item=ranked.find(r=>r.id===chosen),reason=generationStop(chosen,index+1);
 return {length:ids.length,inputIds:ids.slice(),logits,config:saved,random,chosen,cache,probability:item.filtered,unfilteredProbability:item.prob,reason,pending:!reason};
}
export function isAppended(state,r){return Boolean(r&&state.ids[r.length]===r.chosen&&state.activations[r.length]);}
export function decodeRecord(state,index){
 const r=state.history[index];if(!isAppended(state,r))return null;
 const next=state.history[index+1],cache=next?.cache??state.cacheReport,logits=next?.logits??state.logits;
 if(!cache||cache.phase!=='Decode'||cache.length!==r.length+1||cache.previousLength!==r.length||cache.processed!==1)return null;
 return {id:`decode-${index+1}`,ids:state.ids.slice(0,r.length+1),rows:state.activations.slice(0,r.length+1),logits,cache};
}
export function predictionRecord(state,prefill,index){return index===0?prefill:decodeRecord(state,index-1);}
export function selectedProbability(record){
 if(record.probability!==undefined)return record.probability;
 return rankedFor(record.logits,record.config).find(row=>row.id===record.chosen)?.filtered;
}
export function selectedUnfilteredProbability(record){return record.unfilteredProbability??rankedFor(record.logits,record.config).find(row=>row.id===record.chosen)?.prob;}
export function createGenerationFlow({state,append}){
 let inflight;
 return {
  select(){const s=state();if(pendingSelection(s)||s.done)return s.history.at(-1);if(!s.logits||!s.cacheReport)throw Error('真实预测记录尚未就绪');const r=sampleRecord({logits:s.logits,config:s.config,ids:s.ids,cache:s.cacheReport,index:s.history.length});s.history.push(r);s.done=Boolean(r.reason);s.round=s.history.length-1;return r;},
  decode(){
   if(inflight)return inflight;
   const s=state(),r=pendingSelection(s);if(!r||s.done)return Promise.resolve(null);
   // Retrying an unresolved operation must not append the same selected Token twice.
   inflight=(async()=>{const result=await append(r.chosen);if(state()!==s||s.history.at(-1)!==r)throw Error('推理会话已改变，未合并旧 Decode 结果');if(result.rows?.length!==1||result.cache?.processed!==1||result.cache?.previousLength!==r.length||result.cache?.length!==r.length+1)throw Error('Decode 必须只返回当前一个新位置');s.ids.push(r.chosen);s.activations.push(result.rows[0]);s.logits=result.logits;s.cacheReport=result.cache;r.pending=false;s.round=s.history.length;return result;})().finally(()=>{inflight=null;});return inflight;
  }
 };
}
