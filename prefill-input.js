// Thin context adapters; all six Tokenization and four Embedding pages are shared.
import {renderTokenization,TOKENIZATION_COURSE} from './tokenization-lesson.js';
import {renderEmbeddingIntro} from './embedding-intro.js';
import {renderEmbeddingContinuation,EMBEDDING_TITLES} from './embedding-continuation.js';
import {escapeHTML as esc} from './matrix-view.js';

export const INPUT_COURSES={tokenization:{title:'Tokenization',pages:TOKENIZATION_COURSE.length,step:'prompt'},embedding:{title:'Embedding & Position',pages:EMBEDDING_TITLES.length,step:'embedding'}};
export function prefillEmbeddingContext({record,lesson,view,tokenById}){
 const p=view.row,body=lesson.tokens.findIndex(t=>t.position===p);
 if(body>=0)return {lesson,selected:body};
 const count=Math.min(4,record.ids.length),start=Math.min(Math.max(0,p-1),record.ids.length-count);
 const tokens=Array.from({length:count},(_,i)=>({id:record.ids[start+i],position:start+i,label:String(tokenById(record.ids[start+i])).replace(/\n/g,'↵').trim()||'空白'}));
 return {lesson:{...lesson,tokens,scopeLabel:'局部上下文'},selected:p-start};
}
export function renderPrefillInput(o,local,rope){
 const {record,lesson,view:v,question,config,tokenById}=o,embedding=v.step==='embedding';
 if(embedding){const ctx=prefillEmbeddingContext(o),args={...ctx,rows:record.rows,ids:record.ids,config,question,page:local.page,layer:v.layer,head:v.head,pair:local.pair??0,vector:local.vector??'Q',rope};
  return local.page===1?renderEmbeddingIntro(args):renderEmbeddingContinuation(args);
 }
 const bodyIndex=lesson.tokens.findIndex(t=>t.position===v.row),selected=bodyIndex>=0?bodyIndex:local.selected??0;
 const turns=[];let turn;
 record.ids.forEach((id,p)=>{const label=tokenById(id);if(label==='<|im_start|>'){turn={start:p,end:p,role:String(tokenById(record.ids[p+1])).trim()};turns.push(turn);}if(turn)turn.end=p;});
 const template=`<section class="pi-template"><strong>本次模型输入 · ${record.ids.length} 个位置</strong><div>${turns.map(t=>`<span>${esc(t.role)}<small>Position ${t.start}–${t.end}</small></span>`).join('<b>→</b>')}</div><details><summary>真实 Chat Template 与特殊 Token</summary><pre>${esc(lesson.before+question+lesson.after)}</pre><p>${record.ids.flatMap((id,p)=>/^<\|.*\|>$/.test(tokenById(id))?[`Position ${p}: ${esc(tokenById(id))} · ID ${id}`]:[]).join('；')}</p></details><small>${bodyIndex<0?'下方为正文分词示例；':'正文分词 · '}追踪 Position ${v.row} · ID ${record.ids[v.row]}</small></section>`;
 return template+renderTokenization({data:o.tokenization,question,page:local.page,selected,charIndex:local.charIndex??0});
}

export const PREFILL_INPUT_CSS=`
#lab[data-prefill-input=true] .embedding-intro.embedding-continuation{gap:4px}
#lab[data-prefill-input=true] .embedding-continuation[data-embedding-page="4"] .ei-rule>div:first-child{font-size:25px}
#lab[data-prefill-input=true] .tokenization-course{gap:4px}
#lab[data-prefill-input=true] .tk-notes{line-height:1.5}
#lab[data-prefill-input=true] .tk-detail{padding-block:8px}
#lab[data-prefill-input=true] .tk-byte-characters button{padding-block:6px}
#lab[data-prefill-input=true] .tk-bpe-forms{padding-top:8px}
#lab[data-prefill-input=true] .tk-id-distinction dl{gap:8px}
#lab[data-prefill-input=true] .tk-id-distinction p{margin-top:8px}
#lab[data-prefill-input=true] .tk-id-table caption{margin-bottom:4px}
#lab[data-prefill-input=true] .tk-input-ids code{padding-block:4px}
#lab[data-prefill-input=true] .tk-aligned-tokens button{padding-block:4px}
#lab[data-prefill-input=true] .tk-embedding-entry strong{padding-block:4px}
#lab[data-prefill-input=true] .tokenization-course{gap:6px}
#lab[data-prefill-input=true] .tk-notes{padding-top:6px;gap:12px}
#lab[data-prefill-input=true] .tk-formula-arrow{line-height:1}#lab[data-prefill-input=true] .tk-formula-arrow small{line-height:1.3}
#lab[data-prefill-input=true] .tk-main h3{margin-bottom:6px}
#lab[data-prefill-input=true] .tk-bpe-flow>strong{padding-block:5px}
#lab[data-prefill-input=true] .tk-bpe-flow>strong small{margin-top:1px}
#lab[data-prefill-input=true] .tk-bpe-flow>strong small{line-height:1.3}
#lab[data-prefill-input=true] .tk-bpe-flow>b{line-height:1}
#lab[data-prefill-input=true] .tk-bpe-forms{margin-top:8px}
#lab[data-prefill-input=true] .tk-tokens button{padding-block:6px}
#lab[data-prefill-input=true] .ec-stack button{padding-block:1px}
#lab[data-prefill-input=true] .ec-stack button{line-height:1.35}
#lab[data-prefill-input=true] .ec-stack h3{margin-bottom:4px}
#lab[data-prefill-input=true] .ec-input-matrix table :is(td,th){line-height:1.2}
#lab[data-prefill-input=true] .ec-input-matrix .ec-shape{line-height:1.2}
#lab[data-prefill-input=true] .ec-stack :is(th,td){padding-block:1px}
.pi-template{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:0 0 6px;font-size:12px;line-height:1.5;color:var(--ink)}.pi-template>div{display:flex;gap:9px;align-items:center}.pi-template span{padding:3px 8px;background:var(--violet-soft);border-radius:4px;color:var(--violet-dark)}.pi-template span small{margin-left:6px;font-size:10px}.pi-template>small{color:var(--muted);font-size:11px}.pi-template details{margin-left:auto}.pi-template summary{cursor:pointer;color:var(--violet-dark)}.pi-template pre{white-space:pre-wrap;margin:8px 0}.pi-template details[open]{flex-basis:100%;margin:0;padding:8px;background:var(--paper)}
#lab[data-prefill-input=true] .pflow-heading p,#lab[data-prefill-input=true] .pflow-steps small{display:none}
#lab[data-prefill-input=true] .pflow-steps{margin-bottom:4px}#lab[data-prefill-input=true] .pflow-steps button{padding-block:4px}
#lab[data-prefill-input=true] .tokenization-course,#lab[data-prefill-input=true] .embedding-intro{height:auto;min-height:100%;gap:8px;grid-template-rows:auto auto minmax(min-content,1fr) auto auto}
#lab[data-prefill-input=true] .tokenization-course{min-height:0;gap:4px;grid-template-rows:repeat(6,auto)}
#lab[data-prefill-input=true] :is(.tk-main,.ei-main){overflow:visible;min-height:min-content}
#lab[data-prefill-input=true] :is(.tk-heading,.ei-heading)>button,#lab[data-prefill-input=true] .ei-context>button{display:none}
#lab[data-prefill-input=true] :is(.ei-heading h2,.tk-heading h2){font-size:20px;margin:0}
#lab[data-prefill-input=true] .ei-heading .ei-context-note,#lab[data-prefill-input=true] .ei-context>span,#lab[data-prefill-input=true] .ei-token-strip{display:none}
#lab[data-prefill-input=true] .tk-heading p{font-size:13px}#lab[data-prefill-input=true] .tk-page-track{font-size:11px}
#lab[data-prefill-input=true] :is(.tk-rule,.ei-rule){padding:7px 12px}#lab[data-prefill-input=true] .ei-rule>div:first-child{font-size:32px}
#lab[data-prefill-input=true] .tk-rule>p,#lab[data-prefill-input=true] .ei-rule p{font-size:14px}
#lab[data-prefill-input=true] .tk-formula{font-size:28px}#lab[data-prefill-input=true] .tk-main{gap:9px}
#lab[data-prefill-input=true] .tk-summary{padding-block:6px}#lab[data-prefill-input=true] .tk-summary p,#lab[data-prefill-input=true] .tk-next{font-size:13px}
#lab[data-prefill-input=true] .ei-notes{padding-top:5px;gap:15px}#lab[data-prefill-input=true] .ei-notes p{font-size:14px;line-height:1.6}
#lab[data-prefill-input=true] .ei-vector{margin-block:7px;padding-block:8px}#lab[data-prefill-input=true] .ei-vector-purpose{margin-top:6px!important}
#lab[data-prefill-input=true] .ec-rotation-plot{height:180px}#lab[data-prefill-input=true] .ec-stack :is(td,th){padding-block:3px}
#lab[data-prefill-input=true] .ec-position-point{margin-top:8px}#lab[data-prefill-input=true] .ec-sentences{margin-block:8px}
#lab[data-prefill-input=true] .ec-pair-values :is(th,td){padding-block:4px}#lab[data-prefill-input=true] .ec-notes{padding-block:4px}
#lab[data-prefill-input=true] .ei-next{font-size:13px}
`;
