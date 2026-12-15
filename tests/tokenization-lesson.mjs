import assert from 'node:assert/strict';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {Qwen2Tokenizer} from '../qwen2-tokenizer.js';
import {QUESTION,SYSTEM_PROMPT} from '../engine.js';
import {prepareQuestion} from '../lesson.js';
import {prepareTokenization,renderTokenization,TOKENIZATION_COURSE,hexBytes} from '../tokenization-lesson.js';

const source=await readFile(new URL('../qwen2.5/tokenizer.json',import.meta.url));
const tokenizer=new Qwen2Tokenizer(JSON.parse(source)),inspection=tokenizer.inspect(QUESTION),lesson=prepareQuestion(QUESTION,tokenizer,SYSTEM_PROMPT),data=prepareTokenization(QUESTION,lesson,tokenizer);
const before=JSON.stringify(inspection),vocab=[...tokenizer.vocab],merges=[...tokenizer.merges];
assert.deepEqual(data.bytes,new TextEncoder().encode(QUESTION));
assert.deepEqual(data.tokens.map(t=>t.id),tokenizer.encode(QUESTION));
assert.equal(data.events.length,inspection.merges.length);
for(const [n,event] of data.events.entries()){
  assert.equal(event.rank,Math.min(...event.candidates.map(c=>c.rank)),'real priority for the fixed question');
  assert.equal(event.rank,tokenizer.merges.get(`${event.left.symbol} ${event.right.symbol}`));
  assert.equal(event.before.length-event.after.length,1,'exactly one recorded adjacent merge per click');
  assert.equal(event.left.end,event.right.start);
  assert.deepEqual({start:event.start,split:event.split,end:event.end,rank:event.rank},inspection.merges[n]);
  for(const blocks of [event.before,event.after])assert.equal(blocks.map(b=>hexBytes(data.bytes.slice(b.start,b.end))).join(' '),hexBytes(data.bytes),'byte order and all bytes preserved');
  assert.equal(event.after.find(b=>b.start===event.start&&b.end===event.end).symbol,event.left.symbol+event.right.symbol);
}
for(const [i,block] of data.snapshots.at(-1).entries()){
  const token=data.tokens[i];assert.equal(tokenizer.vocab.get(block.symbol),token.id);
  assert.deepEqual(data.bytes.slice(block.start,block.end),tokenizer.bytes[token.id]);
}
for(const char of data.chars)assert.deepEqual(data.bytes.slice(char.start,char.end),new TextEncoder().encode(char.char));
for(let page=1;page<=6;page++){
  const html=renderTokenization({data,question:QUESTION,page,selected:2,charIndex:3,mergeStep:9});
  assert.equal((html.match(/<article /g)||[]).length,1,'only one page mounted');
  assert.ok(html.includes(`Tokenization · ${page}/6 · ${TOKENIZATION_COURSE[page-1].title}`));
  assert.ok(!/NaN|undefined/.test(html));
  if(page===1)for(const token of data.tokens)assert.ok(!html.includes(`data-token-id="${token.id}"`),'no tokens or IDs leaked into page one');
  if(page===3){const body=html.slice(html.indexOf('<article'));assert.match(body,/BPE 如何将字节组织成 Token/);assert.ok(!/data-rule-rank|tk-symbols|tk-rule-list/.test(body));assert.match(body,/形式示意，不是本句的额外分词结果/);for(const token of data.tokens)assert.ok(body.includes(`data-token-id="${token.id}"`));}
  if(page===5){assert.match(html,/词表编号/);assert.match(html,/正文序号从 0 开始/);assert.match(html,/模型位置/);for(const [i,t] of data.tokens.entries())assert.ok(html.includes(`data-body-position="${i}"`)&&html.includes(`data-token-id="${t.id}"`));}
}
assert.equal(JSON.stringify(tokenizer.inspect(QUESTION)),before);assert.deepEqual([...tokenizer.vocab],vocab);assert.deepEqual([...tokenizer.merges],merges);
const report={input:QUESTION,tokenizerSHA256:createHash('sha256').update(source).digest('hex'),utf8:hexBytes(data.bytes),characterCount:data.chars.length,byteCount:data.bytes.length,mergeCount:data.events.length,merges:inspection.merges,tokens:data.tokens.map((t,i)=>({text:t.label,id:t.id,bodyPosition:i,modelPosition:t.position,bytes:hexBytes(t.bytes)})),bodyIds:inspection.ids,fullPromptLength:data.promptIds.length,fullPromptIds:data.promptIds,readOnly:true};
if(process.env.TOKENIZATION_REPORT){await mkdir('docs/tokenization',{recursive:true});await writeFile(process.env.TOKENIZATION_REPORT,JSON.stringify(report,null,2)+'\n');}
console.log(`PASS: real UTF-8 (${data.bytes.length} bytes), all ${data.events.length} BPE merges/ranks/boundaries, ${data.tokens.length} vocabulary IDs, template positions, six separate page renderers; tokenizer and rules unchanged.`);
