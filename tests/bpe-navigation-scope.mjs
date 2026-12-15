import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {Qwen2Tokenizer} from '../qwen2-tokenizer.js';
import {QUESTION,SYSTEM_PROMPT} from '../engine.js';
import {prepareQuestion} from '../lesson.js';
import {prepareTokenization,renderTokenization} from '../tokenization-lesson.js';
const baseline='0ef0ada';
const original=execFileSync('git',['show',`${baseline}:tokenization-lesson.js`],{encoding:'utf8',maxBuffer:1024*1024});
const old=await import(`data:text/javascript;base64,${Buffer.from(original).toString('base64')}`);
const tokenizer=new Qwen2Tokenizer(JSON.parse(await readFile('qwen2.5/tokenizer.json','utf8'))),data=prepareTokenization(QUESTION,prepareQuestion(QUESTION,tokenizer,SYSTEM_PROMPT),tokenizer);
const body=html=>html.replace(/^<style>[\s\S]*?<\/style>/,'');
for(const page of [1,2,4,5,6])for(const selected of [0,2,3]){
 const options={data,question:QUESTION,page,selected,charIndex:3};
 assert.equal(body(renderTokenization(options)),body(old.renderTokenization(options)),`Tokenization page ${page} content stays unchanged`);
}
const protectedFiles=['qwen2-tokenizer.js','qwen2.5/tokenizer.json','qwen2-runtime.js','qwen2-worker.js','engine.js','tensor-data.js','tensor-inspection.js','matrix-workbench.js','lesson-curriculum.js','lesson.js','lesson-dom.js','attention-course.js','attention-lesson.js','attention-guided.js','attention-qkv.js','attention-score.js','attention-softmax.js','attention-value.js','attention-heads.js','page.html','style.css'];
// Git's Windows checkout may use CRLF where the committed blob uses LF.
const normalized=bytes=>bytes.toString('utf8').replace(/\r\n/g,'\n');
for(const file of protectedFiles)assert.equal(normalized(await readFile(file)),normalized(execFileSync('git',['show',`${baseline}:${file}`],{maxBuffer:30*1024*1024})),`${file} unchanged`);
console.log(`PASS: other five Tokenization page bodies identical for three selections; ${protectedFiles.length} tokenizer/model/Attention/curriculum/layout sources unchanged; only BPE page and navigation presentation are refactored.`);
