import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
const baseline='eb34908',normal=b=>b.toString('utf8').replace(/\r\n/g,'\n');
const files=['embedding-intro.js','qwen2-tokenizer.js','qwen2.5/tokenizer.json','qwen2-runtime.js','qwen2-worker.js','engine.js','tensor-data.js','tensor-inspection.js','matrix-workbench.js','matrix-lesson.js','matrix-view.js','lesson.js','lesson-dom.js','lesson-curriculum.js','tokenization-lesson.js','stage-navigation.js','attention-course.js','attention-lesson.js','attention-guided.js','attention-qkv.js','attention-score.js','attention-softmax.js','attention-value.js','attention-heads.js','page.html','style.css'];
for(const file of files)assert.equal(normal(await readFile(file)),normal(execFileSync('git',['show',`${baseline}:${file}`],{maxBuffer:30*1024*1024})),`${file} unchanged`);
console.log(`PASS: first-page source/template/styles/data reader and ${files.length-1} other tokenizer/model/curriculum/Attention/layout sources identical to ${baseline}.`);
