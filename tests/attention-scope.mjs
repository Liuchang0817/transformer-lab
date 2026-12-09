import assert from 'node:assert/strict';
import {readFile,mkdir,writeFile} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {LESSONS} from '../lesson-curriculum.js';
import {ATTENTION_COURSE,ATTENTION_QUESTIONS} from '../attention-course.js';

// Compare Git canonical content (normalize Windows CRLF) with the accepted third-round commit, not with HEAD.
const baseline='dcd374a';
const paths=['lesson-curriculum.js','lesson-motion.js','matrix-lesson.js','lesson-dom.js','matrix-view.js','matrix-workbench.js','tensor-data.js','tensor-inspection.js','qwen2-runtime.js','qwen2-worker.js','qwen2-tokenizer.js','engine.js','model-cache.js','learning-content.js','learning-lab.js','workbench-view.js','teaching-animation.js','page.html','style.css'];
const hashes=[];
for(const path of paths){
  const before=execFileSync('git',['show',`${baseline}:${path}`],{encoding:'utf8'}).replaceAll('\r\n','\n'),after=(await readFile(new URL('../'+path,import.meta.url),'utf8')).replaceAll('\r\n','\n');
  assert.deepEqual(after,before,`${path} must retain exactly the same canonical source`);
  hashes.push({path,sha256:createHash('sha256').update(after).digest('hex'),identical:true});
}
const before=execFileSync('git',['show',`${baseline}:lesson-curriculum.js`],{encoding:'utf8'});
assert.equal(LESSONS.length,12);assert.ok(before.includes('export const LESSONS='));
assert.equal(ATTENTION_COURSE.length,6);assert.equal(ATTENTION_QUESTIONS.length,7);
assert.deepEqual([...new Set(ATTENTION_COURSE.map(s=>s.lesson))],[1,2,3,4,5,6]);
for(const s of ATTENTION_COURSE)assert.ok(s.action&&s.why&&s.result&&s.tab&&s.effect);
const app=await readFile(new URL('../app.js',import.meta.url),'utf8');
assert.ok(app.includes('state.stage===4?ATTENTION_COURSE.map'));
assert.ok(app.includes('state.stage===4?await attentionLesson.prepare'));
const report={baseline,normalization:'CRLF to LF, matching Git canonical source; no other transformations',scope:'only stage index 4 (stage 05)',otherStages:[0,1,2,3,5,6,7,8,9,10,11],unchangedFiles:hashes,lessonCounts:LESSONS.map((s,i)=>({stage:i+1,microsteps:i===4?ATTENTION_COURSE.length:s.length,originalCurriculumUnchanged:i!==4})),humanStudy:'pending; no student available, explicitly accepted by user'};
await mkdir(new URL('../docs/attention-course/',import.meta.url),{recursive:true});
await writeFile(new URL('../docs/attention-course/SCOPE_PROOF.json',import.meta.url),JSON.stringify(report,null,2)+'\n');
console.log(`PASS: six focused steps / six sections / seven comprehension questions; ${paths.length} core/layout/curriculum files match Git canonical content from ${baseline}; other eleven curricula untouched. Wrote SCOPE_PROOF.json.`);
