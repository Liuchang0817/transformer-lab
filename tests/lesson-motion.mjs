import assert from 'node:assert/strict';
import {createLessonMotion} from '../lesson-motion.js';
import {LESSONS,lessonStep} from '../lesson-curriculum.js';
let time=0,id=0;const frames=new Map(),values=[];
const motion=createLessonMotion({now:()=>time,requestFrame:callback=>{frames.set(++id,callback);return id;},cancelFrame:id=>frames.delete(id)});
const tick=ms=>{time+=ms;const callbacks=[...frames.values()];frames.clear();callbacks.forEach(f=>f());};
const selection={row:12,col:17,head:7,layer:3};
const done=motion.start({stage:3,step:7,context:'q',selection,duration:1000,onFrame:p=>values.push(p)});
tick(300);assert.equal(motion.state.progress,.3);motion.pause();tick(600);assert.equal(motion.state.status,'paused');assert.equal(values.at(-1),.3);assert.deepEqual(motion.state.selection,selection);
motion.resume();tick(300);assert.equal(motion.state.progress,.6);tick(400);assert.equal(await done,'settled');assert.equal(values.at(-1),1);
const cancelled=motion.start({stage:4,step:1,duration:900,onFrame:p=>values.push(p)});tick(100);
const latest=motion.start({stage:5,step:3,duration:600,onFrame:p=>values.push(100+p)});assert.equal(await cancelled,'cancelled');tick(600);assert.equal(await latest,'settled');assert.equal(values.at(-1),101);assert.equal(frames.size,0);
let calls=0;await motion.start({stage:2,step:1,reduced:true,onFrame:p=>{calls++;assert.equal(p,1);}});assert.equal(calls,1);assert.equal(frames.size,0);
const blocked=motion.start({stage:0,step:1,onFrame:p=>{if(p>0)throw new Error('read failure');}});tick(1000);assert.equal(await blocked,'error');assert.equal(motion.state.status,'error');motion.cancel();assert.equal(frames.size,0);
const firstFrameFailure=await motion.start({onFrame:()=>{throw new Error('first frame unavailable');}});assert.equal(firstFrameFailure,'error');assert.equal(frames.size,0);
assert.equal(LESSONS.length,12);let total=0;
for(let stage=0;stage<12;stage++){
  assert.ok(LESSONS[stage].length>=6);for(let step=0;step<=LESSONS[stage].length;step++){
    const f=lessonStep(stage,step);assert.equal(f.stage,stage);assert.equal(f.step,step);assert.ok(f.action&&f.why&&f.result&&f.effect);total++;
  }
}
console.log(`PASS: ${total} initial/microstep plans across 12 stages; single-step timeline, pause/resume, exact selection retention, cancellation/latest-wins, reduced motion, failed data and zero stale frames.`);
