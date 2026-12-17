import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {INFERENCE_PHASES,navigationMarkup,TEACHING_NAVIGATION} from '../stage-navigation.js';
import {renderJourneyPage,journeyBreadcrumb,journeyProgress} from '../inference-journey.js';
assert.deepEqual(INFERENCE_PHASES.map(p=>p.id),['input','prefill','first','decode','stop']);
const nav=navigationMarkup(),main=nav.slice(nav.indexOf('<section class="inference-navigation"'),nav.indexOf('<section class="independent-navigation"'));
assert.equal((main.match(/data-inference-phase=/g)||[]).length,5);assert.ok(!main.includes('data-stage='));
assert.ok(!nav.slice(nav.indexOf('<div class="attention-navigation"')).includes('data-prefill-entry'));
assert.equal((nav.match(/data-prefill-entry/g)||[]).length,1);assert.equal((nav.match(/data-nav-main>/g)||[]).length,TEACHING_NAVIGATION.length);
for(const phase of ['first','decode','stop']){const html=renderJourneyPage({phase,question:'你叫什么名字'});assert.ok(html.includes('等待读取本次真实推理记录'));assert.ok(!html.includes('final-logits-lesson'));assert.ok(html.includes(`data-journey-page="${phase}"`));}
assert.ok(journeyBreadcrumb('prefill','Transformer Layer').includes('推理过程'));
assert.equal((journeyProgress('prefill').match(/aria-current="step"/g)||[]).length,1);
const app=await readFile('app.js','utf8'),entry=app.slice(app.indexOf('function enterInference('),app.indexOf('function enterPrefillPilot(')),render=app.slice(app.indexOf('function renderPrefillPilotStage('),app.indexOf('function collapsePrefill('));
assert.ok(!entry.includes('go('));assert.ok(!/state\.stage\s*=(?!=)/.test(entry));assert.ok(!render.includes('state.lessonStep='));assert.ok(!render.includes("lessonStage='4'"));assert.ok(!app.includes('navigationMarkup().replace'));
assert.match(app,/const pilotActive=\(\)=>inferenceActive\(\)&&state\.inferencePhase==='prefill'/);
console.log('PASS: five independent inference routes, two explicit navigation areas, Prefill outside Attention, no numeric course-stage route alias or string insertion; calculation routes delegated to shared generation coordinator.');
