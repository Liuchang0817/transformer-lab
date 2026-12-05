import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {renderWorkbenchVisual,renderSelectionDetail} from '../workbench-view.js';
import {renderLearningPanel} from '../learning-lab.js';
const read=name=>readFile(new URL('../'+name,import.meta.url),'utf8');
const [page,css,index,app,workflow]=await Promise.all(['page.html','style.css','index.html','app.js','.github/workflows/pages.yml'].map(read));
const ids=[...page.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
assert.equal(ids.length,new Set(ids).size,'all controls have unique IDs');
assert.equal((page.match(/class="central-workspace"/g)??[]).length,1);
assert.equal((page.match(/class="context-inspector"/g)??[]).length,1);
assert.ok(!page.includes('flow-board')&&!page.includes('flow-art')&&!page.includes('class="console"'),'old duplicated regions are removed');
const footer=page.slice(page.indexOf('<footer'),page.indexOf('</footer>'));
for(const id of ['transport-mode','previous','next','replay-play'])assert.ok(footer.includes(`id="${id}"`),`${id} belongs to teaching transport`);
const generation=page.slice(page.indexOf('<section class="generation-dock"'),page.indexOf('<footer'));
for(const id of ['generate','run','reset'])assert.ok(generation.includes(`id="${id}"`)&&!footer.includes(`id="${id}"`),`${id} belongs to independent model controls`);
assert.ok(!page.includes('<option value="generation">'),'real generation is never hidden behind a teaching mode');
assert.ok(page.includes('id="header-context"'),'Layer and Token share the top status bar');
for(const id of ['method','temperature','threshold','seed'])assert.equal(ids.filter(x=>x===id).length,1,'one formal sampling entry');
for(const [,id] of app.matchAll(/byId\('([^']+)'\)/g))assert.ok(ids.includes(id)||['stage-title','position','layer'].includes(id),`missing DOM dependency ${id}`);
assert.equal(index,page.replace('/* INLINE_STYLE */',()=>css));
assert.ok(css.includes('@media(max-width:760px)')&&css.includes('.context-inspector{position:fixed'),'narrow layouts have an inspector drawer');
assert.ok(css.includes('prefers-reduced-motion'));
const copied=workflow.match(/cp index\.html[^\n]+_site\//)[0].split(/\s+/),queue=['app.js','qwen2-worker.js'],seen=new Set();
while(queue.length){const file=queue.pop();if(seen.has(file))continue;seen.add(file);assert.ok(copied.includes(file),`${file} missing from deployment`);for(const [,name]of(await read(file)).matchAll(/from ['"]\.\/([^'"]+\.js)['"]/g))queue.push(name);}
for(let stage=0;stage<12;stage++)for(const depth of ['intuition','calculation','derivation']){
  const o={stage,depth,workbench:true,inspectorOpen:true,rows:[],trace:{ids:[]},row:0,head:0,layerIndex:0,round:{config:{temperature:.7,method:'top-p',k:20,p:.8,seed:42}},roundIndex:0,tokenById:id=>String(id)};
  const html=renderWorkbenchVisual(o);assert.ok(!html.includes('NaN')&&!html.includes('undefined'),`cold start ${stage}/${depth}`);
  for(const inspectorTab of ['details','math','experiment','advanced','about']){
    const result=renderLearningPanel({...o,inspectorTab});
    assert.ok(!result.panel.includes('NaN')&&!result.panel.includes('undefined'),`cold inspector ${stage}/${inspectorTab}`);
  }
  assert.ok(renderSelectionDetail(o).body);
}
// Synthetic logits exercise signed display semantics, never product data.
const signed=renderWorkbenchVisual({stage:9,trace:{ids:[0],logits:Float32Array.from([-3,-2,-1])},rows:[],round:{config:{temperature:1,method:'greedy',k:2,p:.8}},tokenById:id=>String(id)});
assert.ok(signed.includes('candidate-track signed'));
assert.ok(!signed.includes('candidate-line filtered'),'raw logits are not visually filtered before Sampling');
console.log(`PASS: one workspace/inspector, unique controls, unified transport, DOM dependencies, 36 cold views/180 inspector views, signed logits, responsive contract, build and ${seen.size} deployment modules.`);
