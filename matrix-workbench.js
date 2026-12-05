// Scene composition over recorded activations and bounded Worker weight slices.
import {matrix, denseMatrix, transpose, dotTrace, attentionMatrices, integer, gqaHead, overview} from './tensor-data.js';
import {MatrixView, VectorView, AttentionHeatmap, RemoteMatrix, matrixMarkup, escapeHTML as esc, numberLabel as num} from './matrix-view.js';
import {prepareMatrixLesson,paintMatrixLesson,clearMatrixLesson} from './matrix-lesson.js';

const matrixStages=new Set([1,2,3,4,5,6,7,8,9]);
const plain = value => String(value??'').replace(/<[^>]+>/g,'').replaceAll('&lt;','<').replaceAll('&gt;','>').replaceAll('&amp;','&');
const pair=(label,value)=>`<dt>${esc(label)}</dt><dd>${esc(value)}</dd>`;
const seq=(id,name,rows,T,select,width,dtype='Float32 运行时激活')=>matrix({id,name,shape:[T,width],dtype,get:(i,j)=>select(rows[i])[j]});
const vector=(id,name,values)=>denseMatrix(id,values,[1,values.length],{name,dtype:'Float32 运行时激活（全维度）'});

export function buildMatrixScene(o,config,ui,weight) {
  const T=o.trace.ids.length,L=o.layerIndex,p=integer(o.row,0,T-1),rows=o.rows,{width,headDim,heads,intermediate,vocab}=config;
  const a=rows[p].layers[L],stage=o.stage;
  const activation=(id,name,select,n=width)=>seq(id,name,rows,T,r=>select(r.layers[L]),n);
  const multiplication=(name,A,B,C,note='',bias=false)=>({kind:'multiplication',name,A,B,C,note,bias});
  const element=(name,A,B,C,operator,note='')=>({kind:'elementwise',name,A,B,C,operator,note});
  if(stage===1){
    const E=weight('embedding',false),id=integer(ui.embeddingId??o.trace.ids[p],0,vocab-1);
    const output=matrix({id:'embedding-row',name:`E[${id}, :] → 词向量`,shape:[1,width],dtype:E.dtype,remote:true,
      get:(_,j)=>E.get(id,j),metadata:(_,j)=>E.metadata(id,j),ensure:r=>E.ensure({row:id,col:r.col,rows:1,cols:r.cols}),
      async overview(){await E.ensure({row:id,col:0,rows:1,cols:width});return overview(matrix({id:'embedding-vector',shape:[1,width],get:(_,j)=>E.get(id,j)}));}});
    return {kind:'embedding',name:'按 Token ID 查词嵌入行',A:E,C:output,embeddingId:id,note:`E 的完整存储 Shape [${vocab}, ${width}]；词表行不是序列位置。选中任意词表行可只读预览，不修改输入。`};
  }
  if(stage===2||stage===7||stage===9&&ui.tab==='norm'){
    const record=stage===9?rows[T-1].final:stage===7?a.rms2:a.rms1,input=stage===9?rows[T-1].layers.at(-1).output:stage===7?a.residual:a.input;
    return {kind:'norm',name:stage===9?'Final RMSNorm':stage===7?'FFN RMSNorm':'RMSNorm',A:vector('norm-input','归一化前',input),C:vector('norm-output','归一化后',record.out),record,
      gamma:stage===9?o.norms.final:stage===7?o.norms.blocks[L].rms2:o.norms.blocks[L].rms1,
      note:`完整 ${input.length} 维参与均方计算；选中分量可同步对比，局部窗口不改变归一化分母。`};
  }
  if(stage===3){
    if(ui.tab==='rope'){
      const kv=gqaHead(o.head,config),q0=a.qRaw.subarray(o.head*headDim,(o.head+1)*headDim),q=a.q.subarray(o.head*headDim,(o.head+1)*headDim),k0=a.kRaw.subarray(kv*headDim,(kv+1)*headDim),k=a.k.subarray(kv*headDim,(kv+1)*headDim);
      return {kind:'rope',name:'RoPE：对应二维分量旋转',A:vector('rope-q0',`Q${o.head+1} 旋转前`,q0),B:vector('rope-k0',`K${kv+1} 旋转前`,k0),C:vector('rope-q',`Q${o.head+1} 旋转后`,q),D:vector('rope-k',`K${kv+1} 旋转后`,k),note:`配对 d 与 d + ${headDim/2}。Q${o.head+1} → KV${kv+1}；V 不施加 RoPE。这里读取真实旋转前后记录。`};
    }
    const part=['Q','K','V'].includes(ui.tab)?ui.tab:'Q',field={Q:'qRaw',K:'kRaw',V:'v'}[part],tensor={Q:'q_proj',K:'k_proj',V:'v_proj'}[part],out=config.tensors[tensor][0];
    return multiplication(`${part}⁰ = X × W${part.toLowerCase()}ᵀ + b`,activation('projection-X','X · RMSNorm 输出',r=>r.rms1.out),weight(tensor,true),activation(`projection-${part}`,part==='V'?'V · 投影结果':`${part}⁰ · RoPE 前`,r=>r[field],out),
      `行向量约定：X [${T}, ${width}] × Wᵀ [${width}, ${out}]。存储 W [${out}, ${width}]，输出列 j 对应存储权重的第 j 行。Q 有 ${heads} 个头，K/V 有 ${config.kvHeads} 个头，每头 ${headDim} 维。`,true);
  }
  if(stage===4||stage===5){
    const att=attentionMatrices(rows,L,o.head,config,T),note=`Q${o.head+1} 使用 K${att.kv+1}/V${att.kv+1} · GQA ${heads/config.kvHeads}:1 · 每头 ${headDim} 维。行是 Query 位置，列是 Key 位置。`;
    if(stage===5)return {...multiplication('H = Attention Weight × V',att.actual,att.V,att.H,note),attention:att};
    const tab=ui.tab??'softmax';
    if(tab==='score')return {...multiplication('Raw Score = Q × Kᵀ',att.Q,att.KT,att.raw,note),attention:att};
    if(tab==='transpose')return {kind:'transpose',name:'Kᵀ：交换行与列',A:att.K,C:att.KT,attention:att,note};
    return {kind:tab==='softmax'?'softmax':'elementwise',name:tab==='scale'?`Score = QKᵀ / √${headDim}`:tab==='mask'?'Masked Score = Score + Causal Mask':'Attention Weight = row Softmax(Masked Score)',
      A:tab==='scale'?att.raw:tab==='mask'?att.scaled:att.masked,C:tab==='scale'?att.scaled:tab==='mask'?att.masked:att.actual,operator:tab==='scale'?'scale':tab==='mask'?'mask':'softmax',attention:att,
      note:note+(tab==='mask'?' j > i 时分数变为 −∞，指数为 0，不能关注未来 Token。':'')};
  }
  if(stage===6){
    const X=activation('residual-X','本层输入 X',r=>r.input),O=activation('projected-O','注意力更新 O',r=>r.projected),R=activation('attention-R','残差 R',r=>r.residual);
    if(ui.tab==='residual')return element('R = X + O',X,O,R,'+',`对应位置逐元素相加；Shape 均为 [${T}, ${width}]。`);
    return multiplication('O = concat(H₁…Hₙ) × Wₒᵀ',activation('concat-H',`拼接 ${heads} 个头 · 每头 ${headDim}`,r=>r.mixed),weight('o_proj',true),O,`拼接后的列 j 来自 Head floor(j/${headDim})，头内维度 j mod ${headDim}。选择「残差相加」对照旁路。`);
  }
  if(stage===8){
    const X=activation('ffn-X','FFN RMSNorm 输出',r=>r.rms2.out),G=activation('gate','Gate',r=>r.gate,intermediate),U=activation('up','Up',r=>r.up,intermediate),P=activation('gate-product','SiLU(Gate) ⊙ Up',r=>r.activated,intermediate),D=activation('ffn-down','Down 输出',r=>r.compressed),R=activation('ffn-R','注意力残差 R',r=>r.residual),Y=activation('ffn-Y','前馈残差 Y',r=>r.output);
    const S=matrix({id:'silu',name:'SiLU(Gate)',shape:G.shape,dtype:'真实 Gate 的只读 SiLU / Float64',get:(i,j)=>{const g=G.get(i,j);return g/(1+Math.exp(-g));}});
    if(ui.tab==='gate')return multiplication('Gate = X × Wgateᵀ',X,weight('gate_proj',true),G);
    if(ui.tab==='up')return multiplication('Up = X × Wupᵀ',X,weight('up_proj',true),U);
    if(ui.tab==='silu')return {kind:'elementwise',name:'SiLU(Gate) = Gate / (1 + exp(−Gate))',A:G,C:S,operator:'silu'};
    if(ui.tab==='down')return multiplication('D = (SiLU(Gate) ⊙ Up) × Wdownᵀ',P,weight('down_proj',true),D);
    if(ui.tab==='residual')return element('Y = R + D',R,D,Y,'+');
    return element('门控结果 = SiLU(Gate) ⊙ Up',S,U,P,'⊙',`Gate 和 Up 均由真实 [${T}, ${width}] 输入投影至 [${T}, ${intermediate}]。SiLU 使用真实 Gate 做只读解释，乘积与运行时 Float32 结果对照。`);
  }
  if(stage===9){
    const h=vector('final-h','末尾位置 · Final RMSNorm',rows[T-1].final.out),C=denseMatrix('logits',o.trace.logits,[1,o.trace.logits.length],{name:'Logits · 完整存储词表',dtype:'Float32 运行时 Logits（含词表填充行）'});
    return multiplication('Logits = h × Eᵀ',h,weight('embedding',true),C,`LM Head 与词嵌入共享实际权重。完整存储 ${vocab} 行；有效候选筛选仍由原有 Sampling 负责。`);
  }
  return null;
}

const tabsFor=stage=>({3:[['Q','Q 投影'],['K','K 投影'],['V','V 投影'],['rope','RoPE 向量']],4:[['softmax','Softmax 权重'],['score','Q × Kᵀ'],['scale','缩放'],['mask','Causal Mask'],['transpose','K 转置']],6:[['projection','输出投影'],['residual','残差相加']],8:[['product','逐元素门控'],['gate','Gate 投影'],['up','Up 投影'],['silu','SiLU'],['down','Down 投影'],['residual','残差相加']],9:[['logits','LM Head'],['norm','Final RMSNorm']]}[stage]??[]);

export class MatrixMultiplication {
  constructor(scene){if(scene.A.shape[1]!==scene.B.shape[0])throw new RangeError('乘法内维度错误');this.scene=scene;}
  async trace(i,j){
    const {A,B,C,bias}=this.scene;
    if(B.remote){
      const record=await B.column(j),column=denseMatrix('selected-weight-column',record.values,[record.rows,1]);
      return {...dotTrace(A,column,i,0,{actual:C.get(i,j),bias:bias?(record.bias?.[0]??0):0}),j};
    }
    return dotTrace(A,B,i,j,{actual:C.get(i,j)});
  }
}

class WorkbenchMatrices {
  constructor({root,request,requestRope,onSelection,onTeachingInterrupt=()=>{}}) {
    Object.assign(this,{root,request,requestRope,onSelection,onTeachingInterrupt,states:new Map(),weights:new Map(),views:new Map(),generation:0});
    this.abort=new AbortController();
    root.addEventListener('click',event=>this.click(event),{signal:this.abort.signal});
    root.addEventListener('input',event=>this.input(event),{signal:this.abort.signal});
    root.addEventListener('change',event=>this.input(event),{signal:this.abort.signal});
    root.addEventListener('toggle',event=>{if(event.target.matches?.('[data-full-expression]')&&event.target.open)this.expression(event.target);},{signal:this.abort.signal,capture:true});
    root.addEventListener('pointerdown',()=>{if(this.lessonPlan){this.onTeachingInterrupt();this.clearTeaching(true);}},{signal:this.abort.signal});
  }
  prepareTeaching(plan){return prepareMatrixLesson.call(this,plan);}
  paintTeaching(plan,p){return paintMatrixLesson.call(this,plan,p);}
  clearTeaching(reset=false){return clearMatrixLesson.call(this,reset);}
  enabled(o,config){return matrixStages.has(o.stage)&&config&&o.rows?.length>=o.trace?.ids.length&&o.trace?.ids.length>0;}
  dispose(){this.generation++;for(const view of this.views.values())view.dispose();this.views.clear();this.active=false;}
  weight(name,transposed){
    const key=`${name}:${name==='embedding'?0:this.o.layerIndex}:${transposed}`,shape=name==='embedding'?[this.config.vocab,this.config.width]:this.config.tensors[name];
    if(!this.weights.has(key)){
      if(this.weights.size>=16)this.weights.delete(this.weights.keys().next().value);
      this.weights.set(key,new RemoteMatrix({id:key,name:`${({embedding:'E',q_proj:'Wq',k_proj:'Wk',v_proj:'Wv',o_proj:'Wₒ',gate_proj:'Wgate',up_proj:'Wup',down_proj:'Wdown'})[name]}${transposed?'ᵀ':''}`,tensor:name,layer:this.o.layerIndex,storedShape:shape,shape:transposed?[shape[1],shape[0]]:shape,transposed,request:this.request}));
    }
    return this.weights.get(key);
  }
  update(o,config){
    if(this.active)this.saveScroll();
    const key=`${o.stage}:${o.layerIndex}:${o.head}`;
    const same=this.active&&this.contextKey===key&&this.o.trace.ids.length===o.trace.ids.length&&this.o.roundIndex===o.roundIndex&&this.o.trace.logits===o.trace.logits&&this.config===config;
    if(same){
      const changed=this.externalRow!==o.row;
      this.o=o;this.externalRow=o.row;
      if(changed){
        if(['norm','rope','embedding'].includes(this.scene.kind)){if(this.scene.kind==='embedding')this.ui.embeddingId=o.trace.ids[o.row];this.mount();}
        else {this.ui.row=integer(o.row,0,this.scene.C.shape[0]-1);this.align();this.views.get('C').focusCell(this.ui.row,this.ui.col);this.calculate(this.generation);}
      }
      return;
    }
    if(this.config&&this.config!==config){this.weights.clear();}
    if(this.contextKey!==key){this.lessonAnchor=null;this.lessonPlan=null;this.selectedObject=null;}
    this.o=o;this.config=config;
    this.contextKey=key;
    if(!this.states.has(key)){
      if(this.states.size>=40)this.states.delete(this.states.keys().next().value);
      this.states.set(key,{row:o.stage===9?0:o.row,col:o.stage===9?(o.embeddingId??o.rows.at(-1)?.logitExamples?.[0]?.id??0):o.stage===3?o.head*config.headDim:0,k:0,tab:tabsFor(o.stage)[0]?.[0],matrices:{}});
    }
    this.ui=this.states.get(key);
    if(this.externalRow!==o.row&&o.stage!==9){this.ui.row=o.row;if(o.stage===1)this.ui.embeddingId=o.trace.ids[o.row];}
    this.externalRow=o.row;
    this.mount();
  }
  mount(){
    const selectedKey=this.selectedObject?.key;
    this.dispose();this.active=true;const epoch=this.generation;
    const o=this.o,ui=this.ui,scene=this.scene=buildMatrixScene(o.stage===5&&this.lessonPlan?.tab==='softmax'?{...o,stage:4}:o,this.config,ui,(name,t)=>this.weight(name,t));
    ui.row=integer(ui.row,0,scene.C.shape[0]-1);ui.col=integer(ui.col,0,scene.C.shape[1]-1);
    const tabs=tabsFor(o.stage),isVectors=['norm','rope'].includes(scene.kind);
    const operands=scene.kind==='embedding'?[['A',scene.A],['C',scene.C]]:scene.kind==='rope'?[['A',scene.A],['C',scene.C],['B',scene.B],['D',scene.D]]:[['A',scene.A],...(scene.B?[['B',scene.B]]:[]),['C',scene.C]];
    this.root.innerHTML=`<div class="matrix-workbench" data-matrix-stage="${o.stage}">${tabs.length?`<div class="matrix-operation-tabs" role="group" aria-label="当前矩阵运算">${tabs.map(([key,label])=>`<button type="button" data-matrix-tab="${key}" aria-pressed="${ui.tab===key}">${label}</button>`).join('')}</div>`:''}<div class="matrix-equation"><strong>${esc(scene.name)}</strong><small>${esc(scene.note??'选择同一位置，比较真实输入与输出。')}</small></div><div class="matrix-focus"><span>${scene.kind==='embedding'?'词表行与输出分量':'当前输出'}</span><code data-output-coordinate></code><label>行 <input type="number" data-output-row min="0" max="${scene.kind==='embedding'?scene.A.shape[0]-1:scene.C.shape[0]-1}" value="${scene.kind==='embedding'?scene.embeddingId:ui.row}"></label><label>${isVectors?'分量':'列'} <input type="number" data-output-col min="0" max="${scene.C.shape[1]-1}" value="${ui.col}"></label><button type="button" data-inspect-output>检查输出</button><span class="matrix-touch-hint">鼠标拖动概览可框选；触屏可用索引定位</span></div>${o.stage===3&&scene.kind==='multiplication'?`<div class="matrix-focus-switcher" aria-label="矩阵视觉焦点"><button type="button" data-focus-matrix="A">A 输入</button><button type="button" data-focus-matrix="B">B 权重</button><button type="button" data-focus-matrix="C">C 输出</button><button type="button" data-show-calculation>乘加追踪 ↓</button></div>`:''}<div class="operation-matrices ${isVectors?'operation-vectors':''} ${o.stage===3&&scene.kind==='multiplication'?'projection-matrices':''}">${operands.map(([key,source])=>matrixMarkup(key,source,{vector:isVectors||scene.kind==='embedding'&&key==='C'})).join('')}</div><div class="matrix-calculation" data-matrix-calculation aria-live="polite"></div></div>`;
    for(const [key,source] of operands){
      const state=ui.matrices[`${ui.tab??'default'}:${key}`]??={row:0,col:0};
      if(key==='C'){state.row=ui.row;state.col=ui.col;}
      if(key==='A'&&scene.kind==='embedding'){state.row=scene.embeddingId;state.col=ui.col;state.mode='row';}
      const Type=isVectors||scene.kind==='embedding'&&key==='C'?VectorView:source.attention?AttentionHeatmap:MatrixView;
      const view=new Type(this.root.querySelector(`[data-matrix-view="${key}"]`),source,state,(v,meta)=>this.selected(key,v,meta),{tokenLabel:i=>plain(o.tokenById(o.trace.ids[i]))});
      this.views.set(key,view);
    }
    this.selectedObject=selectedKey&&this.views.has(selectedKey)?{key:selectedKey,view:this.views.get(selectedKey)}:null;
    this.emphasize(ui.focused??'C');
    this.align();this.traceReady=this.calculate(epoch);this.restoreScroll();this.views.get('C').focusCell(ui.row,ui.col);
    if(scene.kind==='embedding')this.views.get('A').focusCell(scene.embeddingId,ui.col);
    if(scene.kind==='embedding')scene.C.overview().then(()=>{if(this.active&&epoch===this.generation){this.paintTrace();if(this.selectedObject)this.notify(false);}}).catch(()=>{});
  }
  emphasize(key,scroll=false){
    const strip=this.root.querySelector('.projection-matrices');if(!strip)return;
    this.ui.focused=key;strip.dataset.focus=key;
    for(const [name,view] of this.views){view.root.dataset.focused=String(name===key);view.root.setAttribute('aria-description',name===key?'当前矩阵焦点':'辅助矩阵概览');}
    this.root.querySelectorAll('[data-focus-matrix]').forEach(button=>button.setAttribute('aria-pressed',String(button.dataset.focusMatrix===key)));
    if(scroll){const target=this.views.get(key)?.root;if(target){strip.scrollLeft=target.offsetLeft-strip.firstElementChild.offsetLeft;target.scrollIntoView({block:'nearest',inline:'nearest'});}}
  }
  restoreScroll(){for(const view of this.views.values()){const s=view.state;if(s.scroll){view.scroll.scrollLeft=s.scroll[0];view.scroll.scrollTop=s.scroll[1];}}}
  saveScroll(){for(const view of this.views.values())view.state.scroll=[view.scroll.scrollLeft,view.scroll.scrollTop];}
  align(){
    const s=this.scene,ui=this.ui;
    for(const [key,view] of this.views){
      if(s.kind==='multiplication')view.highlight=key==='A'?{row:ui.row}:key==='B'?{col:ui.col}:null;
      else if(s.kind==='transpose')view.highlight=key==='A'?{row:ui.col,col:ui.row}:{row:ui.row,col:ui.col};
      else view.highlight={row:s.kind==='embedding'&&key==='A'?s.embeddingId:ui.row,col:ui.col};
      if(key==='C'){view.state.row=ui.row;view.state.col=ui.col;view.syncInputs();}
      view.draw();
    }
    this.root.querySelector('[data-output-coordinate]').textContent=s.kind==='embedding'?`E[${s.embeddingId}, ${ui.col}]`:`C[${ui.row}, ${ui.col}] = ${num(s.C.get(ui.row,ui.col))}`;
    this.root.querySelector('[data-output-row]').value=s.kind==='embedding'?s.embeddingId:ui.row;
    this.root.querySelector('[data-output-col]').value=ui.col;
  }
  selected(key,view,{inspect=true}={}){
    if(!this.active)return;
    this.emphasize(key);
    const {scene:s,ui}=this,previousRow=ui.row,previousCol=ui.col;this.selectedObject={key,view};
    if(s.kind==='embedding'&&key==='A'&&view.state.row!==s.embeddingId){ui.embeddingId=view.state.row;ui.col=view.state.col;this.saveScroll();this.mount();this.notify();return;}
    if(s.kind==='multiplication'&&(key==='A'||key==='B')){
      if(key==='A'){ui.row=view.state.row;ui.k=view.state.col;}else{ui.col=view.state.col;ui.k=view.state.row;}
      this.align();this.calculate(this.generation);
    }else if(key==='C'||s.kind==='norm'||s.kind==='rope'||s.kind==='elementwise'||s.kind==='softmax'||s.kind==='transpose'){
      ui.row=integer(s.kind==='transpose'&&key==='A'?view.state.col:view.state.row,0,s.C.shape[0]-1);ui.col=integer(s.kind==='transpose'&&key==='A'?view.state.row:view.state.col,0,s.C.shape[1]-1);
      if(s.kind==='elementwise'||s.kind==='softmax'||s.kind==='norm'||s.kind==='rope')for(const other of this.views.values())other.focusCell(ui.row,ui.col);
      if(s.kind==='transpose'){this.views.get('A').focusCell(ui.col,ui.row);this.views.get('C').focusCell(ui.row,ui.col);}
      this.align();if(key==='C'&&this.trace&&ui.row===previousRow&&ui.col===previousCol)this.paintTrace();else this.calculate(this.generation);
    }
    this.notify(inspect);
  }
  notify(inspect=true){
    const key=this.selectedObject?.key??'C';
    let head=this.o.head;
    if(this.o.stage===3&&this.scene.kind==='multiplication')head=this.ui.tab==='Q'?Math.floor(this.ui.col/this.config.headDim):Math.floor(this.ui.col/this.config.headDim)*(this.config.heads/this.config.kvHeads)+head%(this.config.heads/this.config.kvHeads);
    this.o.head=head;
    const contextKey=`${this.o.stage}:${this.o.layerIndex}:${head}`;
    if(contextKey!==this.contextKey){this.states.delete(this.contextKey);this.states.set(contextKey,this.ui);this.contextKey=contextKey;}
    const position=this.o.stage===9?this.o.trace.ids.length-1:['embedding','norm','rope'].includes(this.scene.kind)?this.o.row:this.ui.row;
    this.o.row=position;this.externalRow=position;
    this.onSelection({kind:'matrix',key,row:this.ui.row,col:this.ui.col,position,head,inspect});
  }
  click(event){
    const button=event.target.closest('button');if(!button||!this.active)return;
    if(button.dataset.focusMatrix!==undefined){event.stopPropagation();this.emphasize(button.dataset.focusMatrix,true);return;}
    if(button.hasAttribute('data-show-calculation')){event.stopPropagation();this.root.querySelector('.matrix-calculation').scrollIntoView({block:'start'});return;}
    if(button.dataset.matrixTab!==undefined){event.stopPropagation();this.saveScroll();const component=this.ui.col%this.config.headDim;this.ui.tab=button.dataset.matrixTab;if(this.o.stage===3)this.ui.col=this.ui.tab==='rope'?component:(this.ui.tab==='Q'?this.o.head:gqaHead(this.o.head,this.config))*this.config.headDim+component;this.selectedObject=null;this.mount();this.notify(false);return;}
    if(button.hasAttribute('data-inspect-output')){event.stopPropagation();this.selectedObject={key:'C',view:this.views.get('C')};this.views.get('C').select(this.ui.row,this.ui.col,true);return;}
    if(button.hasAttribute('data-term-direction')){event.stopPropagation();this.ui.k=integer(this.ui.k+Number(button.dataset.termDirection),0,(this.trace?.n??1)-1);this.paintTrace();this.notify(false);}
  }
  input({target,type}){
    if(!this.active)return;
    if(target.matches('[data-output-row],[data-output-col]')){
      if(type!=='change')return;
      const row=Number(this.root.querySelector('[data-output-row]').value),col=Number(this.root.querySelector('[data-output-col]').value);
      if(this.scene.kind==='embedding'){this.ui.embeddingId=integer(row,0,this.config.vocab-1);this.ui.col=integer(col,0,this.config.width-1);this.saveScroll();this.mount();this.notify(false);}
      else this.views.get('C').select(row,col,true,false);
    }
    if(target.matches('[data-dot-k]')){this.ui.k=integer(target.value,0,(this.trace?.n??1)-1);this.paintTrace();this.notify(false);}
  }
  async calculate(epoch){
    this.trace=null;this.traceError=null;const target=this.root.querySelector('[data-matrix-calculation]');
    if(this.scene.kind==='multiplication'){
      target.innerHTML='<p class="learning-note">正在只读加载当前权重列与完整乘加项…</p>';
      const token=this.traceToken=(this.traceToken??0)+1;
      try{
        const trace=await new MatrixMultiplication(this.scene).trace(this.ui.row,this.ui.col);
        if(!this.active||epoch!==this.generation||token!==this.traceToken)return;
        this.trace=trace;this.ui.k=integer(this.ui.k,0,trace.n-1);this.paintTrace();
      }catch(error){if(epoch===this.generation){this.traceError=error.message;target.textContent=`局部计算读取未完成：${error.message}`;}}
    }else this.paintTrace();
    if(this.active&&epoch===this.generation&&this.selectedObject)this.notify(false);
  }
  paintTrace(){
    const el=this.root.querySelector('[data-matrix-calculation]');if(!el)return;
    const s=this.scene,ui=this.ui,i=ui.row,j=ui.col;
    if(s.kind==='multiplication'){
      if(!this.trace)return;
      const t=this.trace,k=ui.k,start=Math.max(0,Math.min(k-3,t.n-7)),end=Math.min(t.n,start+7);
      el.innerHTML=`<header><strong>C[${i}, ${j}] = Σₖ A[${i},k] × B[k,${j}]${t.bias?' + bias':''}</strong><span>内维度 n = ${t.n} · 完整 ${t.n} 项参与求和</span></header><div class="dot-controls"><button type="button" data-term-direction="-1" ${k===0?'disabled':''}>← 前一项</button><label>k <input data-dot-k type="number" min="0" max="${t.n-1}" value="${k}"></label><input data-dot-k type="range" min="0" max="${t.n-1}" value="${k}" aria-label="累加位置 k"><button type="button" data-term-direction="1" ${k===t.n-1?'disabled':''}>后一项 →</button></div><div class="dot-current"><span>A[${i},${k}] <b>${num(t.left[k])}</b></span><span>× B[${k},${j}] <b>${num(t.right[k])}</b></span><span>本项乘积 <b>${num(t.products[k])}</b></span><span>Σ 到 k=${k} <b>${num(t.prefix[k+1])}</b></span></div><div class="dot-terms-scroll"><table class="dot-terms"><thead><tr><th>k</th><th>A[i,k]</th><th>B[k,j]</th><th>乘积</th><th>累加到 k</th></tr></thead><tbody>${Array.from({length:end-start},(_,p)=>start+p).map(k=>`<tr${k===ui.k?' aria-current="true"':''}><th>${k}</th><td>${num(t.left[k])}</td><td>${num(t.right[k])}</td><td>${num(t.products[k])}</td><td>${num(t.prefix[k+1])}</td></tr>`).join('')}</tbody></table></div><div class="dot-final"><span>完整和 + bias ${num(t.bias)} <b>${num(t.result)}</b></span><span>运行时 C[i,j] <b>${num(t.actual)}</b></span><span>浮点差 ${num(t.difference)}</span></div><details data-full-expression><summary>展开完整 ${t.n} 项表达式（按实际 k 顺序）</summary><pre></pre></details><p class="learning-note">权重按存储行反量化为 Float32。只读逐项和与内核的四路 INT8 累加/缩放顺序可能存在微小浮点差，原始输出始终取运行时记录。</p>`;
      const av=this.views.get('A'),bv=this.views.get('B');
      av.highlight={row:i};bv.highlight={col:j};av.focusCell(i,k);bv.focusCell(k,j);
      return;
    }
    if(s.kind==='norm'){
      const x=s.A.get(0,j),y=s.C.get(0,j),gamma=s.gamma[j];
      el.innerHTML=`<p class="element-equation">y[${j}] = ${num(x)} / ${num(s.record.divisor)} × γ[${j}] ${num(gamma)} = <strong>${num(y)}</strong></p><p class="learning-note">完整均方 ${num(s.record.meanSquare)} · RMS ${num(s.record.rms)} · 实际除数 √(均方 + ε) ${num(s.record.divisor)}。输入与输出窗口共享分量索引。</p>`;return;
    }
    if(s.kind==='rope'){
      const half=this.config.headDim/2,d=j%half;
      el.innerHTML=`<p class="element-equation">Q 配对 [${d}, ${d+half}]：(${num(s.A.get(0,d))}, ${num(s.A.get(0,d+half))}) → (${num(s.C.get(0,d))}, ${num(s.C.get(0,d+half))})</p><p class="element-equation">K 配对 [${d}, ${d+half}]：(${num(s.B.get(0,d))}, ${num(s.B.get(0,d+half))}) → (${num(s.D.get(0,d))}, ${num(s.D.get(0,d+half))})</p>`;return;
    }
    if(s.kind==='embedding'){el.innerHTML=`<p class="element-equation">输出分量 [${j}] = E[Token ID ${s.embeddingId}, ${j}] = <strong>${num(s.C.get(0,j))}</strong></p>`;return;}
    if(s.kind==='transpose'){el.innerHTML=`<p class="element-equation">Kᵀ[${i},${j}] = K[${j},${i}] = <strong>${num(s.C.get(i,j))}</strong></p><p class="learning-note">[${s.A.shape}] → [${s.C.shape}]；不复制或改变原始 K。</p>`;return;}
    if(s.kind==='softmax'){
      const r=s.attention.row(i),start=Math.max(0,j-3),end=Math.min(s.C.shape[1],start+8);
      el.innerHTML=`<p class="element-equation">Query ${i} · max = ${num(r.max)} · Σ exp(s−max) = <strong>${num(r.denominator)}</strong></p><div class="dot-terms-scroll"><table class="dot-terms"><thead><tr><th>Key</th><th>Masked Score</th><th>s − max</th><th>exp(s−max)</th><th>运行时权重</th></tr></thead><tbody>${Array.from({length:end-start},(_,k)=>start+k).map(k=>`<tr${k===j?' aria-current="true"':''}><th>${k}</th><td>${num(r.masked[k])}</td><td>${num(r.masked[k]-r.max)}</td><td>${num(r.exp[k])}</td><td>${num(r.actual[k]??0)}</td></tr>`).join('')}</tbody></table></div><p class="learning-note">Softmax 沿整行计算；分母包含全部可访问 Key。未来位置为 −∞ → exp = 0 → 权重 0。运行时在指数存储和最终概率处写入 Float32。</p>`;return;
    }
    const x=s.A.get(i,j),y=s.B?.get(i,j),z=s.C.get(i,j);
    const relation=s.operator==='scale'?`${num(x)} / √${this.config.headDim}`:s.operator==='mask'?j>i?`${num(x)} + (−∞)`:`${num(x)} + 0`:s.operator==='silu'?`${num(x)} / (1 + exp(−${num(x)}))`:`${num(x)} ${s.operator} ${num(y)}`;
    el.innerHTML=`<p class="element-equation">C[${i},${j}] = ${relation} = <strong>${num(z)}</strong></p>${s.operator==='mask'?`<p class="learning-note">${j>i?'Key 在 Query 之后：被因果 Mask 阻挡，不能泄露未来 Token。':'Key 不晚于 Query：可进入本行 Softmax。'}</p>`:''}`;
  }
  expression(details){if(!this.trace)return;const t=this.trace;details.querySelector('pre').textContent=Array.from({length:t.n},(_,k)=>`k=${k}: ${num(t.left[k])} × ${num(t.right[k])} = ${num(t.products[k])}; 累加 ${num(t.prefix[k+1])}`).join('\n')+`\n+ bias ${num(t.bias)} = ${num(t.result)}\n运行时输出 ${num(t.actual)}`;}
  inspector(){
    if(!this.active||!this.scene)return null;
    const {scene:s,ui}=this,selected=this.selectedObject??{key:'C',view:this.views.get('C')},source=selected.view?.source??s.C,st=selected.view?.state??ui;
    const i=st.row,j=st.col,value=source.get(i,j),meta=source.metadata?.(i,j);
    let body=`<div class="component-value"><small>${esc(source.name)}[${i}, ${j}]</small><b>${num(value)}</b></div><p class="learning-note">${esc(source.dtype)}</p><div class="inspector-operation"><small>计算关系</small><p>${esc(s.name)}</p></div>`;
    if(s.kind==='multiplication'){
      const t=this.trace,k=ui.k;
      body+=`<p class="learning-note">A 第 ${ui.row} 行 × B 第 ${ui.col} 列，完整内维度 ${s.A.shape[1]}。</p>`;
      if(t)body+=`<dl class="detail-pairs inspector-result">${source===s.C?'':pair('真实输出 C[i,j]',num(t.actual))}${pair('完整和 + bias',num(t.result))}${pair('浮点差',num(t.difference))}</dl><details><summary>当前第 ${k} 项与累加过程</summary><dl class="detail-pairs">${pair('当前 k',k)}${pair('A[i,k]',num(t.left[k]))}${pair('B[k,j]',num(t.right[k]))}${pair('本项乘积',num(t.products[k]))}${pair('当前累加',num(t.prefix[k+1]))}</dl><p class="learning-note">${s.B.transposed?'B 是存储权重 W 的转置；B[k,j] 对应 W[j,k]。':'输入与输出均采用当前显示的行列索引。'}</p></details>`;
    }
    if(s.attention&&s.kind!=='transpose'){
      const qi=integer(ui.row,0,this.o.trace.ids.length-1),kj=integer(s.kind==='multiplication'&&this.o.stage===5?ui.k:ui.col,0,this.o.trace.ids.length-1),r=s.attention.row(qi);
      body+=`<dl class="detail-pairs">${pair('Query Token',`${qi} · ${plain(this.o.tokenById(this.o.trace.ids[qi]))}`)}${pair('Key Token',`${kj} · ${plain(this.o.tokenById(this.o.trace.ids[kj]))}`)}${pair('GQA',`Q${this.o.head+1} → K${s.attention.kv+1}/V${s.attention.kv+1}`)}${pair('Mask 状态',kj>qi?'未来位置 · −∞ → 权重 0':'可访问')}${pair('Softmax 权重',num(r.actual[kj]??0))}</dl><details><summary>Score、Mask 与归一化来源</summary><dl class="detail-pairs">${pair('点积 Q·K',num(r.raw[kj]))}${pair(`缩放 ÷√${this.config.headDim}`,num(r.scaled[kj]))}${pair('Mask 后',num(r.masked[kj]))}${pair('整行权重和',num(Array.from(r.actual).reduce((a,b)=>a+b,0)))}</dl><p class="learning-note">Q 行 ${qi} 与 K 行 ${kj} 均为 [${this.config.headDim}]；Q 使用查询头，K 使用对应共享 KV 头。</p><pre class="matrix-inspector-vector">Q: ${Array.from({length:this.config.headDim},(_,d)=>num(s.attention.Q.get(qi,d))).join(' · ')}\nK: ${Array.from({length:this.config.headDim},(_,d)=>num(s.attention.K.get(kj,d))).join(' · ')}</pre><p class="learning-note">行最大值 ${num(r.max)}；完整指数分母 ${num(r.denominator)}；所选指数 ${num(r.exp[kj])}。</p></details>`;
    }
    body+=`<details class="matrix-element-metadata"><summary>Shape、索引与数据类型</summary><dl class="detail-pairs">${pair('完整 Shape',`[${source.shape}]`)}${pair('行 / 列',`${i} / ${j}`)}${pair('数值类型',source.dtype)}</dl></details>`;
    if(meta)body+=`<details><summary>INT8 存储与有效权重</summary><dl class="detail-pairs">${pair('存储坐标',`[${meta.storedRow}, ${meta.storedCol}]`)}${pair('INT8',meta.quantized)}${pair('逐行 scale',num(meta.scale))}${pair('反量化 Float32',num(meta.value))}</dl><p class="learning-note">显示的有效数值 = Float32(INT8 × scale)；与量化整数明确区分。</p></details>`;
    if(st.selection)body+=`<p class="learning-note">框选起点 [${st.selection.row}, ${st.selection.col}]，Shape [${st.selection.rows}, ${st.selection.cols}]。</p>`;
    return {title:`${source.name} · [${i}, ${j}]`,body};
  }
}
export const createMatrixWorkbench=options=>new WorkbenchMatrices(options);
