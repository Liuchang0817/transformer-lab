// Stage 05 adapter. Reuses the unmodified matrix engine and recorded tensors.
import {ATTENTION_COURSE,ATTENTION_QUESTIONS,attentionPlan} from './attention-course.js';
import {createMatrixWorkbench} from './matrix-workbench.js';
import {MatrixView,matrixMarkup,escapeHTML as esc,numberLabel as num} from './matrix-view.js';
import {attentionMatrices,integer,matrix} from './tensor-data.js';
import {createGuidedAttention,GUIDED_CSS} from './attention-guided.js';

const css=`.central-workspace:has(.attention-lesson) .stage-guidance{position:sticky;top:0;z-index:3;background:#fff;box-shadow:0 5px 8px -8px #657187;padding:8px 10px;margin-top:0}.attention-lesson .attention-context{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px}.attention-lesson .attention-context button,.attention-lesson select{min-height:36px;padding:5px 9px;border:1px solid #d9dfe8;background:white;border-radius:4px;font-size:13px}.attention-lesson button[aria-pressed=true]{background:#f0edff;color:#4937a0;border-color:#a79add}.attention-lesson .attention-context small{color:#657187}.attention-lesson h2{font-size:19px;margin:12px 0 8px}.attention-lesson .attention-meaning{font-size:14px;line-height:1.9;margin:8px 0 16px;overflow-wrap:anywhere}.attention-lesson .attention-fact{font:13px/1.9 Consolas,monospace;color:#40546a;border-left:2px solid #a698d0;padding:6px 10px;margin:10px 0}.attention-lesson .attention-review{font-size:14px;line-height:1.9;margin-block:12px}.attention-lesson .attention-review summary{cursor:pointer}.attention-lesson .attention-explore{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px}.attention-lesson .attention-explore button{padding:8px;border:1px solid #d9dfe8;background:white;border-radius:4px}.attention-lesson .attention-qkv{grid-template-columns:repeat(3,minmax(0,1fr))}@media(max-width:760px){.attention-lesson .attention-qkv{grid-template-columns:repeat(3,minmax(270px,82vw))}.attention-lesson .attention-meaning{font-size:13px}.attention-lesson h2{font-size:18px}}`;

// Presentation-only names. Never alter source tensors, trace arrays or arithmetic.
export function attentionProjectionText(config,T,head){
  const d=config.headDim,kv=Math.floor(head/(config.heads/config.kvHeads));
  const q=config.tensors.q_proj[0],k=config.tensors.k_proj[0],v=config.tensors.v_proj[0];
  return `完整 Q 投影 [T,${q}] = ${config.heads} 个 Query Heads × ${d} 维；完整 K 投影 [T,${k}]、V 投影 [T,${v}] = 各 ${config.kvHeads} 个 KV Heads × ${d} 维。当前 T=${T}。下图不是完整投影，而是选中 Query Head 的 Q 切片 [T,${d}]（完整 Q 的列 ${head*d}–${(head+1)*d-1}）及共享 KV Head 的 K/V 切片 [T,${d}]（完整 K/V 的列 ${kv*d}–${(kv+1)*d-1}）。`;
}
export function attentionSemanticText(text,mode){
  if(!['score','aggregate'].includes(mode))return text;
  const parts=x=>x.split(',').map(s=>s.trim());
  return text.replace(/([ABC])\[([^\]]+)\]/g,(_,name,indices)=>{
    let [a,b]=parts(indices);
    if(mode==='score')return name==='A'?`Q[${a},${b}]`:name==='B'?`K[${b},${a}]`:`Score[${a},${b}]`;
    if(b==='j')b='d';
    return `${name==='B'?'V':name==='C'?'O':'A'}[${a},${b}]`;
  }).replace(/A 第 (\d+) 行 × B 第 (\d+) 列/g,(_,i,j)=>mode==='score'?`Q 第 ${i} 行 × K 第 ${j} 行（即 Kᵀ 第 ${j} 列）`:`Attention Weight 第 ${i} 行 × V 第 ${j} 列`)
    .replace('完整和 + bias 0','完整局部复算和')
    .replace('权重按存储行反量化为 Float32。只读逐项和与内核的四路 INT8 累加/缩放顺序可能存在微小浮点差，原始输出始终取运行时记录。',mode==='score'?'输入是运行时 Q/K 的 Float32 单头切片；QKᵀ 是只读点积复算，原始数值保持不变。':'输入是运行时 Attention Weight 与 Value；局部逐项求和可能与内核舍入顺序存在微小差异，最终 O 始终取运行时 H。');
}

export function createAttentionLesson({root,request,onContext,onInterrupt,onSelect}){
  let guided,exploring=false,shell,native,options,config,active=false,query,head,key=0,dim=0,externalPosition,version=0,current=attentionPlan(0),freeTab='softmax',extraViews=[],selectedDetail=null,comparison=null,style;
  const clearExtra=()=>{for(const v of extraViews)v.dispose();extraViews=[];};
  const context=()=>({...options,head,row:query});
  const att=()=>attentionMatrices(options.rows,options.layerIndex,head,config,options.trace.ids.length);
  const adapter={
    get active(){return active;},get ui(){return native?.ui;},
    update(o,c,step=0){
      const changed=options&&(options.layerIndex!==o.layerIndex||options.roundIndex!==o.roundIndex||options.trace.logits!==o.trace.logits);
      options=o;config=c;
      if(!active||changed||step===0)current=attentionPlan(step);
      if(!o.lesson?.tokens.length||!c||o.rows.length<o.trace.ids.length){adapter.dispose();root.innerHTML='<p>正在等待真实 Tokenizer 与前向记录；不使用示例权重补齐。</p>';return;}
      if(!active){
        root.innerHTML='<section class="attention-lesson"><div class="attention-context"></div><h2 data-attention-title></h2><p class="attention-meaning"></p><div class="attention-fact" aria-live="polite"></div><div class="attention-explore" hidden></div><div class="attention-native"></div><div class="attention-review"></div></section>';
        shell=root.querySelector('.attention-lesson');active=true;
        style=root.ownerDocument.createElement('style');style.textContent=css+GUIDED_CSS;root.ownerDocument.head.append(style);
        native=createMatrixWorkbench({root:shell.querySelector('.attention-native'),request,onTeachingInterrupt(){onInterrupt();},onSelection(selection){
          if(selection.inspect!==false){if(native.scene.kind!=='transpose')query=native.ui.row;if(native.o.stage===5){dim=native.ui.col;key=native.ui.k;}else if(native.scene.kind!=='transpose')key=native.ui.col;}
          selectedDetail=null;if(selection.inspect!==false){adapter.contextBar();onSelect();}adapter.facts();
        }});
        guided=createGuidedAttention({root:shell.querySelector('.attention-native'),onSelect,onInterrupt,onHead(value){head=integer(value,0,config.heads-1);selectedDetail=null;adapter.contextBar();onContext();}});
        const syncManualSelection=()=>{
          if(!native.active)return;
          if(native.scene.kind!=='transpose')query=native.ui.row;
          if(native.o.stage===5){dim=native.ui.col;key=native.ui.k;}else if(native.scene.kind!=='transpose')key=native.ui.col;
          adapter.contextBar();adapter.facts();
        };
        shell.querySelector('.attention-native').addEventListener('change',syncManualSelection);
        shell.querySelector('.attention-native').addEventListener('input',event=>{if(event.target.matches('[data-dot-k]'))syncManualSelection();});
        const originalTrace=native.paintTrace.bind(native),originalExpression=native.expression.bind(native);
        native.paintTrace=()=>{originalTrace();adapter.semantics();};
        native.expression=details=>{originalExpression(details);adapter.semantics();};
        shell.addEventListener('click',event=>{
          const button=event.target.closest('button');if(!button)return;event.stopPropagation();
          if(button.hasAttribute('data-attention-inspect'))onSelect();
          if(button.hasAttribute('data-attention-mode')){exploring=!exploring;adapter.contextBar();onContext();}
          if(button.dataset.attentionToken!==undefined){query=+button.dataset.attentionToken;selectedDetail=null;adapter.contextBar();onContext();}
          if(button.dataset.attentionTab){freeTab=button.dataset.attentionTab;onContext();}
          if(button.hasAttribute('data-attention-compare')){const a=att();comparison={query,head,layer:options.layerIndex,round:options.roundIndex,weights:Float32Array.from(a.row(query).actual)};adapter.facts();}
        });
        shell.addEventListener('change',event=>{if(event.target.hasAttribute('data-attention-token-choice')){query=+event.target.value;adapter.contextBar();onContext();}if(event.target.hasAttribute('data-attention-head')){head=+event.target.value;selectedDetail=null;adapter.contextBar();onContext();}});
      }
      if(externalPosition!==o.row||o.embeddedAttention){query=o.embeddedAttention?o.row:o.lesson.tokens.some(t=>t.position===o.row)?o.row:o.lesson.tokens[0].position;externalPosition=o.row;}
      if(o.embeddedAttention){exploring=false;head=o.head;key=o.attentionSelection?.key??key;dim=o.attentionSelection?.dim??dim;}
      head=integer(head??o.head,0,c.heads-1);query=integer(query,0,o.trace.ids.length-1);
      adapter.contextBar();
      // A render caused by depth/inspector changes must preserve the same Canvas.
      if(step===0||changed||!native.active&&!extraViews.length)adapter.mount(current);
    },
    contextBar(){
      const kv=Math.floor(head/(config.heads/config.kvHeads));
      const box=shell.querySelector('.attention-context');
      box.innerHTML=`<span class="attention-case">你叫什么名字</span><span class="attention-token-strip" aria-label="真实 Token 序列">${options.lesson.tokens.map(t=>`<button type="button" data-attention-token="${t.position}" aria-pressed="${t.position===query}" title="真实 ID ${t.id} · 序列位置 ${t.position}">${esc(t.label)}</button>`).join('')}</span><label class="attention-token-select">追踪 Token <select data-attention-token-choice title="只追踪已有真实数据，不改变下方真实生成的位置">${options.lesson.tokens.some(t=>t.position===query)?'':`<option value="${query}" selected>上下文 Token · 位置 ${query} · ID ${options.trace.ids[query]}</option>`}${options.lesson.tokens.map(t=>`<option value="${t.position}" ${query===t.position?'selected':''}>${esc(t.label)} · 位置 ${t.position} · ID ${t.id}</option>`).join('')}</select></label><label>Head <select data-attention-head>${Array.from({length:config.heads},(_,h)=>`<option value="${h}" ${h===head?'selected':''}>Q${h+1} → KV${Math.floor(h/(config.heads/config.kvHeads))+1}</option>`).join('')}</select></label><button type="button" data-attention-inspect>上下文</button><button type="button" data-attention-mode>${exploring?'返回引导':'自由探索'}</button>`;

      if(!exploring&&current.lesson===1)box.insertAdjacentHTML('afterbegin',`<h2 class="qkv-page-title">Attention · 1/6 · ${esc(current.title)}</h2>`);
      if(!exploring&&current.lesson===2)box.insertAdjacentHTML('afterbegin',`<h2 class="score-page-title">Attention · 2/6 · ${esc(current.title)}</h2>`);
      if(!exploring&&current.lesson===4)box.insertAdjacentHTML('afterbegin',`<h2 class="softmax-page-title">Attention · 4/6 · ${esc(current.title)}</h2>`);
      if(!exploring&&current.lesson===5)box.insertAdjacentHTML('afterbegin',`<h2 class="value-page-title">Attention · 5/6 · ${esc(current.title)}</h2>`);
      if(!exploring&&current.lesson===6)box.insertAdjacentHTML('afterbegin',`<h2 class="heads-page-title">Attention · 6/6 · ${esc(current.title)}</h2>`);
    },
    mount(plan){
      clearExtra();if(guided&&shell.dataset.mode==='guided'){key=guided.selectedKey;dim=guided.dimension;}guided?.dispose();selectedDetail=null;
      shell.dataset.mode=exploring?'explore':'guided';
      adapter.contextBar();
      if(!exploring){
        const layer=options.rows[query].layers[options.layerIndex],d=config.headDim,kv=Math.floor(head/(config.heads/config.kvHeads));
        const projection=plan.lesson===1?{input:layer.rms1.out,Q:layer.qRaw.subarray(head*d,(head+1)*d),K:layer.kRaw.subarray(kv*d,(kv+1)*d),V:layer.v.subarray(kv*d,(kv+1)*d)}:null;
        native.dispose();guided.mount({plan,a:att(),projection,record:plan.lesson===6?layer:null,query,head,c:config,key,dim,lesson:options.lesson,ids:options.trace.ids,tokenById:options.tokenById,embeddedAttention:options.embeddedAttention});
        if(options.embeddedAttention&&plan.lesson===6)shell.querySelector('.mh-parallel h3').textContent=`① ${config.heads} 个 Query Heads 的已记录输出`;
        shell.dataset.attentionQuery=query;shell.dataset.attentionSelectedHead=head;shell.dataset.attentionLesson=plan.lesson;return;
      }
      const tab=freeTab,area=shell.querySelector('.attention-native'),a=att(),T=options.trace.ids.length;
      const meanings=plan.lesson===1?'先选择一个正文 Token。观察它在上下文中的位置：这个位置怎样从其他位置读取信息？本课会把“比较相关程度”和“按比例汇总内容”逐步拆开。':tab==='qkv'?`${attentionProjectionText(config,T,head)} 行 = 完整序列位置（包含聊天模板）；列 = 头内特征维度。一个元素是一个位置的一项实数特征。Query Head ${head+1} 对应共享 KV Head ${a.kv+1}。`:tab==='aggregate'?`A 的行 = Query，列 = Key；V 的行 = 同一个 Key 位置，列 = 内容特征。[${T},${T}] × [${T},${config.headDim}] → [${T},${config.headDim}]。输出每行仍属于一个 Query。`:tab==='transpose'?`K 的行是位置、列是特征；Kᵀ 的行是特征、列是位置。[${T},${config.headDim}] 转成 [${config.headDim},${T}]，让点积的特征轴对齐。`:`Score / Attention 的行 = Query 位置，列 = Key 位置。Q [${T},${config.headDim}] × Kᵀ [${config.headDim},${T}] → [${T},${T}]：${T} 个查询各比较 ${T} 个键，所以是 T×T，不是特征×特征。dₖ=${config.headDim}。`;
      shell.querySelector('[data-attention-title]').textContent='完整矩阵 · 自由探索';
      shell.querySelector('.attention-meaning').textContent=meanings+` 正文只有 ${options.lesson.tokens.length} 个真实 Token，完整上下文 T=${T} 还包括模板和当前轮已有回答；Token 不等于汉字。`;
      const explore=shell.querySelector('.attention-explore');explore.hidden=false;
      explore.innerHTML=exploring?[['qkvfull','完整 Q/K/V'],['score','匹配分数'],['scale','缩放'],['mask','Mask'],['softmax','Attention 权重'],['aggregate','A×V 单头输出'],['heads-output','完整多头输出']].map(([k,label])=>`<button type="button" data-attention-tab="${k}" aria-pressed="${tab===k}">${label}</button>`).join('')+'<button type="button" data-attention-compare>保存当前分布作对照</button>':'';
      const review=shell.querySelector('.attention-review');review.innerHTML=plan.lesson>=8?`<p>Q、K → QKᵀ → Scale → Mask → Softmax → Attention Weight × V → Attention Output</p><details><summary>先用自己的话回答 7 个问题，再展开核对</summary>${ATTENTION_QUESTIONS.map(([q,answer])=>`<details><summary>${esc(q)}</summary><p>${esc(answer)}</p></details>`).join('')}</details>`:'';
      if(tab==='qkvfull'||tab==='heads-output'){
        const T=options.trace.ids.length,row=i=>options.rows[i].layers[options.layerIndex];
        const fields=tab==='heads-output'?[['H','mixed']]:[['Q','qRaw'],['K','kRaw'],['V','v']];
        for(const [name,field]of fields)a[name]=matrix({id:'full-'+name,name:name==='H'?'完整多头 Attention Output · 拼接后 / 输出投影前':`完整 ${name} 投影${name==='V'?'':' · RoPE 前'}`,shape:[T,row(0)[field].length],get:(i,j)=>row(i)[field][j]});
        native.dispose();area.innerHTML=`<div class="operation-matrices attention-qkv" style="${fields.length===1?'grid-template-columns:minmax(0,1fr)':''}">${fields.map(([name])=>[name,a[name]]).map(([k,s])=>matrixMarkup(k,{...s,name:s.name})).join('')}</div>`;
        for(const [name,source]of fields.map(([name])=>[name,a[name]])){const view=new MatrixView(area.querySelector(`[data-matrix-view="${name}"]`),source,{row:query,col:dim},v=>{selectedDetail={title:`${name}[${v.state.row},${v.state.col}]`,body:`<div class="component-value"><small>真实完整 ${name} ${name==='H'?'多头输出':'投影特征'}</small><b>${num(source.get(v.state.row,v.state.col))}</b></div><p>行 ${v.state.row} = 序列位置；列 ${v.state.col} = 头内特征。完整${name==='H'?'多头输出':'投影'} Shape [${source.shape}]。全局列索引 ${v.state.col}，所属 Head ${Math.floor(v.state.col/config.headDim)+1}。</p>`};onSelect();},{tokenLabel:i=>String(options.tokenById(options.trace.ids[i])).replace(/<[^>]+>/g,'')});view.highlight={row:query};view.focusCell(query,dim);extraViews.push(view);}
      }else{
        const o={...context(),stage:tab==='aggregate'?5:4};native.update(o,config);
        native.ui.tab=tab;native.ui.row=query;native.ui.col=tab==='aggregate'?integer(dim,0,config.headDim-1):integer(key,0,T-1);native.ui.k=key;
        native.mount();
      }
      adapter.facts();
    },
    async prepare(plan){
      const token=++version;current=plan;
      if(plan.lesson===5&&plan.effect==='mask')key=Math.min(query+1,options.trace.ids.length-1);
      if(plan.lesson===7&&plan.effect==='weights')key=Math.max(0,query-3);
      if(!active)throw new Error('Attention 的真实数据尚未就绪');
      adapter.mount(plan);
      if(!exploring)return {detail:plan.result};
      if(!extraViews.length){
        const tab=freeTab;
        const local={...plan,stage:tab==='aggregate'?5:4,tab};
        // State belongs exclusively to this Attention adapter, not stage 06.
        native.lessonAnchor={row:query,col:tab==='aggregate'?dim:key,k:key,position:query};
        await native.prepareTeaching(local);if(token!==version)throw new Error('Attention 教学上下文已切换');
        adapter.localPlan=local;
        if(['products','accumulate'].includes(plan.effect)){const viewport=root.closest?.('.visualization-scroll'),guide=viewport?.querySelector('.stage-guidance');if(viewport&&guide)viewport.scrollTop=Math.max(0,viewport.scrollTop-guide.offsetHeight);}
      }
      // Keep the existing three-part explanation visible above the live matrices.
      if(plan.lesson<=2||plan.lesson===8||exploring)root.closest?.('.visualization-scroll')?.scrollTo({top:0});
      return {detail:plan.result};
    },
    // Kept as an adapter contract; Attention never starts a playback timeline.
    paint(){},
    semantics(){
      if(!native?.active||native.scene.kind!=='multiplication')return;
      const mode=native.o.stage===5?'aggregate':'score',area=shell.querySelector('.attention-native');
      for(const el of area.querySelectorAll('.matrix-calculation,.matrix-focus code,.matrix-lesson-readout')){
        const walker=root.ownerDocument.createTreeWalker(el,4);let node;while((node=walker.nextNode()))node.nodeValue=attentionSemanticText(node.nodeValue,mode);
      }
      const titles=mode==='score'?{A:`Q · Query Head ${head+1} 单头切片`,B:`Kᵀ · 共享 KV Head ${att().kv+1} 单头切片转置`,C:'Score · 匹配分数'}:{A:'Attention Weight · A',B:`V · 共享 KV Head ${att().kv+1} 单头切片`,C:'O · 单头 Attention Output（运行时 H）'};
      for(const [key,title]of Object.entries(titles)){const el=area.querySelector(`[data-matrix-view="${key}"] .matrix-header strong`);if(el)el.textContent=title;}
    },
    facts(){
      if(!active||!options.rows.length||!exploring)return;
      const a=att(),q=native?.active&&native.scene.kind!=='transpose'?native.ui.row:query,j=integer(native?.active&&native.o.stage===5?native.ui.k:key,0,options.trace.ids.length-1),r=a.row(q),sum=Array.from(r.actual).reduce((x,y)=>x+y,0),fact=shell.querySelector('.attention-fact');
      const prefix=`追踪位置 ${q} · Q${head+1} → 共享 KV${a.kv+1}。`;
      fact.textContent=prefix+`Query ${q} / Key ${j}：点积 ${num(r.raw[j])} → 缩放 ${num(r.scaled[j])} → Mask ${num(r.masked[j])} → 运行时权重 ${num(r.actual[j]??0)}；本行权重和 ${num(sum)}。`;

      if(comparison){const same=comparison.head===head&&comparison.layer===options.layerIndex&&comparison.round===options.roundIndex;fact.textContent+=same?` 对照 Query ${comparison.query} 与 Query ${q}，Key ${j} 的权重：${num(comparison.weights[j]??0)} → ${num(r.actual[j]??0)}（同层、同头、同轮）。`:' 对照已保留；Layer、Head 或轮次不同，请重新保存后比较。';}
      shell.dataset.attentionQuery=query;shell.dataset.attentionSelectedHead=head;shell.dataset.attentionLesson=current.lesson;
    },
    clear(){version++;guided?.clear();if(native?.active)native.clearTeaching(false);for(const v of extraViews){v.teaching=null;v.draw();}adapter.localPlan=null;},
    context(o){return active?{...o,row:query,head,explorer:{...o.explorer,keyPosition:key}}:o;},
    snapshot(){return {row:query,head,key:!exploring&&guided?guided.selectedKey:key,dim:!exploring&&guided?guided.dimension:dim,exploring};},
    restore(s){query=s.row;head=s.head;key=s.key;dim=s.dim;externalPosition=s.row;exploring=Boolean(s.exploring);},
    inspector(tab='details'){
      if(!exploring){if(tab==='math')return {title:'当前环节的计算关系',body:`<p class="element-equation">${esc(guided.formula)}</p><p>${esc(current.why)}</p><p>${esc(current.result)}</p><details><summary>完整投影与单头维度</summary><p>${esc(attentionProjectionText(config,options.trace.ids.length,head))}</p></details>`};if(guided?.detail)return guided.detail;return {title:'当前 Attention 环节',body:`<p>${esc(current.action)}</p><p>${esc(current.why)}</p><p>${esc(current.result)}</p><p>${esc(attentionProjectionText(config,options.trace.ids.length,head))}</p>`};}
      if(tab==='math'){
        const mode=freeTab,T=options.trace.ids.length,d=config.headDim;
        const formula=mode==='heads-output'?`完整多头输出 = concat(H₁…H${config.heads})；[${T},${config.width}]，尚未执行输出投影`:mode==='qkvfull'?'Q⁰ = XWqᵀ + bq；K⁰ = XWkᵀ + bk；V = XWvᵀ + bv':mode==='aggregate'?`O[i,d] = Σₖ A[i,k] × V[k,d]；[${T},${T}] × [${T},${d}] → [${T},${d}]`:mode==='softmax'?'A[i,j] = exp(s[i,j] − max(s[i,:])) / Σₖ exp(s[i,k] − max(s[i,:]))':mode==='mask'?'s[i,j] = scaled[i,j] + (j > i ? −∞ : 0)':mode==='scale'?`scaled[i,j] = (Σₖ Q[i,k] × K[j,k]) / √${d}`:`Score[i,j] = Σₖ Q[i,k] × K[j,k]；[${T},${d}] × [${d},${T}] → [${T},${T}]`;
        return {title:'当前 Attention 计算关系',body:`<p class="element-equation">${esc(formula)}</p><p>当前为 ${esc(mode)} 的完整矩阵自由探索；索引与形状以当前矩阵为准。</p><p>Query ${query} · Q${head+1} → KV${Math.floor(head/(config.heads/config.kvHeads))+1}。只读查看，不改变模型输出。</p>`};
      }
      const detail=selectedDetail??native?.inspector();
      if(detail&&native?.active&&native.scene.kind==='multiplication'){const mode=native.o.stage===5?'aggregate':'score';return {...detail,title:attentionSemanticText(detail.title,mode),body:attentionSemanticText(detail.body,mode)};}
      return detail;
    },
    dispose(){adapter.clear();guided?.dispose();native?.dispose();clearExtra();style?.remove();style=null;active=false;shell=null;},
  };
  return adapter;
}
