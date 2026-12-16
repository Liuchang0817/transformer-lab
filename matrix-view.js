import {bounds, integer, overview} from './tensor-data.js';
export const escapeHTML = x => String(x ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export const numberLabel = x => Number.isFinite(x) ? Number(x.toPrecision(6)).toString() : x === -Infinity ? '−∞' : '读取中';
const compact = x => Number.isFinite(x) ? Math.abs(x) < .0001 && x !== 0 ? x.toExponential(1) : Number(x.toPrecision(4)).toString() : x === -Infinity ? '−∞' : '…';
// Diverging signs, neutral exact zero, and a separate loading/Mask treatment.
// Square-root color intensity improves small-value visibility; values stay intact.
const intensity = (x, extent) => Math.sqrt(Math.min(1,Math.abs(x)/(extent||1)));
const color = (x, extent, probability = false) => x===-Infinity?'#cbd2dc':!Number.isFinite(x)?'#fff5cf':x===0?'#f8fafc':`rgba(${probability?'29,117,78':x<0?'31,100,173':'188,76,29'},${.16+.82*intensity(x,extent)})`;

export class RemoteMatrix {
  constructor({id, name, shape, storedShape, tensor, layer, transposed = false, request}) {
    Object.assign(this,{id,name,shape,storedShape,tensor,layer,transposed,request,dtype:'INT8 存储 → 反量化 Float32',remote:true,tiles:new Map(),columns:new Map()});
  }
  async overview() {
    this.overviewPromise ??= this.request({name:this.tensor,layer:this.layer,transposed:this.transposed,mode:'overview'}).catch(error=>{this.overviewPromise=null;throw error;});
    return this.overviewPromise;
  }
  async tile(row,col) {
    row=Math.floor(row/32)*32; col=Math.floor(col/32)*32;
    const key=`${row}:${col}`;
    if(!this.tiles.has(key)){
      const entry={promise:null,data:null};
      entry.promise=this.request({name:this.tensor,layer:this.layer,transposed:this.transposed,row,col,rows:Math.min(32,this.shape[0]-row),cols:Math.min(32,this.shape[1]-col)}).then(data=>entry.data=data).catch(error=>{this.tiles.delete(key);throw error;});
      if(this.tiles.size>=32)this.tiles.delete(this.tiles.keys().next().value);
      this.tiles.set(key,entry);
    }
    return this.tiles.get(key).promise;
  }
  async ensure(range) {
    const r=bounds(this,range),requests=[];
    for(let i=Math.floor(r.row/32)*32;i<r.row+r.rows;i+=32)for(let j=Math.floor(r.col/32)*32;j<r.col+r.cols;j+=32)requests.push(this.tile(i,j));
    await Promise.all(requests);
  }
  metadata(i,j){
    const data=this.tiles.get(`${Math.floor(i/32)*32}:${Math.floor(j/32)*32}`)?.data;
    if(!data)return null;
    const p=(i-data.row)*data.cols+j-data.col;
    return {value:data.values[p],quantized:data.quantized[p],scale:data.scales[p],storedRow:this.transposed?j:i,storedCol:this.transposed?i:j};
  }
  get(i,j){return this.metadata(i,j)?.value??NaN;}
  async column(j){
    if(!this.columns.has(j)){
      if(this.columns.size>=8)this.columns.delete(this.columns.keys().next().value);
      this.columns.set(j,this.request({name:this.tensor,layer:this.layer,transposed:this.transposed,row:0,col:j,rows:this.shape[0],cols:1}).catch(error=>{this.columns.delete(j);throw error;}));
    }
    return this.columns.get(j);
  }
  async row(i){return this.request({name:this.tensor,layer:this.layer,transposed:this.transposed,row:i,col:0,rows:1,cols:this.shape[1]});}
}

export function matrixMarkup(key, source, {vector = false} = {}) {
  const shape=vector?`[${source.shape[1]}]`:`[${source.shape.join(', ')}]`;
  return `<section class="matrix-view ${vector?'vector-view':''}" data-matrix-view="${escapeHTML(key)}" aria-label="${escapeHTML(source.name)} ${shape}">
    <header class="matrix-header"><strong>${escapeHTML(source.name)}</strong><code>${shape}</code><small>${escapeHTML(source.dtype)}</small><small data-matrix-teaching-note hidden></small></header>
    <canvas class="matrix-overview" tabindex="0" role="img" aria-label="${escapeHTML(source.name)} 完整${vector?'向量':'矩阵'}概览；方向键移动选中元素"></canvas>
    <div class="matrix-legend ${source.probability?'probability-legend':''}" title="颜色强度按 √(|值|/色标) 增强，真实数值不变"><span class="legend-negative">负值</span><span class="legend-zero">0</span><span class="legend-positive">${source.probability?'概率':'正值'}</span>${source.causal?'<span class="legend-mask">Mask</span>':''}<span class="legend-selection">选中</span><small data-overview-status>正在读取完整结构…</small></div>
    <div class="matrix-controls"><label>${vector?'':'行 '}<input data-matrix-row type="number" min="0" max="${source.shape[0]-1}" value="0" aria-label="${escapeHTML(source.name)} 行索引" ${vector?'hidden':''}></label><label>${vector?'分量':'列'} <input data-matrix-col type="number" min="0" max="${source.shape[1]-1}" value="0" aria-label="${escapeHTML(source.name)} ${vector?'分量':'列索引'}"></label><select data-selection-mode aria-label="选择方式" ${vector?'hidden':''}><option value="cell">元素</option><option value="row">整行</option><option value="column">整列</option></select><button type="button" data-zoom-selection>放大选择</button><button type="button" data-reset-region>全范围</button><label>缩放 <select data-matrix-zoom><option value="1">1×</option><option value="1.5">1.5×</option><option value="2">2×</option><option value="3">3×</option></select></label></div>
    <div class="matrix-scroll"><div class="matrix-extent"><canvas class="matrix-detail" tabindex="0" role="img" aria-label="${escapeHTML(source.name)} 局部真实数值；可滚动或使用方向键选择"></canvas></div></div>
    <output class="matrix-range" aria-live="polite"></output>
  </section>`;
}

// One canvas for the full overview and one for a virtualized numeric window.
// Even a 151936 × 896 embedding matrix creates no DOM cells.
export class MatrixView {
  constructor(root, source, state, onSelect, {vector=false, highlight=null, tokenLabel=null}={}) {
    Object.assign(this,{root,source,state,onSelect,vector,highlight,tokenLabel,disposed:false,epoch:0});
    const [m,n]=source.shape;
    state.row=integer(state.row,0,m-1);state.col=integer(state.col,0,n-1);state.zoom??=1;state.region??={row:0,col:0,rows:m,cols:n};
    this.abort=new AbortController();const options={signal:this.abort.signal};
    this.full=root.querySelector('.matrix-overview');this.detail=root.querySelector('.matrix-detail');this.scroll=root.querySelector('.matrix-scroll');
    root.addEventListener('change',event=>this.change(event),options);
    root.addEventListener('click',event=>{if(event.target.closest('[data-zoom-selection]'))this.zoomSelection();if(event.target.closest('[data-reset-region]')){state.region={row:0,col:0,rows:m,cols:n};this.scroll.scrollTo(0,0);this.draw();}},options);
    this.scroll.addEventListener('scroll',()=>this.schedule(),options);
    for(const canvas of [this.full,this.detail]){
      canvas.addEventListener('pointerdown',event=>this.pointerDown(event,canvas),options);
      canvas.addEventListener('pointerup',event=>this.pointerUp(event,canvas),options);
      canvas.addEventListener('pointermove',event=>{
        if(!this.drag||event.pointerType!=='mouse'||Math.hypot(event.clientX-this.drag.x,event.clientY-this.drag.y)<8)return;
        const end=this.hit(event,canvas),start=this.drag;
        this.state.selection={row:Math.min(start.row,end.row),col:Math.min(start.col,end.col),rows:Math.abs(start.row-end.row)+1,cols:Math.abs(start.col-end.col)+1};this.state.mode='region';this.draw();
      },options);
      canvas.addEventListener('pointercancel',()=>{this.drag=null;},options);
      canvas.addEventListener('keydown',event=>{
        if(!['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(event.key))return;
        event.preventDefault();this.select(state.row+(event.key==='ArrowDown'?1:event.key==='ArrowUp'?-1:0),state.col+(event.key==='ArrowRight'?1:event.key==='ArrowLeft'?-1:0),true);
      },options);
    }
    this.resize=new ResizeObserver(()=>this.schedule());this.resize.observe(root);
    this.syncInputs();this.draw();
    Promise.resolve().then(()=>source.remote?source.overview():overview(source)).then(data=>{if(!this.disposed){this.overviewData=data;this.draw();}}).catch(error=>this.error(error));
  }
  dispose(){this.disposed=true;this.epoch++;this.abort.abort();this.resize.disconnect();if(this.frame)cancelAnimationFrame(this.frame);}
  error(error){if(!this.disposed)this.root.querySelector('[data-overview-status]').textContent=`读取失败：${error.message}；切换阶段可重试`;}
  syncInputs(){this.root.querySelector('[data-matrix-row]').value=this.state.row;this.root.querySelector('[data-matrix-col]').value=this.state.col;this.root.querySelector('[data-matrix-zoom]').value=this.state.zoom;}
  change({target}){
    if(target.matches('[data-matrix-row],[data-matrix-col]'))this.select(Number(this.root.querySelector('[data-matrix-row]').value),Number(this.root.querySelector('[data-matrix-col]').value),true,false);
    if(target.matches('[data-selection-mode]')){this.state.mode=target.value;this.draw();this.onSelect(this);}
    if(target.matches('[data-matrix-zoom]')){this.state.zoom=Number(target.value);this.draw();}
  }
  async select(row,col,reveal=false,inspect=true){
    const s=this.state;s.row=integer(row,0,this.source.shape[0]-1);s.col=integer(col,0,this.source.shape[1]-1);s.selection=null;this.syncInputs();
    if(reveal){const r=s.region;if(s.row<r.row||s.row>=r.row+r.rows||s.col<r.col||s.col>=r.col+r.cols)s.region={row:0,col:0,rows:this.source.shape[0],cols:this.source.shape[1]};this.scroll.scrollTo((s.col-s.region.col)*this.cellWidth,(s.row-s.region.row)*this.cellHeight);}
    this.draw();
    if(this.source.remote)try{await this.source.ensure({row:s.row,col:s.col,rows:1,cols:1});}catch(error){this.error(error);return;}
    if(!this.disposed){this.draw();this.onSelect(this,{inspect});}
  }
  focusCell(row,col){
    const s=this.state;s.row=integer(row,0,this.source.shape[0]-1);s.col=integer(col,0,this.source.shape[1]-1);
    if(s.row<s.region.row||s.row>=s.region.row+s.region.rows||s.col<s.region.col||s.col>=s.region.col+s.region.cols)s.region={row:0,col:0,rows:this.source.shape[0],cols:this.source.shape[1]};
    const row0=s.region.row+Math.floor(this.scroll.scrollTop/this.cellHeight),col0=s.region.col+Math.floor(this.scroll.scrollLeft/this.cellWidth);
    if(s.row<row0||s.row>=row0+Math.max(1,Math.floor((this.scroll.clientHeight-this.top)/this.cellHeight)))this.scroll.scrollTop=(s.row-s.region.row)*this.cellHeight;
    if(s.col<col0||s.col>=col0+Math.max(1,Math.floor((this.scroll.clientWidth-this.left)/this.cellWidth)))this.scroll.scrollLeft=(s.col-s.region.col)*this.cellWidth;
    this.syncInputs();this.draw();
  }
  hit(event,canvas){
    const r=canvas.getBoundingClientRect(),x=event.clientX-r.left,y=event.clientY-r.top;
    if(canvas===this.full)return {row:integer((y-12)/Math.max(1,r.height-24)*this.source.shape[0],0,this.source.shape[0]-1),col:integer((x-30)/Math.max(1,r.width-40)*this.source.shape[1],0,this.source.shape[1]-1)};
    return {row:integer(this.state.region.row+Math.floor(this.scroll.scrollTop/this.cellHeight)+Math.floor((y-this.top)/this.cellHeight),0,this.source.shape[0]-1),col:integer(this.state.region.col+Math.floor(this.scroll.scrollLeft/this.cellWidth)+Math.floor((x-this.left)/this.cellWidth),0,this.source.shape[1]-1),rowHeader:x<this.left,colHeader:y<this.top};
  }
  pointerDown(event,canvas){if(event.button!==0)return;this.drag={...this.hit(event,canvas),x:event.clientX,y:event.clientY};if(event.pointerType==='mouse')canvas.setPointerCapture(event.pointerId);}
  pointerUp(event,canvas){
    if(!this.drag)return;const start=this.drag,end=this.hit(event,canvas);this.drag=null;
    if(Math.hypot(event.clientX-start.x,event.clientY-start.y)>8&&event.pointerType==='mouse'){
      this.state.selection={row:Math.min(start.row,end.row),col:Math.min(start.col,end.col),rows:Math.abs(start.row-end.row)+1,cols:Math.abs(start.col-end.col)+1};this.state.mode='region';this.state.row=start.row;this.state.col=start.col;this.draw();this.onSelect(this);return;
    }
    if(end.rowHeader)this.state.mode='row';else if(end.colHeader)this.state.mode='column';
    this.select(end.row,end.col,canvas===this.full);
  }
  zoomSelection(){
    const s=this.state,[m,n]=this.source.shape;
    s.region=s.selection??(s.mode==='row'?{row:s.row,col:0,rows:1,cols:n}:s.mode==='column'?{row:0,col:s.col,rows:m,cols:1}:bounds(this.source,{row:Math.max(0,s.row-3),col:Math.max(0,s.col-3),rows:8,cols:8}));
    this.scroll.scrollTo(0,0);this.draw();
  }
  schedule(){if(this.frame)return;this.frame=requestAnimationFrame(()=>{this.frame=null;this.draw();});}
  canvas(canvas,w,h){const dpr=Math.min(2,devicePixelRatio||1);if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}canvas.style.width=`${w}px`;canvas.style.height=`${h}px`;const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);return ctx;}
  draw(){
    if(this.disposed)return;
    const dark=Boolean(this.root.closest?.('[data-prefill-pilot=true]'));
    const ink=dark?'#eee3ff':'#253248',muted=dark?'#c7b5dd':'#637083',masked=dark?'#2e263b':'#cbd2dc',surface=dark?'#17131f':'white';
    const shade=(x,extent,probability)=>!dark?color(x,extent,probability):x===-Infinity?masked:!Number.isFinite(x)?'#514027':x===0?'#211a2e':`rgba(${probability?'154,103,223':x<0?'96,139,197':'174,121,221'},${.18+.75*intensity(x,extent)})`;
    const source=this.source,s=this.state,[m,n]=source.shape,w=Math.max(140,this.scroll.clientWidth),h=Math.max(60,this.scroll.clientHeight-4);
    const fullH=this.vector?42:124,ctx=this.canvas(this.full,w,fullH),ov=this.overviewData;
    const left=30,top=12,pw=w-40,ph=fullH-24;
    const cached=this.overviewBitmap&&this.bitmapWidth===w&&this.bitmapData===ov&&this.bitmapDpr===(devicePixelRatio||1)&&this.bitmapDark===dark;
    if(cached)ctx.drawImage(this.overviewBitmap,0,0,w,fullH);
    else {
    ctx.fillStyle=dark?'#21192c':'#f1f3f7';ctx.fillRect(left,top,pw,ph);
    if(ov){
      for(let i=0;i<ov.rows;i++)for(let j=0;j<ov.cols;j++){
        const p=i*ov.cols+j;ctx.fillStyle=shade(ov.values[p],source.probability?1:ov.extent,source.probability);ctx.fillRect(left+j*pw/ov.cols,top+i*ph/ov.rows,Math.ceil(pw/ov.cols),Math.ceil(ph/ov.rows));
        if(ov.masked[p]||source.causal&&Math.floor(j*n/ov.cols)>Math.ceil((i+1)*m/ov.rows)-1){const x=left+j*pw/ov.cols,y=top+i*ph/ov.rows,cw=Math.ceil(pw/ov.cols),ch=Math.ceil(ph/ov.rows);ctx.fillStyle=masked;ctx.fillRect(x,y,cw,ch);ctx.strokeStyle='#738095';ctx.lineWidth=.7;ctx.beginPath();ctx.moveTo(x,y+ch);ctx.lineTo(x+cw,y);ctx.stroke();}
      }
      this.root.querySelector('[data-overview-status]').textContent=`${ov.aggregation} · 原始范围 ${numberLabel(ov.min)}…${numberLabel(ov.max)} · 概览色标 ${source.probability?'0…1':`±${numberLabel(ov.extent)}`}${source.causal?' · 斜纹/灰标为未来 Mask':''}`;
    }
    ctx.font='10px Consolas,monospace';ctx.fillStyle=muted;ctx.fillText('0',left,fullH-1);ctx.textAlign='right';ctx.fillText(String(n-1),w-10,fullH-1);ctx.textAlign='left';if(!this.vector){ctx.fillText('0',0,top+8);ctx.fillText(String(m-1),0,top+ph);}
    this.overviewBitmap=this.root.ownerDocument.createElement('canvas');this.overviewBitmap.width=this.full.width;this.overviewBitmap.height=this.full.height;this.overviewBitmap.getContext('2d').drawImage(this.full,0,0);this.bitmapWidth=w;this.bitmapData=ov;this.bitmapDark=dark;this.bitmapDpr=devicePixelRatio||1;
    }
    const motion=this.teaching,note=this.root.querySelector('[data-matrix-teaching-note]');note.hidden=!motion;if(motion)note.textContent=motion.note;
    if(motion){
      if(motion.maskBefore&&ov){const before=motion.maskBefore;for(let i=0;i<ov.rows;i++)for(let j=0;j<ov.cols;j++)if(j/ov.cols>i/ov.rows&&j/ov.cols>motion.progress){ctx.fillStyle=shade(before.values[i*before.cols+j],before.extent,source.probability);ctx.fillRect(left+j*pw/ov.cols,top+i*ph/ov.rows,Math.ceil(pw/ov.cols),Math.ceil(ph/ov.rows));}}
      ctx.fillStyle='rgba(210,143,34,.32)';
      if(motion.rowSweep)ctx.fillRect(left,top+motion.row/m*ph,pw*motion.progress,Math.max(3,ph/m));
      if(motion.columnSweep)ctx.fillRect(left+motion.col/n*pw,top,Math.max(3,pw/n),ph*motion.progress);
      if(motion.head!==undefined){ctx.fillStyle='rgba(39,135,117,.28)';ctx.fillRect(left+motion.head*motion.headDim/n*pw,top,motion.headDim/n*pw,ph);}
      if(motion.pair){ctx.fillStyle='rgba(36,133,91,.55)';for(const d of motion.pair)ctx.fillRect(left+d/n*pw,top,Math.max(2,pw/n),ph);}
    }
    const selection=s.selection??{row:s.mode==='column'?0:s.row,col:s.mode==='row'?0:s.col,rows:s.mode==='column'?m:1,cols:s.mode==='row'?n:1};
    ctx.strokeStyle='#2d6c9d';ctx.lineWidth=2;
    if(this.highlight?.row!==undefined)ctx.strokeRect(left,top+this.highlight.row/m*ph,pw,Math.max(2,ph/m));
    if(this.highlight?.col!==undefined)ctx.strokeRect(left+this.highlight.col/n*pw,top,Math.max(2,pw/n),ph);
    const sx=left+selection.col/n*pw,sy=top+selection.row/m*ph,sw=Math.max(3,selection.cols/n*pw),sh=Math.max(3,selection.rows/m*ph);
    ctx.strokeStyle='white';ctx.lineWidth=4;ctx.strokeRect(sx,sy,sw,sh);ctx.strokeStyle=dark?'#d3a6ff':'#b51d70';ctx.lineWidth=2;ctx.strokeRect(sx,sy,sw,sh);
    ctx.strokeStyle='#2d6c9d';ctx.lineWidth=1;const region=s.region;ctx.strokeRect(left+region.col/n*pw,top+region.row/m*ph,Math.max(2,region.cols/n*pw),Math.max(2,region.rows/m*ph));
    this.cellWidth=72*s.zoom;this.cellHeight=28*s.zoom;this.left=this.vector?30:source.attention?70:40;this.top=source.attention?36:24;
    this.root.querySelector('.matrix-extent').style.cssText=`width:${region.cols*this.cellWidth+this.left}px;height:${region.rows*this.cellHeight+this.top}px`;
    const row=region.row+Math.floor(this.scroll.scrollTop/this.cellHeight),col=region.col+Math.floor(this.scroll.scrollLeft/this.cellWidth);
    const rows=Math.min(region.row+region.rows-row,Math.ceil((h-this.top)/this.cellHeight)),cols=Math.min(region.col+region.cols-col,Math.ceil((w-this.left)/this.cellWidth));
    ctx.strokeStyle='#273446';ctx.lineWidth=1;ctx.setLineDash([3,2]);ctx.strokeRect(left+col/n*pw,top+row/m*ph,Math.max(2,cols/n*pw),Math.max(2,rows/m*ph));ctx.setLineDash([]);
    const dc=this.canvas(this.detail,w,h);dc.fillStyle=surface;dc.fillRect(0,0,w,h);dc.font='11px Consolas,monospace';dc.textBaseline='middle';
    const extent=source.probability?1:Math.max(Math.abs(ov?.min??0),Math.abs(ov?.max??0))||1;
    for(let j=0;j<cols;j++){dc.fillStyle=muted;dc.textAlign='center';dc.fillText(source.attention&&this.tokenLabel?`${col+j} ${this.tokenLabel(col+j).slice(0,5)}`:String(col+j),this.left+(j+.5)*this.cellWidth,this.top/2);}
    for(let i=0;i<rows;i++){
      dc.fillStyle=muted;dc.textAlign='left';if(!this.vector)dc.fillText(source.attention&&this.tokenLabel?`${row+i} ${this.tokenLabel(row+i).slice(0,4)}`:String(row+i),1,this.top+(i+.5)*this.cellHeight);
      for(let j=0;j<cols;j++){
        const ri=row+i,cj=col+j,x=this.left+j*this.cellWidth,y=this.top+i*this.cellHeight,recorded=source.get(ri,cj),value=motion?.valueAt?motion.valueAt(ri,cj,recorded):recorded;
        dc.fillStyle=shade(value,extent,source.probability);dc.fillRect(x+1,y+1,this.cellWidth-2,this.cellHeight-2);
        if(source.causal&&cj>ri){dc.fillStyle=masked;dc.fillRect(x+1,y+1,this.cellWidth-2,this.cellHeight-2);dc.strokeStyle='#738095';dc.beginPath();dc.moveTo(x+1,y+this.cellHeight-1);dc.lineTo(x+this.cellWidth-1,y+1);dc.stroke();}
        dc.fillStyle=Number.isFinite(value)&&intensity(value,extent)>.55?'white':ink;dc.textAlign='center';dc.fillText(compact(value),x+this.cellWidth/2,y+this.cellHeight/2,this.cellWidth-5);
        if((this.highlight?.row===ri)||(this.highlight?.col===cj)){dc.strokeStyle='#4b80a8';dc.lineWidth=1;dc.strokeRect(x+2,y+2,this.cellWidth-4,this.cellHeight-4);}
        if(ri===s.row&&cj===s.col){dc.strokeStyle='white';dc.lineWidth=4;dc.strokeRect(x+2,y+2,this.cellWidth-4,this.cellHeight-4);dc.strokeStyle=dark?'#d3a6ff':'#b51d70';dc.lineWidth=2;dc.strokeRect(x+2,y+2,this.cellWidth-4,this.cellHeight-4);}
        if(motion?.travel&&ri===s.row&&cj===s.col){const fraction=(motion.progress*4)%1;dc.fillStyle='#f1c77e';dc.fillRect(x+3,y+this.cellHeight-5,(this.cellWidth-6)*fraction,3);dc.fillStyle='#5d3d17';dc.font='10px Consolas,monospace';dc.fillText(compact(value),x+this.cellWidth/2,y+this.cellHeight/2-12*(1-fraction));dc.font='11px Consolas,monospace';}
      }
    }
    this.root.querySelector('.matrix-range').textContent=this.vector?`分量 ${col}–${col+Math.max(0,cols-1)} · 局部 [${cols}] / 完整 [${n}] · 选中 [${s.col}]`:`行 ${row}–${row+Math.max(0,rows-1)} · 列 ${col}–${col+Math.max(0,cols-1)} · 局部 [${rows}, ${cols}] / 完整 [${m}, ${n}] · 选中 [${s.row}, ${s.col}]${s.selection?` · 框选 [${s.selection.rows}, ${s.selection.cols}]`:''}`;
    this.full.setAttribute('aria-label',`${source.name} 完整 Shape [${m}, ${n}]，选中行 ${s.row} 列 ${s.col}；拖动鼠标框选区域`);
    this.detail.setAttribute('aria-label',`${source.name}[${s.row},${s.col}] = ${numberLabel(source.get(s.row,s.col))}`);
    if(source.remote&&rows>0&&cols>0){
      const key=`${row}:${col}:${rows}:${cols}`;
      if(this.windowKey!==key){this.windowKey=key;const epoch=++this.epoch;source.ensure({row,col,rows,cols}).then(()=>{if(!this.disposed&&epoch===this.epoch)this.draw();}).catch(error=>this.error(error));}
    }
  }
}

export class VectorView extends MatrixView {
  constructor(root,source,state,onSelect,options={}){super(root,source,state,onSelect,{...options,vector:true});}
}
export class AttentionHeatmap extends MatrixView {}
