// Read-only explanations of recorded inference. No worker or model mutations.
import { attentionRow, attentionContribution } from './inference-explorer.js';
import { rankedFor } from './computation-lesson.js';
import { randomAt, choose } from './engine.js';
import { ropeExperiment } from './learning-math.js';

// [action, reason]. The numerical result is supplied by the same frame as the graph.
export const TEACHING_STEPS = [
  [['展开 UTF-8 字节','模型处理离散编号，先把文字编码成字节。'],['按真实 BPE 规则合并','常见的相邻字节按词表优先级合成一个 Token。'],['查出 Token ID','ID 是固定词表编号，下一阶段用它查向量。']],
  [['定位词嵌入表的一行','同一个 Token ID 总是读取同一行模型权重。'],['抽出 896 维向量','这些可学习的数值表示 Token 的内容。'],['携带序列位置进入解码器','Qwen 不把位置向量加到词嵌入；位置稍后旋转 Q/K。']],
  [['逐项平方','平方让正负分量都参与尺度估计。'],['完整求和后除以 896','均方使用全部维度，图中只展开局部。'],['开方并加入 ε','实际除数是 √(均方 + ε)，防止除零。'],['所有分量共用一个除数','统一缩放保留分量之间的比例。'],['乘以可学习的 γ','模型学习每个维度需要保留的尺度。'],['交付归一化向量','输出成为 Q/K/V 投影的输入。']],
  [['同一个输入分成三条路径','查询 Q、键 K、值 V 分别用于匹配、被匹配和提供内容。'],['连接真实投影权重','三个线性映射有不同权重；K/V 的输出行数更少。'],['局部乘法与累加','这里只演示所选输出的前 4/896 项，完整输出读取推理记录。'],['形成 Q、K、V 输出','每个头是 64 维，V 不施加位置旋转。'],['旋转 Q 和 K 的二维分量','位置控制旋转角；相对位置由旋转后的点积进入注意力。'],['标明共享 KV 组','14 个查询头按每 7 个一组，共享 2 组 K/V。']],
  [['取出查询与键','当前查询会与各位置的键比较。'],['连接查询和每个键','每条连线对应分数矩阵的一个单元格。'],['计算局部点积','64 项乘积相加；下面展开选中单元格的前 4 项。'],['形成 QKᵀ 分数行','这是匹配分数，还不是概率。'],['除以 √64 = 8','缩放防止维度增大使分数过于极端。'],['挡住未来位置','未来键的分数改成 −∞，随后指数为零，不能泄露后文。']],
  [['减去可见分数的最大值','所有分数平移同一常数，不改变 Softmax 比例，并避免指数溢出。'],['对每个分数取指数','指数把有限分数变成正数；被遮罩位置变成零。'],['累加完整归一化分母','所有可见位置一起决定权重，不只计算画面中的切片。'],['除以分母，形成概率','每行注意力权重之和约等于 1，浮点存储有微小误差。'],['给每个 Value 乘以权重','每个位置提供多少内容，由权重和 Value 共同决定。'],['逐项流入求和器','多个位置的贡献可以为正或负，不能只保留最大权重。'],['交付当前头的 64 维输出','当前维度是完整上下文加权和，14 个头随后拼接。']],
  [['拼接 14 个头的输出','拼接只改变排列：14 × 64 = 896。'],['经过输出投影','Wₒ 重新混合不同头的信息。'],['让原输入走残差旁路','旁路与注意力更新并行，不是另一层串联计算。'],['逐元素相加','原输入加上注意力更新，交给前馈网络。']],
  [['逐项平方','对注意力残差重新估计尺度。'],['完整求和后除以 896','均方来自整个残差向量。'],['开方并加入 ε','除数为 √(均方 + ε)。'],['所有分量共用一个除数','统一调整前馈输入尺度。'],['乘以第二组 γ','这是当前层前馈归一化的独立参数。'],['交付前馈输入','同一个输出将同时进入 Gate 和 Up 两条分支。']],
  [['并行进入 Gate 与 Up','两条独立映射把 896 维扩展到 4864 维。'],['Gate 通过 SiLU 曲线','SiLU(g) = g / (1 + exp(−g))，形成连续的门。'],['与 Up 逐元素相乘','相同特征维度一一对应，门决定内容通过的幅度。'],['Down 投影回 896 维','全部 4864 个门控特征共同决定输出。'],['残差旁路抵达加法器','注意力残差被保留，与前馈更新分开传递。'],['逐元素相加并进入下一层','同样的结构重复 24 层，每层权重不同。']],
  [['取最后位置的隐藏向量','只有序列末尾的表示用于预测紧接着的 Token。'],['最终 RMSNorm','24 层处理后的向量再做一次尺度归一化。'],['连接共享词嵌入矩阵','每个词表行与隐藏向量点积，得到一个候选分数。'],['形成有正负号的 Logits','模型先给所有有效 Token 打分，分数还不是概率。']],
  [['按 Temperature 缩放 Logits','除以温度改变概率的集中程度；T=0 的贪心路径取最大值。'],['完整词表 Softmax','先得到温度后的概率，尚未筛选候选。'],['执行 Top-k / Top-p 筛选','Top-k 限定数量；Top-p 按累计概率保留前缀。'],['保留项重新归一化','将被保留的概率重新缩放到总和 1。'],['让抽样指示器落到概率区间','使用保存的随机数，或相同种子得到的只读预览。'],['确认本次选择','教学预览不会把 Token 写入上下文，真实生成有独立按钮。']],
  [['当前上下文进入模型','首轮 Prefill 处理完整输入，后续 Decode 只新增位置。'],['读取本轮真实前向结果','各层用查询读取历史 K/V，不重复计算旧位置的 K/V。'],['取出本轮候选分数','历史轮次保存自己的 Logits 和采样参数。'],['读取已经采样的 Token','只有真实生成记录中的选择才可以回放为已生成结果。'],['把已生成 Token 追加到上下文','追加仅在实际已发生时展示，教学操作不会修改模型。'],['观察上下文与缓存增长','真实缓存元数据来自 Worker；停止符不会再送入下一轮。'],['回到下一轮输入','下一轮复用之前的 K/V，继续预测一个 Token。']],
];
const esc = x => String(x ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const n = x => Number.isFinite(x) ? Number(x.toPrecision(5)).toString() : x === -Infinity ? '−∞' : '等待记录';
const vals = v => Array.from(v ?? []).slice(0,4);
const vtext = v => vals(v).map(n).join(' · ') || '等待模型加载';
const edge = (from,to,step,label='') => ({from,to,step,label});
const node = (id,title,value,x,y,reveal=0,kind='',inspect=id) => ({id,title,value,x,y,reveal,kind,inspect});
const bullets = v => `<div class="teach-values">${v}</div>`;
function bars(values, labels=[], probability=false, scale) {
  const max = probability ? 1 : scale??Math.max(1e-10,...values.filter(Number.isFinite).map(Math.abs));
  return `<div class="teach-bars ${probability?'probability':'signed'}">${values.map((v,i)=>`<div><small>${esc(labels[i]??i)}</small><span><i data-morph="${i}" style="width:${Number.isFinite(v)?Math.abs(v)/max*(probability?100:50):0}%;left:${probability?0:v<0?50-Math.abs(v)/max*50:50}%"></i></span><b>${n(v)}</b></div>`).join('')}</div>`;
}
function rotation(o,a,h,kv,p) {
  const lab=o.lab??{},d=Math.max(0,Math.min(31,lab.pair??0)),key=lab.keyPosition??p,krow=o.rows?.[key]?.layers[o.layerIndex];
  const q=[a?.qRaw[h*64+d]??0,a?.qRaw[h*64+d+32]??0],k=[krow?.kRaw[kv*64+d]??0,krow?.kRaw[kv*64+d+32]??0];
  const pos=(lab.queryPosition??p)+(lab.translation??0),keyPos=key+(lab.translation??0),r=ropeExperiment(q,k,pos,keyPos,d);
  const angle=pos*r.frequency,m=Math.max(1e-9,Math.hypot(...q),Math.hypot(...k));
  const line=(xx,yy,kind)=>`<line class="${kind}" x1="70" y1="65" x2="${70+(xx??0)/m*42}" y2="${65-(yy??0)/m*42}"/>`;
  return `<svg class="teach-rope" viewBox="0 0 140 130" aria-label="Q/K 分量 ${d}, ${d+32} 旋转"><path d="M10 65H130M70 5V125"/>${line(...q,'rope-before')}${line(...r.q,'rope-after')}${line(...k,'rope-k-before')}${line(...r.k,'rope-k-after')}</svg><small>配对 ${d},${d+32} · ω=${n(r.frequency)}<br>Q 位置 ${pos}，θ=${n(angle)} rad<br>${vtext(q)} → ${vtext(r.q)}<br>K${kv+1} 位置 ${keyPos}<br>${vtext(k)} → ${vtext(r.k)}<br>局部点积 ${n(q[0]*k[0]+q[1]*k[1])} → ${n(r.dot)}<br>${pos!==p||keyPos!==key?'局部位置实验；不改变推理':'真实原始 Q/K 的局部旋转'}；V 不旋转</small>`;
}
function siluPlot(g){
  if(!Number.isFinite(g))return '等待 Gate 数值';
  const silu=x=>x/(1+Math.exp(-x)),lo=Math.min(-5,g),hi=Math.max(5,g),top=Math.max(5,silu(g));
  const point=x=>[(x-lo)/(hi-lo)*140,80-(silu(x)+1)/(top+1)*70],end=point(g);
  const curve=Array.from({length:81},(_,i)=>{const v=point(lo+i*(hi-lo)/80);return `${i?'L':'M'}${v[0]},${v[1]}`;}).join(' ');
  const frames=Array.from({length:15},(_,i)=>{const v=point(g*i/14);return {transform:`translate(${v[0]-end[0]}px,${v[1]-end[1]}px)`};});
  return `<svg class="teach-silu" viewBox="0 0 150 95" aria-label="SiLU 曲线，从 0 移到真实 Gate 值 ${n(g)}"><path d="${curve}"/><circle data-silu-dot data-curve-frames="${esc(JSON.stringify(frames))}" cx="${end[0]}" cy="${end[1]}" r="4"/></svg><small>${n(g)} → ${n(silu(g))}</small>`;
}

export function teachingFrame(o) {
  const stage=o.stage,step=Math.max(0,Math.min(TEACHING_STEPS[stage].length,o.step??0));
  const T=o.trace?.ids.length??0,p=stage>=9?T-1:o.row??0,h=o.head??0,kv=Math.floor(h/7),d=Math.max(0,Math.min(63,o.projectionComponent??0));
  const row=o.rows?.[p],a=row?.layers?.[o.layerIndex??0],label=id=>o.tokenById?.(id)??esc(id),nodes=[],edges=[];
  let results=[],source='真实推理记录的只读解释；运动展示局部数据流，不重新执行模型算子。';
  const add=(...args)=>nodes.push(node(...args)),wire=(...args)=>edges.push(edge(...args));
  if(stage===0){
    const lesson=o.lesson,bytes=Array.from(lesson?.bytes??[]),tokens=lesson?.tokens??[],merge=lesson?.merges??[];
    add('text','用户正文',tokens.map(t=>esc(t.label)).join('')||'等待分词器',6,10);
    add('bytes','UTF-8 字节',bytes.map(b=>`<code>${b.toString(16).padStart(2,'0').toUpperCase()}</code>`).join(' '),36,10,1,'bytes');
    const hex=(start,end)=>bytes.slice(start,end).map(b=>b.toString(16).padStart(2,'0').toUpperCase()).join(' ');
    add('merge','BPE 局部真实合并',merge.slice(0,3).map(m=>`<div class="teach-merge"><span data-merge-part="left">${hex(m.start,m.split)}</span> + <span data-merge-part="right">${hex(m.split,m.end)}</span><br>→ ${hex(m.start,m.end)} · rank ${m.rank}</div>`).join('')||'没有可合并字节',66,10,2);
    add('tokens','合并后的 Token',tokens.map(t=>`<b>${esc(t.label)}</b>`).join(' · '),36,58,2);
    add('ids','词表 ID 序列',tokens.map(t=>`<b>${t.id}</b>`).join(' → '),66,58,3);
    wire('text','bytes',1,'编码');wire('bytes','merge',2,'相邻块');wire('merge','tokens',2,'合并');wire('tokens','ids',3,'查词表');
    results=[`${bytes.length} 个真实字节`,`${merge.length} 次 BPE 合并；图示前 ${Math.min(3,merge.length)} 次`,`${tokens.length} 个正文 Token；聊天模板共 ${T} 个`];
    source='分词器 inspect() 的真实字节、合并日志与词表 ID。图中范围为字节偏移，不按字符猜测切分。';
  }else if(stage===1){
    add('id','当前 Token ID',`${label(o.trace?.ids[p])}<br>ID ${o.trace?.ids[p]??'—'}`,5,12);
    add('table','共享词嵌入 E','[151936, 896]<br>行号 = Token ID',36,12,1,'matrix','E');
    add('vector','抽出的向量 [896]',bars(vals(row?.token)),67,12,2,'','E');
    add('position','序列位置',`position = ${p}<br>随序列携带；这里不做加法`,36,60,3);
    add('decoder','进入第 1 层',`x = E[ID]<br>${vtext(row?.token)}`,67,60,3,'','x');
    wire('id','table',1,'查行');wire('table','vector',2,'抽取');wire('vector','decoder',3,'内容');wire('position','decoder',3,'位置 → 稍后 RoPE');
    results=[`读取 ID ${o.trace?.ids[p]??'—'} 的固定一行`,vtext(row?.token),`向量 896 维，序列位置 ${p}；未加位置向量`];
  }else if(stage===2||stage===7){
    const second=stage===7,r=second?a?.rms2:a?.rms1,x=second?a?.residual:a?.input,g=o.norms?.blocks?.[o.layerIndex??0]?.[second?'rms2':'rms1'];
    const scale=Math.max(1e-10,...[...vals(x),...vals(r?.normalized),...vals(r?.out)].map(Math.abs));
    add('x','输入向量 [896]',bars(vals(x),[],false,scale),4,8,0,'',second?'R':'x');
    add('square','局部平方',bars(vals(x).map(v=>v*v)),35,8,1);
    add('mean','完整均方',`Σ x² / 896<br>${n(r?.meanSquare)}`,66,8,2);
    add('rms','共享除数',`√(${n(r?.meanSquare)} + 10⁻⁶)<br><strong>${n(r?.divisor)}</strong><br>RMS = ${n(r?.rms)}`,66,42,3,'','norm');
    add('divide','x ÷ 除数',bars(vals(r?.normalized),[],false,scale),35,42,4);
    add('gamma','学习到的 γ',vtext(g),4,42,5,'','norm');
    add('out','归一化输出 [896]',bars(vals(r?.out),[],false,scale)+'<small>与输入、除法结果共用横轴尺度</small>',35,76,6,'',second?'y':'y');
    wire('x','square',1,'x × x');wire('square','mean',2,'全 896 项');wire('mean','rms',3,'开方');wire('rms','divide',4,'同一除数');wire('x','divide',4,'原分量');wire('gamma','out',5,'逐项 × γ');wire('divide','out',6,'输出');
    results=[`前 4 项平方：${vtext(vals(x).map(v=>v*v))}`,`完整均方 ${n(r?.meanSquare)}`,`除数 ${n(r?.divisor)}`,`归一化：${vtext(r?.normalized)}`,`γ：${vtext(g)}`,`真实输出：${vtext(r?.out)}`];
  }else if(stage===3){
    add('x','归一化输入 [896]',vtext(a?.rms1.out),3,39,0,'','y');
    const valid=o.projectionInspection?.layer===o.layerIndex&&o.projectionInspection?.head===h&&o.projectionInspection?.component===d;
    for(const [j,name,head,total,values]of [[0,'Q',h,896,a?.qRaw],[1,'K',kv,128,a?.kRaw],[2,'V',kv,128,a?.v]]){
      const example=valid?o.projectionInspection.projections[name]:d===0?o.norms?.blocks?.[o.layerIndex??0]?.projections[name]?.[head]:null;
      const products=example&&a?vals(example.weights).map((w,i)=>w*a.rms1.out[i]):[];
      add('w'+name,`W${name} [${total}, 896]`,example?`w[0:4] = ${vtext(example.weights)}<br>bias = ${n(example.bias)}`:'点击输出分量读取实际权重',31,6+j*35,1,name.toLowerCase(),'W'+name.toLowerCase());
      let partial=0;
      add('mac'+name,'局部乘加 · 4/896',products.map((v,i)=>`<span data-term="${i}">${n(v)} → Σ${i+1}=${n(partial+=v)}</span>`).join('<br>')||'等待权重检视',54,6+j*35,3,name.toLowerCase());
      add(name,`${name}${head+1} [64]`,`${name}[${d}] = <b>${n(values?.[head*64+d])}</b><br>${vtext(values?.slice(head*64,head*64+4))}`,77,6+j*35,4,name.toLowerCase(),name==='V'?'v':name.toLowerCase()+'Raw');
      wire('x','w'+name,1,'分流 '+name);wire('w'+name,'mac'+name,2,'x × w');wire('mac'+name,name,4,'完整结果');
    }
    add('rope','RoPE · Q/K 二维旋转',a?rotation(o,a,h,kv,p):'等待真实 Q/K',31,118,5,'rope','rope');
    add('gqa','GQA 共享关系',`Q${h+1} → K${kv+1} / V${kv+1}<br>Q1–7 → KV1<br>Q8–14 → KV2<br>每头 64 维`,62,118,6);
    wire('Q','rope',5,'旋转 Q');wire('K','rope',5,'旋转 K');wire('rope','gqa',6,'共享 KV');
    results=['输入分流至三个独立矩阵',`WQ[896,896]；WK/WV[128,896]`,`展示头 ${h+1}、分量 ${d} 的局部乘积；剩余 892 项没有逐项动画`,`Q=${n(a?.qRaw[h*64+d])}，K=${n(a?.kRaw[kv*64+d])}，V=${n(a?.v[kv*64+d])}`,`位置 ${p}；旋转前后长度保持，浮点有舍入`, `Q${h+1} 共享第 ${kv+1} 组 K/V`];
  }else if((stage===4||stage===5)&&a){
    const key=Math.max(0,Math.min(T-1,o.explorer?.keyPosition??p)),data=attentionRow(o.rows,o.layerIndex,p,h,T),start=Math.max(0,Math.min(T-6,p-2)),window=Array.from({length:Math.min(6,T)},(_,j)=>start+j);
    // Always include a future position when one exists, so masking is observable.
    const slice=v=>window.map(j=>v[j]);
    if(stage===4){
      add('q',`Query · 位置 ${p}`,vtext(a.q.slice(h*64,h*64+4)),3,10);
      add('keys',`Key · 共享 KV${kv+1}`,window.map(j=>`<span>${j} ${j>p?'未来':'可见'}</span>`).join(' · '),34,10,1,'','A');
      const k=o.rows[key].layers[o.layerIndex].k;
      add('dot',`Q${p} · K${key} · 4/64 项`,vals(a.q.slice(h*64,h*64+4)).map((v,i)=>`<span data-term="${i}">${n(v)}×${n(k[kv*64+i])}</span>`).join(' + '),65,10,3,'','A');
      add('raw','QKᵀ 真实分数切片',bars(slice(data.raw),window),65,56,4,'','A');
      add('scaled','÷ √64 = 8',bars(slice(data.scaled),window),34,56,5,'','A');
      add('mask','因果遮罩',window.map(j=>`<div class="mask-slot ${j>p?'future':'past'}" data-mask="${j>p}"><span>${j}</span><b>${n(data.masked[j])}</b>${j>p?'<em>未来 · 禁止读取</em>':'<small>历史 / 当前</small>'}</div>`).join(''),3,56,6,'mask','A');
      wire('q','keys',1,'匹配');wire('keys','dot',2,'Q/K 配对');wire('q','dot',3,'逐项相乘');wire('dot','raw',4,'64 项求和');wire('raw','scaled',5,'÷ 8');wire('scaled','mask',6,'j > i → −∞');
      results=[`当前 Q${p}，查询头 ${h+1} → KV${kv+1}`,`图示键位置 ${window.join(', ')}`,`所选单元 Q${p}/K${key}；完整点积 ${n(data.raw[key])}`,`完整分数行 ${T} 项；图示切片`,`${n(data.raw[key])} ÷ 8 = ${n(data.scaled[key])}`,`仅允许 j ≤ ${p}；${T-p-1} 个未来位置遮罩`];
    }else{
      const dim=Math.max(0,Math.min(63,o.explorer?.outputDimension??o.tensorComponent??0)),c=attentionContribution(o.rows,o.layerIndex,p,h,dim,T);
      add('scores','已遮罩分数',bars(slice(data.masked),window),3,8);
      add('stable',`减去最大值 ${n(data.max)}`,bars(slice(data.masked).map(v=>v-data.max),window),34,8,1);
      add('exp','exp(score − max)',bars(slice(data.exp),window,true),65,8,2);
      add('denom','完整归一化分母',`Σ exp = <b>${n(data.denominator)}</b><br>参与 ${p+1} 个可见位置`,65,52,3);
      add('prob','注意力概率 A',bars(slice(data.actual),window,true),34,52,4,'','A');
      add('value',`V[位置, ${dim}]`,bars(window.map(j=>c.terms[j].value),window),3,52,5,'v','v');
      add('terms',`A × V · 维度 ${dim}`,bars(window.map(j=>c.terms[j].contribution),window),3,98,5,'','H');
      let partial=0;
      add('sum','完整加权求和',`${c.terms.slice(0,3).map((t,i)=>`<span data-term="${i}">+ ${n(t.contribution)} → ${n(partial+=t.contribution)}</span>`).join('<br>')}<br>+ 其余位置 = ${n(c.sum)}`,34,98,6,'','H');
      add('out','头输出 H [64]',`H[${dim}] = <b>${n(c.actual)}</b><br>Σ A = ${n(data.actual.reduce((s,v)=>s+v,0))}`,65,98,7,'','H');
      wire('scores','stable',1,'稳定化');wire('stable','exp',2,'取指数');wire('exp','denom',3,'完整求和');wire('denom','prob',4,'除以分母');wire('prob','terms',5,'权重');wire('value','terms',5,'内容');wire('terms','sum',6,'各位置贡献');wire('sum','out',7,'完整结果');
      results=[`最大值 ${n(data.max)}；遮罩保持 −∞`,`exp(−∞)=0；选中项 exp=${n(data.exp[key])}`,`全部 ${p+1} 个可见位置的分母 ${n(data.denominator)}`,`Σ A = ${n(data.actual.reduce((s,v)=>s+v,0))}；未来位置概率为 0`,`位置 ${key}：${n(c.terms[key].weight)} × ${n(c.terms[key].value)} = ${n(c.terms[key].contribution)}`,`所有 ${T} 项贡献求和 ${n(c.sum)}`,`记录 H[${dim}]=${n(c.actual)}；数值差来自 FP32 累加`];
    }
  }else if(stage===6){
    add('heads','14 个头 × 64 维',Array.from({length:14},(_,j)=>`<span>H${j+1}: ${n(a?.mixed[j*64])}</span>`).join(' · '),3,10,0,'','H');
    add('concat','拼接 [896]',vtext(a?.mixed),34,10,1,'','H');
    add('project','Wₒ [896,896]',bars(vals(a?.projected)),65,10,2,'','O');
    add('bypass','原输入 X · 残差旁路',bars(vals(a?.input)),3,62,0,'bypass','x');
    add('plus','逐元素相加',`${n(a?.input[0])} + ${n(a?.projected[0])}<br>= ${n(a?.residual[0])}`,34,62,3,'','R');
    add('out','注意力残差 R [896]',bars(vals(a?.residual)),65,62,4,'','R');
    wire('heads','concat',1,'保持顺序');wire('concat','project',2,'矩阵映射');wire('bypass','plus',3,'直接保留 X');wire('project','plus',3,'注意力更新');wire('plus','out',4,'X + O');
    results=['14 × 64 = 896，无额外求和',`O[0:4] = ${vtext(a?.projected)}`,`旁路 X[0] = ${n(a?.input[0])}`,`R[0] = ${n(a?.residual[0])}`];
  }else if(stage===8){
    const f=Math.min(4863,o.explorer?.featureDimension??o.tensorComponent??0),g=a?.gate[f],u=a?.up[f],s=Number.isFinite(g)?g/(1+Math.exp(-g)):undefined;
    add('x','归一化输入 [896]',vtext(a?.rms2.out),3,10,0,'','y');
    add('gate','Gate [4864]',`特征 ${f}<br>g = ${n(g)}`,33,10,1,'q','g');
    add('up','Up [4864]',`特征 ${f}<br>u = ${n(u)}`,33,60,1,'v','u');
    add('silu','SiLU(g)',siluPlot(g),63,10,2,'','silu');
    add('product','逐元素乘法',`${n(s)} × ${n(u)}<br>= ${n(a?.activated[f])}`,63,60,3,'','product');
    add('down','Down [896,4864]',bars(vals(a?.compressed)),63,107,4,'','D');
    add('bypass','注意力残差 R',vtext(a?.residual),3,107,0,'bypass','R');
    add('out','R + Down → 下一层',bars(vals(a?.output)),33,107,6,'','Y');
    wire('x','gate',1,'Gate 权重');wire('x','up',1,'Up 权重');wire('gate','silu',2,'非线性门');wire('silu','product',3,'门');wire('up','product',3,'内容');wire('product','down',4,'降维');wire('bypass','out',5,'保留 R');wire('down','out',6,'相加');
    results=[`选中真实特征 ${f}：g=${n(g)}，u=${n(u)}`,`SiLU(g)=${n(s)}`,`门控结果 ${n(a?.activated[f])}`,`Down[0:4]=${vtext(a?.compressed)}`,`残差 R[0]=${n(a?.residual[0])}`,`输出[0:4]=${vtext(a?.output)}`];
  }else if(stage===9||stage===10){
    const preview=stage===10&&(o.explorer?.sampling||o.explorer?.sampleCount),config=preview?{...o.round.config,...o.explorer.sampling}:o.round.config;
    const ranked=o.trace?.logits?rankedFor(o.trace.logits,config):[],top=ranked.slice(0,5),labels=top.map(r=>`${r.id}`),r0=top[0];
    if(stage===9){
      add('hidden',`末尾位置 ${p} · 第 24 层`,bars(vals(row?.layers[23].output)),3,10);
      add('norm','最终 RMSNorm',bars(vals(row?.final.out)),34,10,2,'','norm');
      add('embedding','共享词嵌入矩阵','E [151936,896]<br>有效候选 151665',65,10,3,'matrix','E');
      add('logits','有正负号的 Logits',bars(top.map(r=>r.logit),labels),65,64,4,'','chosen');
      add('dot','候选行 × 最终向量',(row?.logitExamples??[]).slice(0,2).map(e=>`${label(e.id)}：${n(e.embedding[0])} × ${n(row.final.out[0])} + … = ${n(o.trace.logits[e.id])}`).join('<br>')||'等待真实候选',34,64,3);
      wire('hidden','norm',1,'选末尾');wire('hidden','norm',2,'归一化');wire('norm','embedding',3,'896 维点积');wire('embedding','dot',3,'词表行');wire('dot','logits',4,'完整分数');
      results=[`末尾位置 ${p} 的 896 维表示`,vtext(row?.final.out),'局部展示第 0 项；最终分数来自完整 896 项计算',`最高候选 ${r0?label(r0.id):'—'}，logit ${n(r0?.logit)}`];
    }else{
      const cfg=config,rnd=(!preview?o.round.random:undefined)??randomAt(cfg.seed,(o.roundIndex??0)+(o.explorer?.sampleCount??0)),committed=!preview&&o.round.chosen!==undefined,chosen=committed?o.round.chosen:(ranked.length?choose(ranked,rnd):null),retained=ranked.filter(r=>r.keep),mass=retained.reduce((s,r)=>s+r.prob,0);
      if(preview)source='参数实验：用本轮真实 Logits 重算分布和选择；没有改变正式采样参数、历史记录或模型缓存。';
      add('logits','原始候选 Logits',bars(top.map(r=>r.logit),labels),3,8);
      add('temperature',`Temperature = ${cfg.temperature}`,top.map(r=>`${r.id}: ${n(r.logit)} → ${cfg.temperature===0?'贪心':n(r.logit/cfg.temperature)}`).join('<br>'),34,8,1);
      add('prob','完整分布 · 取前 5 项',bars(top.map(r=>r.prob),labels,true),65,8,2);
      add('filter',`${esc(cfg.method)} 筛选`,top.map(r=>`<div class="teach-candidate ${r.keep?'kept':'dropped'}" data-candidate="${r.id}">${label(r.id)} · ${r.keep?'保留':'被阈值过滤'}</div>`).join(''),65,61,3);
      add('renorm','保留项重新归一化',bars(top.map(r=>r.filtered),labels,true)+`<small>保留 ${retained.length} 项 · 原概率质量 ${n(mass)}</small>`,34,61,4);
      const intervals=retained.slice(0,20);let cumulative=0;
      add('sample','累计概率尺',`<div class="teach-ruler">${intervals.map(r=>{const left=cumulative;cumulative+=r.filtered;return `<span style="left:${left*100}%;width:${r.filtered*100}%" title="${r.id}">${r.id}</span>`;}).join('')}<i data-sample-pointer style="left:${rnd*100}%"></i></div><small>u=${n(rnd)}；尾部区间省略标签</small>`,3,61,5,'','sample');
      add('chosen',committed?'本轮已保存的选择':'只读采样预览',chosen===null?'等待分数':`${label(chosen)}<br>ID ${chosen}<br>${cfg.method==='greedy'||cfg.temperature===0?'取最大值；不使用概率尺':'累计概率跨过 u 的候选'}`,34,113,6,'','sample');
      wire('logits','temperature',1,'÷ T');wire('temperature','prob',2,'Softmax');wire('prob','filter',3,'只筛选集合');wire('filter','renorm',4,'÷ 保留质量');wire('renorm','sample',5,'概率区间');wire('sample','chosen',6,'选一个');
      results=[cfg.temperature===0?'贪心路径：直接选择最大 Logit':`最高候选缩放分数 ${n(r0?.logit/cfg.temperature)}`,`最高候选温度后概率 ${n(r0?.prob)}`,`按 ${cfg.method} 保留 ${retained.length} 项`,`保留后总概率 ${n(retained.reduce((s,r)=>s+r.filtered,0))}`,`随机数 ${n(rnd)}${cfg.method==='greedy'||cfg.temperature===0?'（贪心不使用）':''}`,`${committed?'历史记录':'教学预览，未提交模型'}：ID ${chosen??'—'}`];
    }
  }else if(stage===11){
    const chosen=o.round.chosen,next=o.history?.[o.roundIndex+1],report=o.round.cache??o.cacheReport,appended=chosen!==undefined&&o.trace.ids.length<(o.rows?.length??0),nextLength=next?.length??(appended?T+1:T);
    add('context','本轮真实上下文',`${T} tokens<br>${o.trace?.ids.slice(-6).map(label).join(' · ')}`,3,10);
    add('model','Transformer × 24',`${report?.phase??'等待缓存报告'}<br>${report?`本轮新增 ${report.processed} 个位置`:'无缓存数据时不推测'}`,34,10,1);
    const candidates=o.trace?.logits?rankedFor(o.trace.logits,o.round.config).slice(0,3):[];
    add('logits',step>=3?'本轮候选概率':'本轮 Logits',bars(candidates.map(r=>step>=3?r.prob:r.logit),candidates.map(r=>String(r.id)),step>=3)+`<small>完整词表 [${o.trace?.logits?.length??'—'}]；图示前三项</small>`,65,10,2);
    add('token','本轮已选 Token',chosen===undefined?'尚未真实采样<br>切换底部「真实生成」':`${label(chosen)}<br>ID ${chosen}`,65,60,4,'','chosen');
    add('append','追加到输入',appended?`… ${o.trace.ids.slice(-2).map(label).join(' · ')} · <mark>${label(chosen)}</mark>`:'未发生追加<br>待生成 / 已停止；不虚构新输入',34,60,5);
    add('cache','真实 K/V Cache',report?`本轮缓存长度 ${report.length??T}<br>复用 ${report.previousLength} 个历史位置<br>KV 头 2 × 64；每层 K/V`:'等待真实 Worker 缓存数据',3,60,6,'','cache');
    add('next','下一轮上下文',`长度 ${T} → ${nextLength}<br>${appended?'历史记录证实已追加；可选择下一轮':'没有新的真实前向记录'}`,3,110,7);
    wire('context','model',1,'前向输入');wire('model','logits',2,'真实记录');wire('logits','token',3,'候选 → 选择');wire('logits','token',4,'保存的采样');wire('token','append',5,appended?'追加':'等待');wire('append','cache',6,'新位置 K/V');wire('cache','next',7,'复用历史');wire('next','model',7,'下一轮');
    results=[`本轮输入长度 ${T}`,report?`${report.phase}：新增 ${report.processed}，复用 ${report.previousLength}`:'无真实缓存报告',`本轮分数向量 ${o.trace?.logits?.length??0} 项`,chosen===undefined?'没有已提交的选择':`已选择 ID ${chosen}`,appended?'已从真实历史验证追加':'未追加，教学不会触发生成',report?`缓存来自真实 Worker 报告`:'缓存数据尚未可用',`下一轮真实长度 ${nextLength}`];
  }
  if(!nodes.length){add('pending','等待真实计算记录','模型准备好后，本阶段才展示计算结果。',34,30);results=TEACHING_STEPS[stage].map(()=> '等待模型完成前向计算');}
  const maxY=Math.max(125,...nodes.map(v=>v.y+(v.kind==='rope'?75:55))),height=Math.round(maxY*3.3);
  const current=step?TEACHING_STEPS[stage][step-1]:['观察本阶段的输入','点击下一步，沿着箭头观察一次局部计算。'];
  return {stage,step,total:TEACHING_STEPS[stage].length,nodes,edges,height,source,
    context:`${stage}:${p}:${o.layerIndex??0}:${h}`, action:current[0],why:current[1],result:step?results[step-1]:'尚未推进教学步骤；模型数值保持不变。',
    next:TEACHING_STEPS[stage][step]?.[0]??'本阶段完成，可在左侧选择下一阶段。'};
}

export function renderTeachingFrame(f,detail='') {
  const positions=new Map(f.nodes.map(v=>[v.id,v]));
  return `<div class="workbench-visual teaching-scene" data-teaching-context="${f.context}" data-teaching-step="${f.step}"><div class="teach-step"><span>微步骤 ${f.step} / ${f.total}</span><strong>${f.action}</strong><progress value="${f.step}" max="${f.total}"></progress></div><div class="teach-narration" aria-live="polite"><p><b>为什么</b> ${f.why}</p><p><b>结果</b> ${f.result}</p><small>接下来：${f.next}</small></div><div class="teach-scroll"><div class="teach-graph" style="height:${f.height}px"><svg class="teach-links" viewBox="0 0 1000 ${f.height}" preserveAspectRatio="none" aria-hidden="true">${f.edges.map((e,i)=>{const a=positions.get(e.from),b=positions.get(e.to),x1=a.x*10+105,y1=a.y*3.3+40,x2=b.x*10+105,y2=b.y*3.3+40;return `<g data-edge="${i}" class="${e.step<=f.step?'available':'pending'}"><path d="M${x1} ${y1} Q${(x1+x2)/2} ${y1} ${x2} ${y2}"/><text x="${(x1+x2)/2}" y="${(y1+y2)/2-8}">${esc(e.label)}</text></g>`;}).join('')}</svg>${f.nodes.map(v=>`<section class="teach-node ${v.kind} ${v.reveal>f.step?'pending':''}" data-teach-node="${v.id}" data-reveal="${v.reveal}" style="left:${v.x}%;top:${v.y*3.3}px"><button type="button" data-inspect-node="${esc(v.inspect)}">${v.title}</button>${bullets(v.value)}</section>`).join('')}</div></div><p class="teach-provenance">${f.source}</p>${detail?`<details class="teaching-detail"><summary>展开完整张量视图与对象选择</summary>${detail}</details>`:''}</div>`;
}

// Small keyed scene reconciler. Unchanged graph elements survive every microstep.
function reconcile(old, fresh) {
  if(old.nodeType!==fresh.nodeType||old.nodeName!==fresh.nodeName){old.replaceWith(fresh.cloneNode(true));return;}
  if(old.nodeType===3){if(old.data!==fresh.data)old.data=fresh.data;return;}
  if(old.nodeType!==1)return;
  for(const a of [...old.attributes])if(!fresh.hasAttribute(a.name)&&!(old.tagName==='DETAILS'&&a.name==='open'))old.removeAttribute(a.name);
  for(const a of fresh.attributes)if(old.getAttribute(a.name)!==a.value)old.setAttribute(a.name,a.value);
  const before=[...old.childNodes],after=[...fresh.childNodes];
  for(let i=0;i<after.length;i++){if(before[i])reconcile(before[i],after[i]);else old.append(after[i].cloneNode(true));}
  for(let i=after.length;i<before.length;i++)before[i].remove();
}

export function createTeachingPlayer() {
  let animations=[],transients=[],identity='',lastStep=-1,lastHTML='',activeRoot,lastReduced=false,revision=0;
  const nodeIdentities=new WeakMap();let nextIdentity=0;
  const state={stage:0,step:0,status:'idle',focus:[],input:null,output:null};
  const status=value=>{state.status=value;if(activeRoot)activeRoot.dataset.animationStatus=value;};
  const clear=()=>{revision++;for(const a of animations)a.cancel();for(const e of transients)e.remove();animations=[];transients=[];};
  function animate(el,frames,options){if(!el?.animate)return;const a=el.animate(frames,{fill:'both',easing:'ease-in-out',...options});animations.push(a);return a;}
  return {
    state,
    get progress(){const a=animations[0];return a?Math.min(1,(Number(a.currentTime)||0)/(Number(a.effect?.getTiming().duration)||1)):1;},
    pause(){for(const a of animations)if(a.playState==='running')a.pause();status('paused');},
    resume(){for(const a of animations)if(a.playState==='paused')a.play();status('playing');},
    cancel(){clear();status('idle');},
    mount(root,f,html,{duration=900,reduced=false}={}){
      const sameContext=identity===f.context,sameStep=lastStep===f.step;
      // Inspector and depth changes do not restart or destroy an in-flight scene.
      if(activeRoot===root&&sameContext&&sameStep&&html===lastHTML&&reduced===lastReduced)return;
      const oldBars=new Map();root.querySelectorAll?.('[data-teach-node] [data-morph]').forEach(e=>oldBars.set(e.closest('[data-teach-node]').dataset.teachNode+':'+e.dataset.morph,{width:e.style.width,left:e.style.left}));
      const oldRope=new Map();root.querySelectorAll?.('.teach-rope line').forEach(el=>oldRope.set(el.getAttribute('class'),[Number(el.getAttribute('x2')),Number(el.getAttribute('y2'))]));
      clear();
      if(root.ownerDocument?.createElement){const t=root.ownerDocument.createElement('template');t.innerHTML=html;if(sameContext&&root.firstElementChild)reconcile(root.firstElementChild,t.content.firstElementChild);else root.replaceChildren(t.content.cloneNode(true));}
      else root.innerHTML=html; // Non-browser test hosts and cold rendering.
      activeRoot=root;identity=f.context;lastStep=f.step;lastHTML=html;lastReduced=reduced;
      root.querySelectorAll?.('[data-teach-node]').forEach(el=>{if(!nodeIdentities.has(el))nodeIdentities.set(el,++nextIdentity);el.dataset.nodeInstance=String(nodeIdentities.get(el));});
      state.stage=f.stage;state.step=f.step;status('settled');state.focus=f.edges.filter(e=>e.step===f.step).map(e=>e.to);state.input=f.nodes.filter(v=>v.reveal===0).map(v=>v.value);state.output=f.result;
      if(reduced||!root.getBoundingClientRect)return;
      const graph=root.querySelector('.teach-graph');if(!graph)return;
      const advancing=sameContext&&!sameStep&&f.step>0;
      if(sameContext&&!sameStep){
        const focus=f.nodes.filter(v=>v.reveal===f.step).at(-1),target=focus&&graph.querySelector(`[data-teach-node="${focus.id}"]`),scroller=root.querySelector('.teach-scroll');
        if(target&&scroller)scroller.scrollTop=Math.max(0,target.offsetTop-(scroller.clientHeight-target.offsetHeight)/2);
      }
      root.querySelectorAll('[data-teach-node]').forEach(el=>{
        if(advancing&&Number(el.dataset.reveal)===f.step){
          const incoming=f.edges.find(e=>e.to===el.dataset.teachNode&&e.step===f.step),origin=incoming&&root.querySelector(`[data-teach-node="${incoming.from}"]`),a=origin?.getBoundingClientRect(),b=el.getBoundingClientRect();
          animate(el,[{opacity:0,transform:a?`translate(${a.left-b.left}px,${a.top-b.top}px) scale(.35)`:'translateY(16px) scale(.94)'},{opacity:1,transform:'none'}],{duration:duration*.65,delay:duration*.25});
          el.querySelectorAll('[data-morph]').forEach(bar=>animate(bar,[{width:'0%'},{width:bar.style.width}],{duration:duration*.6,delay:duration*.4}));
        }else if(sameStep&&sameContext){el.querySelectorAll('[data-morph]').forEach(bar=>{const prev=oldBars.get(el.dataset.teachNode+':'+bar.dataset.morph);if(prev)animate(bar,[prev,{width:bar.style.width,left:bar.style.left}],{duration});});}
      });
      if(advancing){
        const bounds=graph.getBoundingClientRect();
        for(const e of f.edges.filter(e=>e.step===f.step)){
          const from=graph.querySelector(`[data-teach-node="${e.from}"]`),to=graph.querySelector(`[data-teach-node="${e.to}"]`);if(!from||!to)continue;
          const a=from.getBoundingClientRect(),b=to.getBoundingClientRect(),chip=root.ownerDocument.createElement('span');chip.className='teach-packet';chip.textContent=e.label;graph.append(chip);transients.push(chip);
          const x=a.left-bounds.left+a.width/2,y=a.top-bounds.top+a.height/2,xx=b.left-bounds.left+b.width/2,yy=b.top-bounds.top+b.height/2;
          animate(chip,[{transform:`translate(${x}px,${y}px) translate(-50%,-50%)`,opacity:0},{opacity:1,offset:.1},{transform:`translate(${(x+xx)/2}px,${y}px) translate(-50%,-50%)`,offset:.45,opacity:1},{transform:`translate(${xx}px,${yy}px) translate(-50%,-50%)`,opacity:0}],{duration});
        }
        root.querySelectorAll('[data-term]').forEach(el=>{const i=Number(el.dataset.term);animate(el,[{opacity:.12,transform:'translateY(8px)'},{opacity:1,transform:'none'}],{duration:duration*.3,delay:i*duration*.17});});
        if(f.stage===0&&f.step===1)root.querySelectorAll('[data-teach-node="bytes"] code').forEach((el,i)=>animate(el,[{opacity:0,transform:'translate(-40px,-16px)'},{opacity:1,transform:'none'}],{duration:duration*.4,delay:i*duration*.025}));
        if(f.stage===0&&f.step===2)root.querySelectorAll('[data-merge-part]').forEach(el=>animate(el,[{transform:`translateX(${el.dataset.mergePart==='left'?-14:14}px)`,opacity:.3},{transform:'none',opacity:1}],{duration}));
        if(f.stage===8&&f.step===2){const dot=root.querySelector('[data-silu-dot]');if(dot)animate(dot,JSON.parse(dot.dataset.curveFrames),{duration});}
        if(f.stage===4&&f.step===6)root.querySelectorAll('[data-mask="true"]').forEach(el=>animate(el,[{clipPath:'inset(0 0 100% 0)'},{clipPath:'inset(0)'}],{duration}));
        if(f.stage===10&&f.step===3)root.querySelectorAll('.dropped').forEach(el=>animate(el,[{opacity:1,transform:'none'},{opacity:.25,transform:'translateX(8px)'}],{duration}));
        if(f.stage===10&&f.step===5){const pointer=root.querySelector('[data-sample-pointer]');if(pointer)animate(pointer,[{left:'0%'},{left:pointer.style.left}],{duration});}
      }
      if(f.stage===3&&f.step>=5){for(const kind of ['rope-after','rope-k-after']){
        const line=root.querySelector('.'+kind),before=root.querySelector('.'+kind.replace('after','before'));if(!line||!before)continue;
        const prev=sameStep?oldRope.get(kind):[Number(before.getAttribute('x2')),Number(before.getAttribute('y2'))];if(!prev)continue;
        const dx=Number(line.getAttribute('x2'))-70,dy=Number(line.getAttribute('y2'))-65,angle=Math.atan2(prev[1]-65,prev[0]-70)-Math.atan2(dy,dx),scale=Math.hypot(prev[0]-70,prev[1]-65)/(Math.hypot(dx,dy)||1);
        animate(line,[{transform:`rotate(${angle}rad) scale(${scale})`},{transform:'none'}],{duration});
      }}
      if(animations.length){
        status('playing');const version=revision;
        const update=()=>{if(version!==revision)return;const a=animations[0];root.dataset.animationProgress=String(a?Math.min(1,(Number(a.currentTime)||0)/(Number(a.effect?.getComputedTiming().endTime)||1)):1);if(state.status==='playing'||state.status==='paused')globalThis.requestAnimationFrame?.(update);};update();
        Promise.allSettled(animations.map(a=>a.finished)).then(()=>{if(version===revision&&state.status==='playing'){status('settled');root.dataset.animationProgress='1';}});
      }
    },
  };
}
