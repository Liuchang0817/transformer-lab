// Small adapters for the existing text, probability, and generation views.
import {rankedFor} from './computation-lesson.js';
import {choose,randomAt} from './engine.js';
import {matrix,gqaHead} from './tensor-data.js';
import {MatrixView,matrixMarkup,numberLabel as num} from './matrix-view.js';

export function createDOMLesson({root,onSelect=()=>{}}){
  let data=null,cacheViews=[],detail=null;
  const clear=()=>{
    for(const view of cacheViews)view.dispose();cacheViews=[];detail=null;
    root.querySelectorAll?.('[data-lesson-dom]').forEach(el=>{el.style.transform='';el.style.opacity='';el.style.clipPath='';delete el.dataset.lessonDom;});
  };
  return {clear,get detail(){return detail;},
    prepare(plan,o){
      clear();data={plan,o};
      root.dataset.lessonStage=String(plan.stage);root.dataset.lessonStep=String(plan.step);
      if(plan.stage===0){
        if(plan.step>0&&!o.lesson)throw new Error('真实分词记录尚未就绪');
        const level={initial:0,text:0,bytes:1,merge:2,tokens:2,ids:3,sequence:3}[plan.effect]??3;
        const groups=[['.lesson-byte-row',1],['.lesson-merge-demo',2],['.lesson-bpe-row',2],['.lesson-id-row',3],['.id-summary',3]];
        for(const [selector,reveal]of groups)root.querySelectorAll(selector).forEach(el=>{el.hidden=level<reveal;if(el.previousElementSibling?.classList.contains('scene-caption'))el.previousElementSibling.hidden=el.hidden;});
        root.querySelectorAll('.lesson-details,.inline-explanation').forEach(el=>el.hidden=plan.effect!=='sequence');
        data.elements=[...root.querySelectorAll(plan.effect==='text'?'.char-chip':plan.effect==='bytes'?'.lesson-byte-group':plan.effect==='merge'?'.lesson-merge-input,.lesson-merge-output':plan.effect==='tokens'?'.lesson-bpe-token':plan.effect==='ids'?'.id-chip':'.lesson-id-row .lesson-link-row')];
        return {detail:`真实字节 ${o.lesson?.bytes.length??0} 项；BPE 合并 ${o.lesson?.merges.length??0} 次（画面放大局部）；正文 Token ${o.lesson?.tokens.length??0} 个。`};
      }
      if(plan.stage===10&&!o.trace.logits&&plan.step>0)throw new Error('当前轮次尚无真实 Logits');
      if(plan.stage===10&&o.trace.logits){
        const cfg=o.round.config,actual=rankedFor(o.trace.logits,cfg),baseline=rankedFor(o.trace.logits,{...cfg,temperature:1,method:'sample'}).slice(0,10),topk=['topk','filter-k'].includes(plan.effect)?rankedFor(o.trace.logits,{...cfg,method:'top-k'}).slice(0,10):null;
        data.actual=actual;data.rows=actual.slice(0,10);data.base=new Map(baseline.map(r=>[r.id,r]));data.topk=topk&&new Map(topk.map(r=>[r.id,r]));
        data.random=o.round.random??randomAt(cfg.seed,o.roundIndex);data.chosen=o.round.chosen??choose(actual,data.random);
        data.elements=[...root.querySelectorAll('[data-candidate]')];
        data.rowMap=new Map(data.rows.map(r=>[r.id,r]));
        const legend=root.querySelector('.chart-legend');if(legend)legend.textContent=`全有效词表参与计算 · 温度 ${cfg.temperature} · 正式策略 ${cfg.method} · k=${cfg.k} / p=${cfg.p}；Top-k 步骤仅在未启用时作为独立对照。`;
        return {detail:plan.effect==='sample'?`${o.round.chosen===undefined?'教学预览，未写入上下文':'该轮真实选择'}：${o.tokenById(data.chosen)}；随机数 ${num(data.random)}。`:`本轮 Temperature=${cfg.temperature}，正式策略=${cfg.method}；概率按完整有效词表计算。`};
      }
      if(plan.stage===11){
        data.elements=[...root.querySelectorAll('.autoregressive-loop>div:not(.loop-back),.new-token,.loop-back,.cache-summary-node')];
        const report=o.cacheReport;
        data.generationTop=o.trace.logits?rankedFor(o.trace.logits,o.round.config)[0]:null;
        if(plan.effect==='cache'&&report&&o.modelConfig&&o.rows.length>=report.length&&report.length){
          const kv=gqaHead(o.head,o.modelConfig),n=report.length,d=o.modelConfig.headDim;
          let target=root.querySelector('.lesson-kv-records');if(!target){target=root.ownerDocument.createElement('details');target.className='lesson-kv-records';root.append(target);}
          target.open=true;target.innerHTML=`<summary>当前模型真实 K/V 前缀 · 长度 ${n}（所选轮次输入 ${o.trace.ids.length}）</summary><p class="learning-note">${report.phase}：复用 ${report.previousLength} 个位置，新计算 ${report.processed} 个位置。图中读取真实前向记录的 K/V；当前缓存总长度来自 Worker 元数据。</p><div class="operation-matrices">${['k','v'].map(key=>matrixMarkup(key,{name:`${key.toUpperCase()} Cache · KV${kv+1}`,shape:[n,d],dtype:'Float32 前向记录 / 缓存同源'})).join('')}</div>`;
          for(const key of ['k','v']){
            const source=matrix({id:key,name:`${key.toUpperCase()} Cache`,shape:[n,d],get:(i,j)=>o.rows[i].layers[o.layerIndex][key][kv*d+j]});
            const view=new MatrixView(target.querySelector(`[data-matrix-view="${key}"]`),source,{row:Math.max(0,report.previousLength),col:0},view=>{detail={title:`${source.name}[${view.state.row},${view.state.col}]`,body:`<div class="component-value"><small>真实 K/V 前向记录</small><b>${num(source.get(view.state.row,view.state.col))}</b></div><p class="learning-note">Layer ${o.layerIndex+1} · KV${kv+1} · Shape [${n}, ${d}] · Float32 · 当前模型缓存元数据长度 ${report.length}</p>`};onSelect({kind:'cache-matrix'});});
            cacheViews.push(view);view.focusCell(Math.min(n-1,report.previousLength),0);
          }
        }else root.querySelector('.lesson-kv-records')?.remove();
        return {detail:o.round.chosen===undefined?'本轮尚无实际生成选择；教学不调用模型，请在独立生成区产生 Token。':`回放真实选择 ${o.tokenById(o.round.chosen)}；所选轮次输入 ${o.trace.ids.length}，当前模型 Cache ${report?.length??'未读取'}。`};
      }
      return {};
    },
    paint(plan,p){
      if(!data||data.plan!==plan)return;
      root.dataset.lessonProgress=String(p);root.dataset.lessonEffect=plan.effect;
      if(plan.stage===0){
        const els=data.elements??[],count=els.length;
        for(const [i,el]of els.entries()){
          el.dataset.lessonDom='true';const phase=Math.min(1,Math.max(0,p*1.35-i/Math.max(1,count)*.35));
          el.style.opacity=String(.15+.85*phase);
          el.style.transform=plan.effect==='merge'?`translateX(${(el.classList.contains('lesson-merge-input')?-1:1)*18*(1-phase)}px)`:`translateY(${14*(1-phase)}px)`;
          el.style.clipPath=`inset(0 ${100*(1-phase)}% 0 0)`;
        }
      }
      if(plan.stage===10&&data.actual){
        const phase=plan.effect,raw=phase==='logits',base=['softmax','distribution'].includes(phase),filterK=['topk','filter-k'].includes(phase),filterP=['topp','cumulative','renormalize','set','sample'].includes(phase),final=['renormalize','set','sample'].includes(phase);
        let cumulative=0;
        for(const el of data.elements){
          const r=data.rowMap.get(Number(el.dataset.candidate));if(!r)continue;
          const initial=data.base.get(r.id)?.prob??r.prob,prob=base?initial:phase==='temperature'||phase==='compare'?initial+(r.prob-initial)*p:r.prob;
          const track=el.querySelector('.candidate-track'),bar=track.querySelector('i'),filtered=track.querySelector('b');
          const keep=filterK?data.topk.get(r.id)?.keep:filterP?r.keep:true;
          const value=raw?r.logit:prob,width=raw?Math.abs(value)/Math.max(...data.rows.map(r=>Math.abs(r.logit)))*50:prob*100;
          track.classList.toggle('signed',raw);bar.style.width=`${width*(.15+.85*p)}%`;bar.style.left=`${raw?value<0?50-width:50:0}%`;
          if(filtered){filtered.style.width=`${final?r.filtered*100*p:0}%`;filtered.hidden=!final;}
          el.classList.toggle('filtered',!keep);el.style.opacity=String(!keep?1-.65*p:1);el.dataset.lessonDom='true';
          el.querySelector(':scope>span:not(.candidate-rank)').textContent=raw?num(value):`${(prob*100).toFixed(3)}%`;
          const small=el.querySelector('small');cumulative+=r.prob;if(small)small.textContent=phase==='cumulative'?`累计 ${(cumulative*100).toFixed(2)}%`:keep?'保留':'过滤';
        }
        const sample=root.querySelector('.sampling-summary strong');if(sample)sample.innerHTML=phase==='sample'?`${data.o.round.chosen===undefined?'教学预览':'真实选择'}：${data.o.tokenById(data.chosen)}`:'候选集合 · 尚未展示选择';
        const summary=root.querySelector('.sampling-summary');if(summary){summary.style.transform=phase==='sample'?`translateX(${20*(1-p)}px)`:'';summary.dataset.lessonDom='true';}
      }
      if(plan.stage===11){
        const context=root.querySelector('.autoregressive-loop>div'),token=root.querySelector('.new-token'),cfg=data.o.round.config,chosen=data.o.round.chosen,T=data.o.trace.ids.length;
        if(context){context.querySelector('b').textContent=`${T+(['append','cache','loop'].includes(plan.effect)&&chosen!==undefined&&p>=.6?1:0)} tokens`;context.querySelector('small').textContent=['append','cache','loop'].includes(plan.effect)?chosen===undefined?'尚未实际追加':'该轮追加后的上下文':'本轮完整输入';}
        if(token){
          token.querySelector('b').innerHTML=chosen===undefined?'待生成':data.o.tokenById(chosen);
          token.querySelector('small').textContent=plan.effect==='logits'?'本轮实际 Logits':plan.effect==='sampling'?'本轮保存的采样设置':'下一个 Token';
          token.querySelector('span').textContent=plan.effect==='logits'?chosen!==undefined?`该 Token 的真实 Logit ${num(data.o.trace.logits[chosen])}（尚非概率）`:data.generationTop?`最高 Logit ${num(data.generationTop.logit)}（尚非概率）`:'暂无分数记录':plan.effect==='sampling'?`${cfg.method} · T=${cfg.temperature}`:chosen===undefined?'点击下方「生成 1 Token」':`真实记录 ID ${chosen}`;
          token.style.clipPath=plan.effect==='token'?`inset(0 ${100*(1-p)}% 0 0)`:'';
        }
        const effects=['context','model','logits','sampling','token','append','cache','loop'],index=effects.indexOf(plan.effect),target=data.elements[Math.min(data.elements.length-1,index<2?index:index<5?2:index===7?3:4)];
        for(const el of data.elements){el.style.opacity=el===target?String(.35+.65*p):'.65';el.style.transform=el===target?`translateX(${18*(1-p)}px)`:'';el.dataset.lessonDom='true';}
        for(const view of cacheViews){view.teaching={phase:'cache',progress:p,row:view.state.row,col:0,rowSweep:true,note:'真实缓存同源 K/V · 新增位置回放'};view.draw();}
      }
    },
  };
}
