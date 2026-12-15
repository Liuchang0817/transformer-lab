// Reuse the established RMSNorm view, never its Attention-preceding tensors.
import {renderRmsNorm,rmsRecord} from './rmsnorm-lesson.js';
export const FFN_RMS_COURSE=[
 {title:'FFN 前为什么还需要归一化？',action:'认识 Attention 残差相加后的 FFN 输入'},
 {title:'均方根究竟如何计算？',action:'用完整 FFN 输入向量计算均方根'},
 {title:'归一化后为什么还要乘以 γ？',action:'用独立 γ 得到 SwiGLU FFN 的输入'},
];
export function ffnRmsRecord({lesson,selected=0,trackedToken,rows,norms,config,layer=0,ids}){
 const token=trackedToken??lesson?.tokens[selected],record=token&&rows?.[token.position]?.layers[layer];
 if(!record||!config||ids?.[token.position]!==token.id)return null;
 const data=rmsRecord({input:record.residual,normalization:record.rms2,gamma:norms?.blocks[layer]?.rms2});
 return data?.width===config.width?{...data,token,layer,record}:null;
}
// Replace named regions of the shared view; fail explicitly if its DOM contract
// changes. Formulas, local arithmetic, vectors and layouts remain shared.
function between(html,start,end,content){const a=html.indexOf(start),b=html.indexOf(end,a+start.length);if(a<0||b<0)throw new Error('RMSNorm 共享教学区域结构已改变');return html.slice(0,a+start.length)+content+html.slice(b);}
export function renderFfnRmsNorm(o){
 const data=ffnRmsRecord(o),page=o.page??1,rows=[],blocks=[];
 // This read-only presentation facade exposes FFN's residual/rms2/own gamma to
 // the existing view's legacy field names. No model tensor is overwritten.
 if(data){rows[data.token.position]={layers:[]};rows[data.token.position].layers[o.layer??0]={input:data.input,rms1:data.record.rms2};blocks[o.layer??0]={rms1:data.gamma};}
 let html=renderRmsNorm({...o,rows,norms:{blocks}})
  .replaceAll('data-rms-lesson=true','data-ffn-rms-lesson=true')
  .replace('class="embedding-intro rmsnorm-lesson"','class="embedding-intro rmsnorm-lesson ffn-rmsnorm-lesson" data-norm-source="ffn"')
  .replace(/<h2>RMSNorm · [^<]*<\/h2>/,`<h2>FFN RMSNorm · ${page}/3 · ${FFN_RMS_COURSE[page-1].title}</h2>`)
  .replace('Attention 前 · 第 ','FFN 前 · 第 ');
 if(!data)return html.replace('Attention 前，对当前 Token 的完整隐藏向量独立计算。','FFN 前，对 Attention 残差相加后的完整隐藏向量独立计算。');
 if(page===1){
  html=between(html,'<section class="ei-rule rn-rule">','</section><section class="ei-main rn-main">','<div><math display="block"><msub><mi>H</mi><mn>2</mn></msub><mo>=</mo><msub><mi>RMSNorm</mi><mi>FFN</mi></msub><mo>(</mo><msub><mi>H</mi><mn>1</mn></msub><mo>)</mo></math></div><div class="rn-rule-caption">x = H₁ = X + A：先完成 Attention 残差相加，再对新表示进行归一化。</div>');
  html=html.replace('当前 Token 的真实输入 x','FFN RMSNorm 的真实输入 x = H₁');
  html=between(html,'<section class="rn-purpose-explanation">','</section></div></section><section class="rn-explanation">',`<h3>为什么需要第二次 RMSNorm？</h3><p class="fr-before">前段：H₀ = RMSNorm<sub>Attn</sub>(X)，A = Attention(H₀)。</p><div class="fr-path" aria-label="Attention 输出先残差相加，再归一化后进入 FFN"><div>Attention 输出 A <span>→</span> <strong>残差相加 X + A = H₁</strong></div><div>H₁ <span>→</span> <strong>FFN RMSNorm（本页）</strong> <span>→ H₂</span></div><div>H₂ → SwiGLU FFN → F <span>→</span> H₁ + F = H₃</div></div><p class="fr-reason">Attention 和残差相加已更新隐藏表示；进入 FFN 前，再次调整整体尺度。</p><p class="fr-independent"><strong>数学原理相同，输入与 γ 各自独立。</strong></p>`);
  html=between(html,'<section class="rn-explanation">','</section><p class="ei-next">','<p>FFN RMSNorm 对 Attention 和残差连接之后的隐藏表示再次归一化，为后续 FFN 提供经过尺度调整的输入。</p>');
  html=between(html,'<p class="ei-next">','</p></article>','下一步：这个向量的均方根究竟是如何计算出来的？');
 }
 if(page===3){
  html=between(html,'<div class="rn-rule-caption">','</div></section><section class="ei-main rn-main">','本层 FFN RMSNorm 使用独立的 γ：每维对应一个训练得到的缩放参数，不一定等于 1；本实现没有额外偏置项。');
  html=between(html,'<p class="ei-next">','</p></article>','H₁ → FFN RMSNorm → H₂ → SwiGLU FFN → F。经过归一化的隐藏表示将进入 FFN，进行进一步的非线性特征变换。');
 }
 return html+'<style>.ffn-rmsnorm-lesson .fr-before{font-size:12px;line-height:1.6}.ffn-rmsnorm-lesson .fr-path{display:grid;gap:5px;margin:10px 0}.fr-path>div{padding:3px 7px;background:#f8f3ff;border-left:2px solid #ddcbef;font-size:13px;line-height:1.7}.fr-path span{color:#a17cbf}.fr-path strong{font-size:13px}.ffn-rmsnorm-lesson .fr-reason{font-size:14px;line-height:1.7}.ffn-rmsnorm-lesson .fr-independent{margin-top:7px}.ffn-rmsnorm-lesson .fr-independent strong{font-size:14px}@media(max-width:1150px){.ffn-rmsnorm-lesson .rn-purpose{grid-template-columns:minmax(0,1.35fr) minmax(0,1fr)}.ffn-rmsnorm-lesson .rn-purpose-explanation{padding-left:12px}.ffn-rmsnorm-lesson .fr-path{margin-block:7px}.fr-path>div{padding-inline:5px}}@media(max-width:760px){.ffn-rmsnorm-lesson .rn-purpose{grid-template-columns:1fr}.ffn-rmsnorm-lesson .fr-path>div{font-size:14px;padding:6px 8px}}</style>';
}
