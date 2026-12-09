// Local curriculum for stage 05 only. The other eleven curricula are untouched.
const s=(lesson,title,action,why,result,tab,effect)=>({lesson,title,action,why,result,tab,effect});
export const ATTENTION_COURSE=[
 s(1,'模型拿什么来比较不同 Token？','认识当前 Token 的 Q、K、V 单头向量。','X 是当前层归一化后的输入；三套学习投影形成查询、匹配和内容表示。','当前只显示单头局部；Q/K 在投影后还经过 RoPE。','qkv','row'),
 s(2,'当前 Token 如何匹配上下文？','用当前 Query 与各位置 Key 做点积，得到一行分数。','Query 与每个 Key 的同维特征相乘求和；K 转置使特征轴对齐，除以 √dₖ 稳定尺度。','为什么只看一行？一个 Query 与全部 Key 的结果，就是完整 T×T 矩阵的一行。','score','products'),
 s(3,'当前 Token 可以看到未来吗？','给当前 Query 的分数应用因果 Mask。','预测时不能读取后面的答案；按完整序列位置将未来分数设为 −∞。','未来位置的指数因此为 0。下一步只在本行可访问位置间分配权重。','mask','mask'),
 s(4,'分数如何变成注意力权重？','对同一行分数稳定化、取指数并归一化。','每行是一个 Query 的分配方案；减最大值避免溢出，指数给出非负贡献，除以整行指数和后权重和为 1。','得到真实 Attention Weight，未来位置权重为 0；它表示取多少，不是内容本身。','softmax','probability'),
 s(5,'有了权重，怎样获取内容？','把权重与对应 Value 特征相乘并累加。','Attention Weight 决定取多少，Value 提供取什么；所有可访问位置共同贡献输出。','选中一个输出维度 d，看 A[i,k] × V[k,d] 的局部贡献与完整和。','aggregate','accumulate'),
 s(6,'Attention 为这个 Token 带来了什么？','展示当前追踪 Token 的 Attention Output。','它聚合了可访问上下文的内容，与原始输入表示作用不同；此处是单头输出，不是最终生成 Token。','接下来多头拼接、输出投影和残差会继续处理它。需要更多数值时进入同一工作区的自由探索。','output','result'),
];
export const ATTENTION_QUESTIONS=[
 ['Q、K、V 分别是什么？','Q 是查询表示，K 是匹配依据，V 是待汇总的内容；三者由不同投影产生。'],
 ['为什么 Q 要乘 K 的转置？','要把每个 Q 行与每个 K 行做点积；转置让内维度 d 对齐。'],
 ['为什么得到 T×T 矩阵？','有 T 个 Query 和 T 个 Key，每一对位置各产生一个分数，行列都是序列位置。'],
 ['为什么需要 Causal Mask？','自回归预测不能读取未来答案；j>i 的位置置 −∞，使后续权重为 0。'],
 ['Softmax 为什么按行计算？','每一行是同一个 Query 向所有 Key 分配的比例，一行各自归一化为 1。'],
 ['为什么最终要乘 V？','权重只给贡献比例，V 才提供实际内容；A×V 得到加权汇总向量。'],
 ['Attention Output 对后续计算有什么作用？','它是包含上下文的单头表示，会与其他头拼接，经输出投影和残差继续送入后续计算。'],
];
export const attentionPlan=step=>({stage:4,step,total:ATTENTION_COURSE.length,...(ATTENTION_COURSE[Math.max(0,step-1)])});
