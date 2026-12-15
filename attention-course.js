// Local curriculum for stage 05 only. The other eleven curricula are untouched.
const s=(lesson,title,action,why,result,tab,effect)=>({lesson,title,action,why,result,tab,effect});
export const ATTENTION_COURSE=[
 s(1,'模型拿什么来比较不同 Token？','认识当前 Token 的 Q、K、V 单头向量。','同一个输入 X 经过三个不同的可学习投影，形成查询、匹配和内容表示。','Q⁰ / K⁰ 为 RoPE 前的真实投影，V 不旋转；仅展示所选 Head 的前 5 个分量。','qkv','row'),
 s(2,'当前 Token 如何与上下文匹配？','用当前 Query 与各位置 Key 做点积，得到一行分数。','Query 与每个 Key 的同维特征相乘求和；K 转置使特征轴对齐，除以 √dₖ 稳定尺度。','为什么只看一行？一个 Query 与全部 Key 的结果，就是完整 T×T 矩阵的一行。','score','products'),
 s(3,'为什么需要 Causal Mask？','对照完整 Score 矩阵与 Causal Mask 后的矩阵。','自回归不能提前读未来；右上角 j>i 加 −∞。','未来权重变为 0；行是 Query，列是 Key。','mask','mask'),
 s(4,'分数如何变成注意力权重？','对同一行分数稳定化、取指数并归一化。','Softmax 按行处理：把当前 Query 的全部分数归一化成权重。','权重和为 1，未来为 0；权重表示取多少，还不是内容。','softmax','probability'),
 s(5,'模型如何真正取出上下文信息？','把权重与对应 Value 特征相乘并累加。','Attention Weight 决定取多少，Value 提供取什么；所有可访问位置共同贡献输出。','选中一个输出维度 d，看 A[i,k] × V[k,d] 的局部贡献与完整和。','aggregate','accumulate'),
 s(6,'多个 Head 如何形成最终输出？','将多个 Query Head 输出拼接，经输出投影与残差形成 Attention 子层输出。','不同 Head 学习不同子空间的上下文关系；拼接连接各 Head 的特征，输出投影融合信息，残差保留原始输入。','Zᵢ = Xᵢ + Yᵢ 更新当前 Token 的隐藏表示；点击下一步进入 FFN，不直接生成 Token。','output','result'),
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
