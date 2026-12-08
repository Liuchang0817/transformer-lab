# Attention 局部引导课交付

只改现有第 05 阶段（索引 4）。第 06 阶段 Attention Aggregation 以及其他十个阶段保留原课程和视图，不推广此样板。工作台的四区布局、底部控制栏和真实生成入口保持原样。

## 使用

选择左侧第 05 阶段。从固定正文「你叫什么名字」的真实 Token 按钮中选择追踪对象，再用底部下一步逐步学习。按钮显示真实 Token ID 和完整序列位置；Token 与中文字符不一一对应。切换 Query Head 使用局部控件，不修改 QKV 等其他阶段的 Head/Token 教学选择。Layer 和轮次沿用现有工作台。

23 个微步骤分为九课，默认逐步操作，支持上一步、播放/暂停/继续、微步骤重播、阶段重播。第 23 步停留在原工作区，自由选择 Score/Scale/Mask/权重/A×V；不自动跳到第 06 阶段。可以保存一个 Query 的真实权重行，再切换另一个 Query 对照同一 Key 的权重。Head/Layer/轮次不同会提示重新保存，不作误导比较。

三句讲解继续使用原有说明位置，仅在本模块滚动时保持可见。没有增加独立页面或大型面板。

## 修改清单

| 文件 | 用途 |
| --- | --- |
| attention-course.js（新增） | 本地 9 课、23 步三句文案和 7 个理解问题 |
| attention-lesson.js（新增） | 仅第 05 阶段的组件适配、局部 Token/Head/比较状态与作用域样式 |
| app.js | stage===4 条件分支接入原控制、检查器和生命周期；其他分支保留原调用 |
| .github/workflows/pages.yml | 部署时复制两个局部模块 |
| tests/browser-attention-course.mjs（新增） | 新小课实际浏览器操作与截图 |
| tests/attention-scope.mjs（新增） | 对照 dcd374a 校验 19 个原有核心/课程/布局文件及 11 阶段范围 |
| tests/browser-attention-regression.mjs（新增） | 原浏览器教学测试复用，仅跳过已由新套件覆盖的第 05 阶段 |
| tests/computation-lessons.mjs | VM 注入新增模块；仅调整 Attention 不再自动跳阶段的断言，所有数学核对保留 |
| ATTENTION_LESSON.md、docs/attention-course/（新增） | 文案、边界、范围证明、真人测试方案及实际截图 |

## 与原矩阵和真实数据的关系

1. Qwen2Tokenizer 与 prepareQuestion 原样提供正文 Token、ID、模板内真实位置。没有硬编码 ID、正文 Token 个数或字符对应关系。T 是完整输入长度，包含聊天模板与当前轮已有回答，正文只是其中一段。
2. attentionMatrices 从真实前向记录读取当前层 Q/K/V、运行时权重和单头 mixed/H；头数、KV 头数和头宽使用 tensorConfig。GQA 映射为 floor(queryHead / (heads/kvHeads))，没有为每个查询头伪造 K/V。
3. Q/K/V 课使用原 MatrixView 三个实例；其余课直接调用原 createMatrixWorkbench、prepareTeaching、paintTeaching 和 inspector。QKᵀ、转置、缩放、Mask、Softmax 与 A×V 都沿用原组件。进入 A×V 时只向局部实例传入 stage=5 以复用现有场景，不修改第 06 阶段的课程或状态。
4. Mask 前分数、稳定化、指数、完整分母和局部乘加是用真实输入做的只读教学复算，界面与原覆盖层明确标记。最终 Attention 权重与输出取运行时记录；不写模型张量，不触发 prefill/append。
5. 为同时看见 −∞ 与非零汇总，Mask 步骤主动选择追踪位置之后的 Key；A×V 入口回到可访问的局部起点。自由探索不强制这些选择，用户可以任意检查其他行列和 k。
6. 本课公式 O=AV 的 O 是单个头的 Attention Output，对应运行时 H；不同于后续 Output Projection 阶段的 O。后续是多头拼接、投影、残差，而非直接得到预测 Token。

## 全部微步骤和中文讲解

每行三句对应界面「正在发生／为什么／得到了什么」。

| 步 | 课 | 正在发生 | 为什么 | 得到了什么 |
| --- | --- | --- | --- | --- |
| 1 | 1 为什么需要 Attention？ | 选择「你叫什么名字」中的一个真实 Token。 | 单个 Token 的表示需要结合上下文，才能参与下一步预测；这不是给汉字手工贴语义标签。 | 追踪问题：模型处理这个 Token 时，如何利用上下文中其他 Token 的信息？ |
| 2 | 1 先建立直觉 | 观察当前 Token 可使用的历史位置。 | 可以把 Attention 理解为先比较相关程度，再按比例汇总内容；比例由模型学得的向量计算，不能直接当成人类语义解释。 | 当前行是一份信息分配方案，下一课先认识产生它的 Q、K、V。 |
| 3 | 2 认识 Q、K、V | 展开选中 Head 的真实 Q（查询）、K（匹配依据）、V（内容）切片，对照完整投影维度。 | 同一输入经不同投影形成三种表示。Q 问“找什么”，K 用于比较，V 提供实际汇总的内容。 | 行是序列位置，列是头内特征维度；一个元素是某位置某特征的数值，不是一个汉字或一个词义。 |
| 4 | 2 理解行、列与共享头 | 定位追踪 Token 的 Q、K、V 行，并对照其他位置。 | 同一个 Query Head 使用对应共享 KV Head 的 K/V；GQA 并不是每个 Query Head 都有独立的 K/V。 | 当前图中每个单头切片为 [T,d]，不是完整 Q/K/V 投影；同一个 Q Head 与对应共享 KV Head 的 K/V 配对。 |
| 5 | 3 为什么计算 QKᵀ？ | 提出问题：当前 Token 应该从哪些位置获取信息？ | 一个 Q 向量与一个 K 向量逐维相乘再求和，得到一对位置的匹配分数。分数还不是概率。 | 选中 Score[i,j]，把第 i 个 Query 与第 j 个 Key 对应起来。 |
| 6 | 3 为什么转置 K？ | 把 K 的位置轴转到列方向，展示 Kᵀ。 | 本课计算使用单头切片：Q 是 [T,d]，K 是 [T,d]，直接相乘内维度不匹配；转置后 Kᵀ 为 [d,T]。 | [T,d] × [d,T] = [T,T]：每个查询位置与每个键位置各有一分，行是 Query，列是 Key。 |
| 7 | 3 看见真实点积 | 选中 Query 行和 Key 列，逐项相乘。 | 同一特征维度的两数配对。完整 d 项共同决定这两个位置的匹配程度。 | 局部乘积与完整求和同时保留；Mask 前分数是由真实 Q/K 只读复算的局部教学计算。 |
| 8 | 3 形成二维 Score | 累加所选位置的乘积，保留完整二维分数矩阵。 | 一个点积只得到一个元素；遍历所有 Query–Key 配对，才得到 T×T 的矩阵。 | Score[i,j] 是查询 i 对键 j 的匹配分数，下一步调整分数的尺度。 |
| 9 | 4 为什么需要缩放？ | 将匹配分数除以 √dₖ。 | dₖ 是每个查询/键向量的特征数。独立且尺度相近的分量下，点积方差随 dₖ 增长；缩放能减轻 Softmax 过度集中，不是保证任何输入都方差为 1。 | 左侧保留原始点积，右侧展示真实头宽下的缩放分数，随后决定哪些位置可以访问。 |
| 10 | 5 先想一想：能看到未来吗？ | 先观察尚未遮挡的分数，思考当前 Token 能否读取后面的 Token。 | 如果预测当前位置时读到了后面的内容，你认为学到的是预测能力，还是提前看到了答案？ | 暂不应用 Mask，也不揭示遮挡结果。先作出判断，再点下一步验证实际的访问边界。 |
| 11 | 5 应用 Causal Mask | 在真实二维分数矩阵中逐步遮住未来位置。 | 第 i 行仅允许 j≤i。Mask 在可访问位置为 0，在未来位置为 −∞。 | 分数加上 Mask 后，未来位置成为 −∞；因为 exp(−∞)=0，它们在 Softmax 中贡献为 0。 |
| 12 | 5 核对访问边界 | 定位所选 Query 的可访问区与未来区。 | Mask 按完整序列位置判断，不按屏幕窗口或正文 Token 编号判断；聊天模板也占真实位置。 | 当前行的未来格子明确显示 −∞，不是仅用灰色覆盖仍然参与计算的数。 |
| 13 | 6 Softmax 为什么按行？ | 固定一个 Query 行，读取 Mask 后的分数。 | 一行代表同一个 Token 向不同 Key 分配注意力；应该在这一行的 Key 之间比较，而不是混合不同 Query 的预算。 | A=Softmax(S+Mask)，每个 Query 独立得到一行权重。 |
| 14 | 6 先稳定数值 | 从本行所有分数减去同一个最大值。 | 同减常数不改变指数之间的比例，又能避免大正数取指数时溢出。 | 得到 s−max(s)；未来位置仍为 −∞。 |
| 15 | 6 把分数变成非负贡献 | 对稳定化分数取指数。 | 指数把有限分数变成正数，匹配程度较高的位置通常有更大的相对贡献。 | exp(s−max) 用于比较比例；Mask 位置的指数严格为 0。 |
| 16 | 6 计算整行分母 | 累加完整可访问行的所有指数。 | 屏幕只显示局部切片，不能仅用可见格子求分母；每个可访问 Key 都必须参与。 | 得到统一分母 Σ exp(s−max)，下一步用它归一化每个位置。 |
| 17 | 6 形成真实权重 | 各位置指数除以同一行的分母。 | 每个位置占总贡献的一部分，因此有效权重之和为 1（浮点计算允许微小舍入误差）。 | 右侧显示运行时真实 Attention Weight；未来位置为 0，权重将作为汇总 V 的系数。 |
| 18 | 7 为什么还要乘 V？ | 同时展示 Attention Weight、Value 和输出矩阵。 | 权重只有“取多少”的比例，不含要取的内容。Value 是各位置提供的内容表示，必须按这些比例汇总。 | [T,T] × [T,d] = [T,d]；每个 Query 得到一条 d 维 Attention Output。 |
| 19 | 7 选一个输出分量 | 选择输出 O[i,d]，对齐第 i 行权重和第 d 列 Value。 | 每个 Key 提供这个特征上的一份内容，以同一 Query 行的权重乘上它。 | A[i,k] 与 V[k,d] 按位置 k 配对；本课 O 对应项目运行时的单头 H，尚未执行输出投影。 |
| 20 | 7 逐项加权与累加 | 观察真实权重乘 Value，以及前缀累加。 | 不能只取最大权重的位置；所有可访问位置都可以贡献内容，Value 的分量可以为负。 | 局部乘加与完整上下文求和对照，最终输出读运行时 H，而不是用动画覆盖模型。 |
| 21 | 7 获得追踪 Token 的输出 | 定位当前追踪 Token 的完整单头输出行。 | 这条向量已经混合了可访问上下文的内容，但仍保留这个 Query 位置的身份。 | 不同头的输出随后拼接、经过输出投影，再与残差相加；本课不改变那些阶段。 |
| 22 | 8 用一条数据流总结 | 回顾 Q、K → QKᵀ → Scale → Mask → Softmax → A×V → Attention Output。 | 匹配回答“哪些位置相关”，缩放稳定尺度，Mask 限制访问，Softmax 分配比例，V 提供内容。 | 得到可供后续投影使用的上下文表示，而不是直接得到下一个 Token；下一个 Token 还需要后续层、Logits 与采样。 |
| 23 | 9 自由探索 | 在同一工作区切换 Token、Query Head、矩阵行列与输出分量。 | 不同位置和不同头可以有不同的注意力分配；比较时先固定 Layer、轮次和 Head，避免混淆变化来源。 | 引导已完成。可切换 Score、Mask、权重或 A×V；检查任意元素与局部乘加，不会启动新的模型推理。 |

## 实际截图

[提出问题](docs/attention-course/01-question.png) · [Q/K/V 与行列含义](docs/attention-course/02-qkv-meaning.png) · [真实点积](docs/attention-course/03-qk-dot.png) · [因果 Mask](docs/attention-course/05-causal-mask.png) · [Softmax](docs/attention-course/06-softmax.png) · [A×V 汇总](docs/attention-course/07-weighted-sum.png) · [总结与理解问题](docs/attention-course/08-review.png)

[1024px 自由探索](docs/attention-course/09-explore-1024.png) · [390px](docs/attention-course/09-explore-390.png) · [360px](docs/attention-course/09-explore-360.png)

## 测试

运行本地服务 python serve.py --port 8880 后：

~~~text
node tests/attention-scope.mjs
node tests/browser-attention-course.mjs
node tests/browser-attention-regression.mjs
node tests/computation-lessons.mjs
node tests/workbench-shell.mjs
node tests/matrix-engine.mjs
node tests/lesson-motion.mjs
node tests/lesson-rendering.mjs
node tests/worker-protocol.mjs
node tests/learning-math.mjs
node tests/inference-explorer.mjs
node tests/model-cache.mjs
node build.mjs
~~~

新浏览器套件逐步操作 23 步，每步核对三句文案，并检查回退、微步骤/阶段重播、暂停帧不变及续播、局部 Token/Head、Q8→KV2、任意输出分量与 k、比较、自由探索不跳阶段、1440/1024/390/360px、其他 11 工作区可用和真实单 Token 生成。教学过程中审计 append=0、prefill=1（仅启动时执行）。

原数学回归保留 116 组真实矩阵核对、124 个旧教学数值画面、832 个计算场景和 180 个检查器视图；旧课程数值仍用于验证原接口，不将其 12 步 Attention 文案算作本轮新课程。

本次自动化结果：新课 23 步及自由探索、前后/重播、暂停续播、局部选择与比较、1440/1024/390/360px、真实生成全部通过；其他 11 阶段原有 100 个微步骤、回退重播、快速切换、读取失败重试、减少动态效果和 K/V 回放全部通过。两套浏览器均无脚本错误。19 文件范围校验、原 116 组真实矩阵核对与 832 个计算场景、工作台/矩阵/状态机/协议/数学/采样/缓存测试通过。

## 其他模块未修改的证明

[SCOPE_PROOF.json](docs/attention-course/SCOPE_PROOF.json) 逐文件给出 SHA-256，对照 dcd374a。仅把 Windows CRLF 规范为 Git 的 LF，其余内容完全一致：lesson-curriculum.js、lesson-motion.js、matrix-lesson.js、lesson-dom.js、matrix-view.js、matrix-workbench.js、tensor-data.js、tensor-inspection.js、qwen2-runtime.js、qwen2-worker.js、qwen2-tokenizer.js、engine.js、model-cache.js、learning-content.js、learning-lab.js、workbench-view.js、teaching-animation.js、page.html、style.css。原页面和样式源码未改动，因此无需新的 index.html 布局。app.js 的接入均在第 05 阶段分支内，新样式只在 Attention 组件存在时生效，退出后销毁。

## 真人理解测试：待进行

用户已明确选择“暂时没有，先交付待测样板”。本轮没有可联系的真实学生，因此不声称已经通过学生体验验收；自动化不能证明学习成效。建议找一位会基本 Python/线性代数但未深入学习 Attention 的学生，不先给答案，独立按下一步操作后，用自己的话回答以下问题。记录其原话、卡住的步骤、是否依赖公式背诵，再对照判据。

| 问题 | 通过判据（给验收者看，体验前不要先给学生） |
| --- | --- |
| Q、K、V 分别是什么？ | Q 是查询表示，K 是匹配依据，V 是待汇总的内容；三者由不同投影产生。 |
| 为什么 Q 要乘 K 的转置？ | 要把每个 Q 行与每个 K 行做点积；转置让内维度 d 对齐。 |
| 为什么得到 T×T 矩阵？ | 有 T 个 Query 和 T 个 Key，每一对位置各产生一个分数，行列都是序列位置。 |
| 为什么需要 Causal Mask？ | 自回归预测不能读取未来答案；j>i 的位置置 −∞，使后续权重为 0。 |
| Softmax 为什么按行计算？ | 每一行是同一个 Query 向所有 Key 分配的比例，一行各自归一化为 1。 |
| 为什么最终要乘 V？ | 权重只给贡献比例，V 才提供实际内容；A×V 得到加权汇总向量。 |
| Attention Output 对后续计算有什么作用？ | 它是包含上下文的单头表示，会与其他头拼接，经输出投影和残差继续送入后续计算。 |

尚未完成的验收只有真人学生测试；原因是目前没有体验者。长上下文和低端移动真机性能测试也未开展，移动端结果来自 Chrome 视口模拟。本次停止在 Attention 样板，不推广至其他阶段。

## 局部修正：完整投影 / Head 与乘加语义

本次仅修正 Attention 的说明和显示标签，23 步的课次、顺序、效果和数据读取不变。

- 完整 Q/K/V 的投影宽度来自运行时 tensorConfig.tensors 的 q_proj/k_proj/v_proj 输出维度；头数和头宽来自同一配置。当前模型 Q 为 [T,896] = 14×64，K/V 各为 [T,128] = 2×64。当前图中 Q、K、V 都是选中的单头切片 [T,64]，并显示该 Head 在完整投影中的列范围。不是把完整 K/V 拆成 14 份。
- QKᵀ 的局部公式、当前项和表头使用 Q[i,k] × K[j,k]，其中 K[j,k] 对应转置矩阵的 [k,j]。A×V 使用 A[i,k] × V[k,d]，输出 O[i,d] 对应运行时单头 H。
- 标签在 Attention 局部实例上适配：底层 paintTrace、完整表达式与 inspector 的数值仍来自原组件。只处理文本节点和名称，不改 Tensor、dotTrace、乘积、前缀和、最终输出或原矩阵渲染引擎。
- 按“其他 11 阶段不变”的范围，矩阵加法和 SwiGLU 所在原阶段未改动；本次映射不会应用到那些阶段，也不会把 SiLU(Gate) 的真实运算改称原始 Gate 相乘。

本次仅修改 attention-course.js、attention-lesson.js、tests/browser-attention-course.mjs、tests/browser-matrix-engine.mjs、本文，并新增 tests/attention-labels.mjs 与三张修正截图。原矩阵浏览器测试只把 Attention 的 Head 入口切换为已存在的局部选择器，数值断言全部保留。

新增 tests/attention-labels.mjs 验证实际配置与另一组不同配置、Head 列范围、K 转置索引、A×V 的 d 索引、标签重复刷新、数字 HTML 保持不变及其他运算不被替换。浏览器验收增加完整/单头说明、两类表头/当前项、修改 k 后的 V 标签和完整表达式检查。

本次实际截图：[完整投影和单头关系](docs/attention-label-fix/02-qkv-meaning.png) · [Q/K 乘加](docs/attention-label-fix/03-qk-dot.png) · [Attention Weight / V 乘加](docs/attention-label-fix/07-weighted-sum.png)。原截图目录保留供对照。

本次验证结果：新增维度/语义标签测试、23 步 Attention 浏览器验收、其他 11 阶段 100 步回归、原工作台和矩阵浏览器测试（94 条有界张量回复）、116 组真实矩阵数值核对、832 个计算场景，以及原单元/协议/数学/采样/缓存/服务/构建测试全部通过。无浏览器脚本错误。核心文件范围证明继续通过。
