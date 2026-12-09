# Attention 六步交互课件

本次以 `937e5ff` 为基线，只调整第 05 阶段的教学呈现。参考图仅用于信息层级和运算连接方式；保留现有工作台、真实 Qwen2.5-0.5B-Instruct 和真实 Tokenizer，不采用示意图中的模型名称、Token ID 或示例数值。

## 使用与呈现

进入第 05 阶段，点击正文「你叫什么名字」的真实 Token 按钮选择追踪位置；悬停可查看真实 ID 和序列位置。Head 选项显示 Query → 共享 KV 映射。原顶部 Layer、底部上一步/下一步、播放/暂停、微步骤重播与阶段重播保持可用，教学操作不追加模型回答。

每一步替换中央内容：问题标题、大号 MathML 公式、简短解释、必要的真实数值图、一个局部例子。底栏位置稳定，未新增独立面板。桌面公式通常为 30–32px，问题标题 23–25px，解释 15px；移动端使用局部滚动，保留必要操作和可到达的计算结果。“上下文”打开原检查器；完整维度关系按需查看。

## 六个步骤与中文讲解

| 步骤 / 核心问题 | 主要对象与公式 | 为什么 / 得到了什么 |
| --- | --- | --- |
| 1 模型拿什么来比较不同 Token？ | 当前 Token 的 Q、K、V 三条局部向量；Q⁰=XW_Qᵀ+b_Q，K⁰=XW_Kᵀ+b_K，V=XW_Vᵀ+b_V | X 是当前层归一化后的输入；三套学习投影形成查询、匹配和内容表示。Q 查询什么，K 如何被匹配，V 提供什么内容。Q/K 展示运行时 RoPE 后记录，与公式中的投影前后明确区分。 |
| 2 当前 Token 如何匹配上下文？ | Query 行 × 紧凑 Key 矩阵 → Score 行；sᵢ=qᵢKᵀ/√dₖ | 同维特征逐项相乘求和，再除以 √dₖ 稳定尺度。K 转置对齐特征轴；一个 Query 比较全部 T 个 Key 得到一行，全部 Query 合起来才是 T×T。点选 Key 或 Score、更换 Key 选项查看真实局部例子，可对照原始点积。 |
| 3 当前 Token 可以看到未来吗？ | 同一个 Query 的一行分数与 Mask 前后；S̃ᵢ=Sᵢ+Maskᵢ | 预测不能读取后面的答案。按真实完整序列位置将未来分数设为 −∞，其指数为 0；下一步只在可访问位置间分配权重。点选位置看真实数值变化。 |
| 4 分数如何变成注意力权重？ | 同一行的分数、稳定化、指数、权重四种状态；Aᵢ=Softmax(S̃ᵢ) | 每行是一个 Query 的分配方案。减最大值避免溢出，指数给出非负贡献，除以整行指数和后权重和为 1。未来位置权重为 0，权重表示取多少。可逐个切换中间状态。 |
| 5 有了权重，怎样获取内容？ | Attention Weight × 对应 Value → 当前输出维度；oᵢ=ΣₖAᵢ,ₖVₖ | 权重决定取多少，Value 提供取什么。选输出维度 d 或位置 k，观察 A[i,k]×V[k,d] 的局部贡献；完整和包含全部 T 项，终点直接读取运行时单头 H。 |
| 6 Attention 为这个 Token 带来了什么？ | 当前 Token 的完整单头输出向量；oᵢ=AᵢV | 输出聚合可访问上下文的内容，是新的表示，不是生成的词。之后还需多头拼接、输出投影和残差。可点选分量，或进入同一工作区的自由探索。 |

Q/K/V 的单头完整维度从运行时配置读取。当前模型完整 Q 为 [T,896]=14×64，K/V 为 [T,128]=2×64；当前所选 Query Head 和共享 KV Head 都是 [T,64]。这些关系在原检查器中展示，未把单头局部切片说成完整投影。

## 局部数值与完整数据的边界

- 紧凑数值图最多显示 3 个真实 Key 位置、3 个真实头内维度；每个数值带真实位置/维度索引。图中标明显示数量与完整维度，选择不改变底层张量。
- T 包含聊天模板和当前已有回答。正文的四个 Token 按钮不等于完整序列只有四个位置；Key 选择器可访问整行全部位置。
- 公式示例只展开两个代表性乘积，省略号表示其余参与项，注明完整求和项数。显示数值已舍入，使用近似符号；没有声称展示的两项就是完整和。
- Q/K、V、Attention Weight、H 直接读取现有只读矩阵接口；Score 与 Softmax 中间态复用已有只读局部复算。运行时输出与教学复算明确区分。未加入随机或伪造矩阵。
- 投影公式沿用实际权重 [out,in] 存储布局，因此写 Wᵀ，并保留真实偏置。Q⁰/K⁰ 表示 RoPE 前投影，后续匹配使用运行时 RoPE 后 Q/K。

## 自由探索保留的能力

同一工作区保留完整 Q/K/V 投影、单头 Q/K/V、QKᵀ、原始/缩放分数、二维 Causal Mask、二维 Attention Weight、Value、单头与完整多头输出。任意元素选择、全项局部乘加、行列选择、框选/缩放、Head/Layer 切换和真实张量检查仍使用原 MatrixView / MatrixMultiplication / VectorView / AttentionHeatmap。未修改这些引擎文件，也未改变真实生成操作。

## 最终运行截图

以下均由本机 Chrome 加载真实模型运行后截图，并非设计稿。

| 步骤 | 1366×768 | 1440×900 |
| --- | --- | --- |
| Q/K/V | [截图](docs/attention-courseware/section-1-1366x768.png) | [截图](docs/attention-courseware/section-1-1440x900.png) |
| QKᵀ / Scale | [截图](docs/attention-courseware/section-2-1366x768.png) | [截图](docs/attention-courseware/section-2-1440x900.png) |
| Mask | [截图](docs/attention-courseware/section-3-1366x768.png) | [截图](docs/attention-courseware/section-3-1440x900.png) |
| Softmax | [截图](docs/attention-courseware/section-4-1366x768.png) | [截图](docs/attention-courseware/section-4-1440x900.png) |
| Weight × Value | [截图](docs/attention-courseware/section-5-1366x768.png) | [截图](docs/attention-courseware/section-5-1440x900.png) |
| Attention Output | [截图](docs/attention-courseware/section-6-1366x768.png) | [截图](docs/attention-courseware/section-6-1440x900.png) |

补充：[1024×768](docs/attention-courseware/layout-1024x768.png)、[390×844](docs/attention-courseware/layout-390x844.png)、[360×844](docs/attention-courseware/layout-360x844.png)、[移动端滚动后结果](docs/attention-courseware/mobile-result-360x844.png)、[完整矩阵自由探索](docs/attention-courseware/free-exploration.png)。

## 修改文件清单

- `attention-slides.js`：Attention 专用 MathML 公式、只读有界数值图、局部例子及局部样式。
- `attention-guided.js`：六步默认场景和已有 VectorView 的组织，保留本地选择和教学播放接口。
- `attention-lesson.js`：真实 Token 按钮、原上下文检查器入口，传递局部场景所需上下文。
- `attention-course.js`：仅精简前两步讲解，仍为原六环节。
- `.github/workflows/pages.yml`：静态发布包含新增本地模块。
- `tests/attention-slides.mjs`：数值切片、索引、动态维度、转置偏置、缩放公式、省略项和只读验证。
- `tests/browser-attention-single-screen.mjs`：六步桌面/移动端、几何边界、真实 Worker 源值、原交互与生成验收。
- `ATTENTION_LESSON.md`、`docs/attention-courseware/*.png`：本轮说明与真实运行截图。

## 测试与范围证明

测试记录见本节末尾。本轮未改 app.js、page.html、style.css、index.html、其他 11 个阶段课程、模型/Tokenizer/Worker/缓存、tensor-data.js、tensor-inspection.js、matrix-view.js、matrix-workbench.js。`tests/attention-scope.mjs` 对 19 个原核心/布局/课程文件按 Git 规范化内容与原基线核对；本轮 Git 差异清单同时限制在上列 Attention 文件、部署模块清单与交付材料。

真人学生体验仍为待测；本轮交付运行样板与自动化结果，未以自动化代替真实学习效果测试。


2026-12-09 自动化验收结果：

- `node tests/attention-slides.mjs`、`attention-labels.mjs`、`attention-scope.mjs`、`workbench-shell.mjs`：全部通过；包括原 19 个核心文件内容一致性和 26 个部署模块完整性。
- `node tests/browser-attention-single-screen.mjs`：六步在 1366×768、1440×900、1024×768、390×844、360×844 通过；检查横向与纵向可见边界、移动端结果可达、底栏稳定、真实 Worker Q/K/V/Weight/Output 数值和 Score 复算一致。Token/Head、Key/输出维度、Mask/Softmax、上一步/重播、暂停续播、完整矩阵探索通过；教学期间仅一次 Prefill、零次 Append。
- `node tests/browser-attention-regression.mjs`：其他 11 阶段原 100 个微步骤、前后/重播、暂停恢复、快速点击、深度切换、Worker 失败重试、减少动态效果、390/360px、真实生成和 K/V 回放全部通过。
- `node tests/browser-matrix-engine.mjs`：原矩阵选择/框选/缩放、转置与完整点积、GQA、Mask/Softmax/A×V、SwiGLU/残差、Embedding/RoPE/LM Head、四种宽度和检视后生成通过；94 条有界张量回复，无脚本错误。
- `node tests/browser-workbench.mjs`：12 阶段、原数学实验、连续生成暂停/历史隔离、检查器/Escape、导航收起、五种宽度、刷新缓存恢复无需读取权重分片通过，无脚本错误。
- 原 `matrix-engine.mjs`、`learning-math.mjs`、`inference-explorer.mjs`、`model-cache.mjs`、`worker-protocol.mjs`、`lesson-motion.mjs`、`lesson-rendering.mjs` 及 `computation-lessons.mjs` 全部通过；包含 116 组真实矩阵核对、124 个教学配置、832 个真实计算场景、36 个学习视图和 180 个检查器视图，源张量与缓存不变。
- 六项 Python 服务测试、`node build.mjs` 和 `git diff --check` 通过。
