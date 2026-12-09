# Attention 六步手动教学样板

本轮基线为 `5bbbd9a`。只重构第 05 阶段 Attention；固定正文「你叫什么名字」仍由真实 Qwen Tokenizer 分词，全部数值读取真实 Qwen2.5-0.5B-Instruct 前向记录或现有只读复算接口。

## 六步教学

所有步骤保持问题标题、真实 Token 序列、大公式、主要可视化、代表性例子与原底部上一步/下一步的结构。进入时直接停在 1/6，只有点击下一步才进入下一知识步骤，第六步完成后停留在当前工作区。切换 Token、Head、Layer、选中数值不会定时推进课程。

| 步骤 | 默认教学对象 | 讲解重点 |
| --- | --- | --- |
| 1 模型拿什么来比较不同 Token？ | 当前 Token 的 Q、K、V 向量，各只显示前 5 个真实分量，标出索引 0–4 和完整头内维度 | Q 决定找什么，K 提供匹配依据，V 提供内容。投影公式保留真实 Wᵀ 与偏置，Q⁰/K⁰ 表示 RoPE 前投影；所示 Q/K 为运行时 RoPE 后记录。 |
| 2 当前 Token 如何与上下文匹配？ | Query 前 5 个数 × 紧凑 Key 切片 → 当前 Score 行的局部结果 | 同维特征逐项乘加，K 转置对齐特征轴，除以 √dₖ 稳定尺度。一个 Query 对所有 Key 得到一行；全部 Query 合起来才是 T×T。可选择 Key、对照缩放前后并查看真实局部点积。 |
| 3 为什么需要 Causal Mask？ | 完整二维缩放 Score 与完整 Mask 后矩阵并列，中间 +M →；下方仅辅助比较追踪 Query 行 | 自回归不能提前读未来。行是 Query、列是 Key，对角线及左下 j≤i 可见，右上 j>i 加 −∞。未来区域为灰色斜纹并标明 −∞，蓝框持续追踪当前 Query 行。 |
| 4 分数如何变成注意力权重？ | 同一个 Query 的 Masked Score 行 → 所选位置的三个过程 → 最终 Weight 行 | Score 不是概率。减本行最大值避免溢出，指数给出非负量，再除以本行全部指数之和。按行归一化，有效权重和为 1；未来 −∞ → 指数 0 → 权重 0。 |
| 5 模型如何真正取出上下文信息？ | 当前权重的局部项 × 紧凑 Value 矩阵 → 所选输出维度 | Weight 决定取多少，Value 提供取什么。3×3 Value 局部切片标明真实行列，所选输出 d 列高亮；例子只展开代表性乘积，完整和包含全部位置，终点读取运行时 H。 |
| 6 当前 Token 最终得到了什么？ | 当前 Token 的完整单头 Attention Output 向量与完整数据流小结 | 输出是融合上下文的新表示，不是最终生成词；之后进入多头拼接、输出投影、残差和 FFN。数据流为 Q/K/V → Score → Mask → Softmax → Weight×V → Output。 |

## 第 3 步：完整二维因果结构

主视觉直接复用原 `AttentionHeatmap`：左为真实只读复算的缩放 Score，右为同一数据加 Causal Mask 后的结果。两个概览都覆盖完整 T×T，未将几项数据伪装成完整矩阵，也未把辅助行对照当主图。

默认选中当前 Query 的首个未来位置（若有）；点击任一矩阵单元或使用方向键，两侧同步选中同一 [i,j]，底部显示真实 S[i,j] + M[i,j] = S̃[i,j]。蓝框仍标记追踪 Token 的 Query 行；若检视其他行，例子明确标注其 Query 索引，下方辅助对照仍明确属于追踪行。选中内容可通过原上下文检查器查看。

## 第 4 步：一行分数变成一行权重

上下两条数值行使用原 `VectorView`，保留完整 T 项、真实索引和水平滚动。默认定位当前 Query 附近，使可访问分数与未来 −∞、正权重与未来 0 同时可见。两行同步选中同一 Key，并联动水平滚动。

中间只展开所选位置的三步：减最大值、指数、除以本行全部指数和。位置选择器可访问整行所有 Key。下方给出 a[i,j] = exp(S̃[i,j]−mᵢ) / Σₖexp(S̃[i,k]−mᵢ) 的通用公式及当前真实权重；中间三步展示其真实数值。归一化分母包含全部可访问位置，未仅对当前可见窗口求和。

## 手动交互与范围

Attention 教学内取消播放、自动/连续教学播放、速度、重播与历史播放入口；底栏仅保留上一步、下一步和 1/6–6/6 进度。应用在第 05 阶段绕过动画时间线，播放入口即便被程序触发也不会创建定时任务；旧任务进入本阶段时也会被取消。局部选择只触发必要重绘，没有自动阶段切换或打开后自动演示。

真实模型的“生成 1 Token / 连续生成”属于独立生成区，保持原功能。其他 11 个阶段的播放、暂停、重播、历史回放和原教学状态保持原行为。

当前模型完整 Q 为 [T,896]=14×64，K/V 为 [T,128]=2×64；所选 Query Head 与共享 KV Head 都是 [T,64]。这些数字从实际配置读取，未硬编码到展示引擎。GQA 映射仍使用原接口，完整投影与单头局部可在检查器区分。

T 包含聊天模板及已有生成位置；正文四个 Token 不等于完整序列只有四行。当前默认实测 T=33，二维矩阵覆盖全部 33×33。数值切片明确标注局部维度；舍入示例使用近似号，省略号代表未展开但实际参与计算的项。Softmax 中间态与 Score 为现有只读复算，Weight、Value、Output 为运行时记录，未修改任何张量或模型输出。

## 默认教学与自由探索

| 内容 | 默认教学 | 自由探索 |
| --- | --- | --- |
| Q/K/V | 当前 Token 各前 5 个数；完整维度按需说明 | 完整投影与单头矩阵，包含 RoPE 前后含义 |
| Score / Mask | 第 2 步必要 Key 切片；第 3 步完整二维前后对照 | 完整 Score、缩放、Mask、转置与任意元素 |
| Softmax | 一行输入、一行输出、所选位置的三步过程 | 完整二维 Attention Weight 与局部计算 |
| Value / Output | 紧凑 Value 切片、所选输出项；第 6 步完整单头向量 | 完整 Value、A×V 全项乘加、单头与多头完整输出 |
| 专业交互 | 与当前知识点有关的选择、高亮和数值 | 原矩阵框选、缩放、任意元素、完整乘加、Head/Layer 与真实张量检查 |

未改 MatrixView、AttentionHeatmap、VectorView、MatrixMultiplication 的实现，只增加 Attention 局部呈现适配器。自由探索仍在同一工作区，未增加独立页面或大型面板。

## 最终运行截图

均由真实 Chrome 加载真实模型后截图。

| 步骤 | 1366×768 | 1440×900 |
| --- | --- | --- |
| 1 Q/K/V | [截图](docs/attention-manual/section-1-1366x768.png) | [截图](docs/attention-manual/section-1-1440x900.png) |
| 2 QKᵀ / Scale | [截图](docs/attention-manual/section-2-1366x768.png) | [截图](docs/attention-manual/section-2-1440x900.png) |
| 3 完整二维 Mask | [截图](docs/attention-manual/section-3-1366x768.png) | [截图](docs/attention-manual/section-3-1440x900.png) |
| 4 Softmax 行对照 | [截图](docs/attention-manual/section-4-1366x768.png) | [截图](docs/attention-manual/section-4-1440x900.png) |
| 5 Weight×Value | [截图](docs/attention-manual/section-5-1366x768.png) | [截图](docs/attention-manual/section-5-1440x900.png) |
| 6 Attention Output | [截图](docs/attention-manual/section-6-1366x768.png) | [截图](docs/attention-manual/section-6-1440x900.png) |

补充：[1024px Mask](docs/attention-manual/layout-3-1024x768.png)、[1024px Softmax](docs/attention-manual/layout-4-1024x768.png)、[390px](docs/attention-manual/layout-3-390x844.png)、[360px](docs/attention-manual/layout-4-360x844.png)、[移动端结果可达](docs/attention-manual/mobile-result-4-360x844.png)、[未来 −∞ → 0](docs/attention-manual/softmax-future-zero.png)、[自由探索](docs/attention-manual/free-exploration.png)。旧 docs/attention-courseware 等目录仅为历史参考。

## 修改文件清单

- `attention-comparison.js`：Attention 专用二维 Mask 对照、Softmax 行对照与局部样式，复用原矩阵/向量组件。
- `attention-guided.js`：六步静态呈现与选择状态，去掉原局部动画帧/阶段自动切换。
- `attention-slides.js`：Q/K/V 与 Query 前 5 个数、紧凑 Value 矩阵、完整 Mask 公式与 Softmax 示例公式。
- `attention-course.js`：六步问题、精炼中文讲解与后续数据流。
- `attention-lesson.js`：修正重新进入/切换 Layer 时的本地课次一致性，取消 Attention 动画绘制契约中的旧实现。
- `app.js`：仅增加第 05 阶段的手动控制分支、播放防护、初始 1/6 与首步上一步边界；未改其他阶段的教学逻辑。
- `.github/workflows/pages.yml`：发布新增局部模块。
- `tests/attention-slides.mjs`：前五分量、完整来源索引、Mask、稳定化/指数/归一化与未来零值检查。
- `tests/browser-attention-single-screen.mjs`：六步、五种尺寸、可见边界/无重叠、真实 Worker 数值、手动交互与自由探索验收。
- `tests/browser-attention-regression.mjs`：沿用原其他 11 阶段回归，仅适配进入 Attention 的取消探针为立即静态终点；原 browser-teaching.mjs 保持不变。
- `tests/README.md`：说明现行 Attention 与其余阶段的验收入口，保留各轮原测试说明。
- `tests/computation-lessons.mjs`：更新 Attention 从 1/6 起步与禁止定时播放的断言；原数值核对全部保留，原通用播放断言在未改动的聚合阶段继续执行。
- `ATTENTION_LESSON.md`、`docs/attention-manual/*.png`：本轮说明和最终截图。

## 测试与未修改证明

`tests/attention-scope.mjs` 已逐一比较 19 个核心/布局/课程文件与原 Git 基线的规范内容，包括矩阵引擎、张量接口、真实模型/Tokenizer/Worker/缓存、原全站课程、page.html 和 style.css，全部一致。范围证明仍为 `docs/attention-course/SCOPE_PROOF.json`。本轮 app.js 差异仅为显式 stage===4 / Attention 手动分支；其他阶段另用原浏览器回归验证。

真人学生学习效果仍待测；本轮交付真实运行样板与自动化结果，没有用自动化替代真人验收。


2026-12-09 自动化验收记录：

- 六步真实 Chrome 验收：1366×768、1440×900、1024×768、390×844、360×844 共 30 组场景通过。检查公式/可视化/结果的可见边界及相互不重叠、参与运算对象完整可见、移动端局部滚动后结果可达。Q/K/V 与 Query 精确取前 5 维、Mask 为完整 T×T 对照、Softmax 两行和三个中间过程均通过。
- 真实 Worker 的 Q/K/V、Score、Mask、稳定化、指数、Weight、Output 源值逐项核对通过。未来 −∞ → 0、Head 8 → KV Head 2、Token/输出维度切换、上一步、任意 Key、Mask 单元格鼠标/方向键、自由探索能力通过。
- 在实际浏览器等待 3.2 秒、尝试程序触发隐藏的教学/历史播放入口，以及等待 Softmax 页面 1.4 秒，都未推进课程或自动切换中间状态。可控时钟测试确认 Attention 不新增定时任务；教学期间仅一次 Prefill，零次 Append。
- 原其他 11 阶段的 100 个微步骤、上一步/重播、暂停恢复、快速输入、上下文/深度切换、Worker 失败重试、减少动态效果、390/360px、真实生成与 K/V 回放通过，无脚本错误。
- 原矩阵浏览器回归通过：框选/缩放、任意元素、完整点积、GQA、Mask/Softmax/A×V、SwiGLU/残差、Embedding/RoPE/LM Head、四种宽度、检视后生成；94 条有界张量回复，无脚本错误。
- 原工作台浏览器用例独立运行通过：12 阶段、数学实验、真实生成/连续生成暂停、历史隔离、检查器/Escape、导航折叠、五种宽度和刷新缓存恢复（0 次二进制分片请求），无脚本错误。首次并行执行时缓存检查曾出现 11 次分片请求；未更改缓存实现，单独重跑原用例通过。该次失败的原因未进一步定位。
- 原真实权重测试通过：116 组矩阵证明、124 个教学配置、832 个计算场景、36 个学习视图、36 个工作台视图和 180 个检查器视图。权重、激活和模型缓存保持不变。本机完整 Wq 概览 13.5ms，20 次缓存注意力检查 7.1ms；仅为本机回归观测。
- `attention-slides.mjs`、`attention-labels.mjs`、`attention-scope.mjs`、`matrix-engine.mjs`、`learning-math.mjs`、`inference-explorer.mjs`、`model-cache.mjs`、`worker-protocol.mjs`、`lesson-motion.mjs`、`lesson-rendering.mjs`、`workbench-shell.mjs` 通过；27 个部署模块完整。
- 六项 Python 服务测试、`node build.mjs`、`git diff --check` 通过。19 个原核心文件规范内容一致性检查通过。
