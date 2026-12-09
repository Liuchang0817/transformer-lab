# Attention 单屏引导教学

本次以 55d83f0 为基线，只重构现有第 05 阶段。其他 11 阶段、原矩阵引擎、Qwen 推理、Tokenizer、INT8 权重、Worker 与缓存实现保持原内容。原 9 课 / 23 步合并为 6 个知识环节，不再以默认完整矩阵堆叠承载教学。

## 使用

左侧进入第 05 阶段。默认引导模式从固定正文「你叫什么名字」的真实 Token 中选择追踪对象，选项包含真实位置和 ID。顶部保留模型 / Layer，局部栏标记“追踪 Token”；它只读当前前向记录，不改变下方真实生成的位置。上一步、下一步、播放/暂停/继续、微步骤重播和阶段重播仍在原底栏，完成后停在本工作区。

右侧检查器只在选中对象或主动点开时显示；完整维度关系在其中按需查看，打开时覆盖右侧而不挤压中央可视化。默认把详细推导和完整矩阵移到按需入口，原工作台四区及真实生成入口保留。字号不按比例缩小：问题 20px（移动端 19px）、公式 18px、解释 15px，局部数值与当前计算结果可一起阅读。

## 六个环节

| 环节 / 核心问题 | 默认唯一主要对象 | 公式与必要操作 | 为什么 / 下一步 |
| --- | --- | --- | --- |
| 1 模型拿什么来比较不同 Token？ | 当前 Token 的一个 64 维单头向量，Q/K/V 标签切换 | Q 查询 / K 匹配 / V 内容；完整投影维度在检查器 | Q 用来查询，K 用来匹配，V 提供内容；切换标签看同一个位置的三种表示。 当前显示的是一个 Head 的向量，不是完整投影。下一步用 Q 与各位置的 K 比较。 |
| 2 匹配程度如何计算？ | 当前 Query 的一行 Score | sᵢ=qᵢKᵀ；点选 Key 或填索引、选择 k；缩放前后切换 | 点积把同维特征的贡献汇成匹配分数；K 转置让特征轴对齐。一条 Q 得到 T 个分数，全部 Query 合起来才是 T×T。 点选一个 Key 查看真实局部点积；除以 √dₖ 可减轻分数尺度过大。 |
| 3 当前 Token 可以看到未来吗？ | 同一个 Query 的一行分数和因果访问范围 | Masked Score=Scaled Score+Mask；对照前后 | 预测时不能读取后面的答案；按完整序列位置将未来分数设为 −∞。 未来位置的指数因此为 0。下一步只在本行可访问位置间分配权重。 |
| 4 分数如何变成注意力权重？ | 同一行数据的四种状态 | 稳定化 → 指数 → 完整分母归一化 → 真实权重；可手动切换 | 每行是一个 Query 的分配方案；减最大值避免溢出，指数给出非负贡献，除以整行指数和后权重和为 1。 得到真实 Attention Weight，未来位置权重为 0；它表示取多少，不是内容本身。 |
| 5 有了权重，怎样获取内容？ | 当前 Query 的权重行与所选 Value 分量的局部乘加 | O[i,d]=Σ A[i,k]V[k,d]；选输出 d 和位置 k | Attention Weight 决定取多少，Value 提供取什么；所有可访问位置共同贡献输出。 选中一个输出维度 d，看 A[i,k] × V[k,d] 的局部贡献与完整和。 |
| 6 Attention 为这个 Token 带来了什么？ | 当前 Token 的完整单头 Attention Output 向量 | 多头拼接 → 输出投影 → 残差；不是最终生成 Token | 它聚合了可访问上下文的内容，与原始输入表示作用不同；此处是单头输出，不是最终生成 Token。 接下来多头拼接、输出投影和残差会继续处理它。需要更多数值时进入同一工作区的自由探索。 |

每次推进替换当前对象，不在页面末尾追加新区域；追踪 Token 保持不变。Score/Softmax/加权汇总的横轴明确为 Key 位置，Q/K/V 和输出向量的横轴才是头内分量。正文 Token 与汉字不一一对应，整行 T 包含真实聊天模板和当前轮已有回答。

## 自由探索保留的深度

“自由探索”按钮始终位于同一局部栏；进入和返回都不打开新页面。保留完整 Q/K/V 投影 [T,896]/[T,128]/[T,128]、QKᵀ、缩放、二维 Mask、二维 Attention Weight、Value、单头 Output 与完整拼接多头 Output、任意元素、完整 n 项乘加、k 导航、框选/缩放、Head 和 Layer。完整 Q/K 展示 RoPE 前投影；Attention 匹配仍使用运行时 RoPE 后 Q/K。当前展示维度和列范围以真实配置和数据为准。

引导只给出当前查询的一行或一个向量。VectorView 仍可用完整概览、数值窗口、鼠标或键盘选择和内部水平滚动查看所有分量；完整矩阵的原 MatrixView / MatrixMultiplication / AttentionHeatmap 在自由探索继续可用。

## 修改前后

| 项目 | 55d83f0 | 本次 |
| --- | --- | --- |
| 教学组织 | 九课、23 步 | 六个核心问题与六步 |
| Q/K/V 默认 | 三个 T×64 单头矩阵并列 | 当前 Token 的一条向量，标签切换 |
| Score / Mask / Softmax 默认 | 多个完整矩阵、公式与表格上下叠放 | 同一 Query 的一行；公式、解释和操作留在同屏 |
| 加权汇总默认 | 权重 / V / 输出三矩阵加完整表格 | 一行权重 + 所选 V 分量及局部乘加 |
| 输出 | 在长流程里查找 | 独立环节突出当前 Token 的单头输出 |
| 高级查看 | 默认暴露大量控件和数值 | 同工作区自由探索与原检查器 |
| 滚动 | 外层知识点跨多个区域 | 桌面不需要外层纵向滚动；矩阵内部与移动端允许局部滚动 |

同为 1440×900 的实际前后截图：[原 Q/K/V](docs/attention-single-screen/before-qkv-1440x900.png) → [新环节 1](docs/attention-single-screen/section-1-1440x900.png)；[原点积](docs/attention-single-screen/before-dot-1440x900.png) → [新环节 2](docs/attention-single-screen/section-2-1440x900.png)。旧截图由已提交 55d83f0 的源码和当前同一份真实权重运行生成，不是拼图或设计稿。

## 六个最终界面

- [环节 1：模型拿什么来比较不同 Token？](docs/attention-single-screen/section-1-1440x900.png)
- [环节 2：匹配程度如何计算？](docs/attention-single-screen/section-2-1440x900.png)
- [环节 3：当前 Token 可以看到未来吗？](docs/attention-single-screen/section-3-1440x900.png)
- [环节 4：分数如何变成注意力权重？](docs/attention-single-screen/section-4-1440x900.png)
- [环节 5：有了权重，怎样获取内容？](docs/attention-single-screen/section-5-1440x900.png)
- [环节 6：Attention 为这个 Token 带来了什么？](docs/attention-single-screen/section-6-1440x900.png)

## 四种屏幕尺寸

[1366×768](docs/attention-single-screen/layout-1366x768.png) · [1440×900](docs/attention-single-screen/layout-1440x900.png) · [1024×768](docs/attention-single-screen/layout-1024x768.png) · [390×844](docs/attention-single-screen/layout-390x844.png) · [完整矩阵自由探索](docs/attention-single-screen/free-exploration.png)

## 工程范围与数据

- attention-guided.js：新增局部引导呈现，基于原 VectorView、matrix、attentionMatrices 和 dotTrace，只读切片与局部复算；所有样式仅在 Attention 存在时生效，退出后恢复。没有重写矩阵或推理引擎。
- attention-course.js：本地课程改为六环节，保留必要数学动机与输出流向。
- attention-lesson.js：引导 / 自由探索的同工作区适配，保留原完整矩阵能力、右侧检查器及语义标签。
- app.js：仅更新第 05 阶段的标题与完成按钮文字。
- .github/workflows/pages.yml：发布新增局部模块。
- tests/browser-attention-single-screen.mjs：新增六环节、四尺寸、几何与真实数据浏览器验收；原 browser-attention-course.mjs 入口调用此套件。
- tests/attention-scope.mjs、docs/attention-course/SCOPE_PROOF.json：课程数量改为六环节，19 个原文件仍按 Git 规范内容逐一与基线校验。
- tests/computation-lessons.mjs：保留原数值测试；Attention 应用控制不再拿旧 12 步流程断言新 6 步，六环节由新浏览器套件验收。
- tests/browser-workbench.mjs、tests/browser-matrix-engine.mjs：仅在第 05 阶段先主动进入自由探索，再执行原完整矩阵断言；其他阶段断言不变。
- ATTENTION_LESSON.md、docs/attention-single-screen/：本交付与实际运行截图。

[范围证明](docs/attention-course/SCOPE_PROOF.json) 中原工作台 HTML/CSS、11 阶段课程、矩阵、推理、Worker、Tokenizer、缓存等核心文件仍保持原内容，仅统一 Windows CRLF / Git LF 后做哈希比较。

Q/K/V、权重与 H 输出直接读前向记录。Mask 前 Score、稳定化、指数、分母与局部乘加是基于真实输入的独立只读复算，明确标为局部演示；不冒充完整模型内核执行日志。当前单头输出 O 对应运行时 H；完整 Q/K/V 投影和单头切片不混淆。

## 验证方法

~~~text
python serve.py --port 8880
node tests/browser-attention-single-screen.mjs
node tests/browser-attention-regression.mjs
node tests/browser-workbench.mjs
node tests/browser-matrix-engine.mjs
node tests/attention-scope.mjs
node tests/attention-labels.mjs
node tests/computation-lessons.mjs
node tests/workbench-shell.mjs
node tests/matrix-engine.mjs
node tests/learning-math.mjs
node tests/inference-explorer.mjs
node tests/model-cache.mjs
node tests/worker-protocol.mjs
node tests/lesson-motion.mjs
node tests/lesson-rendering.mjs
python -m unittest discover -s tests -p test_serve.py -v
node build.mjs
~~~

四尺寸各检查六环节：桌面问题、公式、解释、数值范围和当前计算结果均在中央可视范围内，外层 scrollTop=0、无垂直溢出；正文解释字号≥15px；底栏在屏内，内容不跳动。移动端验证必要局部滚动后结果仍可到达，未被固定生成/教学栏遮挡。

另检查 Q/K/V、Key/k、缩放、Mask、Softmax 四状态、输出 d、真实 H 数值吻合、回退/重播、暂停帧不变与续播、动画中换 Token、引导/探索保留输出 d、GQA、检查器不挤压中央、全部完整矩阵可访问、教学不触发 append、实际生成仍正常。

## 尚未解决 / 未覆盖

移动端可使用必要的中央局部滚动；完整矩阵自由探索本身允许滚动，这是保留专业深度而非未完成的单屏引导。真人学生理解测试尚无体验者，沿用此前“先交付待测样板”的约定，不以自动化冒充学习成效。长上下文、低端移动真机和多浏览器持续压力测试尚未开展。本次停止在 Attention，不推广到其他阶段。

本轮自动化结果：六个环节在四种指定尺寸的 24 组布局检查通过；桌面问题、公式、解释、数值范围与结果同屏，中央外层无纵向溢出，切换不跳动；390×844 结果可通过局部滚动到达。检查器宽度不挤压中央，暂停续播、动画中换 Token、引导/探索状态、全部完整矩阵、真实 H 输出及真实生成通过。其他 11 阶段原有 100 个微步骤回归、原工作台及原矩阵浏览器验收（94 条有界张量回复）通过；原 116 组真实矩阵数值核对、832 个计算场景、数学/采样/缓存/协议/矩阵/时间轴/服务/构建测试通过，均无浏览器脚本错误。
