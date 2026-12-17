# 验证方法

## 完整推理主线：首 Token、Decode、停止

```text
node tests/inference-generation.mjs
node tests/browser-inference-generation.mjs
node tests/prefill-complete.mjs
node tests/browser-prefill-complete.mjs
```

使用本地真实 Qwen 权重。新数值套件将全部手动选择/Decode 与独立 Runtime 逐轮对照，核对完整词表、24 层残差、历史 K/V、原始 Prefill 快照，以及 EOS/END_OF_TEXT/MAX_NEW/普通标点的隔离测试条件。浏览器不替换 Worker 或模型数据，检查首 Token 七页、两轮 Decode、24 层选择、四个原课程、KV、完整回答、历史回放、独立课程和桌面文字/公式/SVG 边界。`GENERATION_OUTPUT` 可指定浏览器报告/截图目录；`PREFILL_COMPLETE_REPORT` 可指定原 Prefill 数值报告路径。

当前交付、实际测试与截图见 [完整生成说明](../docs/inference-generation/README.md)。旧 `browser-inference-journey.mjs` 命令现在依次委托完整 Prefill 与完整生成浏览器套件，旧的“尚未接入”占位断言已撤下。

## 完整 Prefill：共享原课程与新 KV Cache 教学

```text
node tests/prefill-complete.mjs
node tests/browser-prefill-complete.mjs
```

原 Tokenization 六页和 Embedding 四页在当前 Prefill 记录中复用；Cache 新增四页，完成交接两页。数值测试逐项对照真实 Runtime Cache 的 202,752 个分量，覆盖全部输入位置的 Embedding、GQA、前缀和最后位置交接。浏览器覆盖两种桌面尺寸、完整五步、Layer 1/12/24 原课程、切换、返回、进度和独立学习；检查文字、公式、SVG、裁切与滚动边界，保留原矩阵视口必要的局部滚动。

历史命令 `node tests/browser-prefill-flow.mjs` 现委托同一完整课程套件，不再执行已替换的摘要页断言。`PREFILL_FLOW_URL` 和 `PREFILL_FLOW_OUTPUT` 可指定服务和截图目录。当前交付见 `docs/prefill-complete/README.md`。

## 推理主线与 Prefill 独立页面

```text
node tests/inference-journey.mjs
node tests/browser-inference-journey.mjs
node tests/prefill-layer.mjs
node tests/browser-prefill-layer.mjs
```

主线使用五个独立字符串阶段，原数字计算阶段仍用于独立课程。检查两个导航区域、Prefill 归属与面包屑、主线底栏、真实 24 层、四模块原位展开及继续、两次残差、独立课程书签与首 Token / Decode / 停止阶段衔接。数据/浏览器报告见 `docs/inference-mainline/README.md`。`LAYER_REPORT` 与 `LAYER_SCREENSHOTS` 可指定输出路径；独立课程浏览器回归可使用各自的截图目录环境变量。

## Prefill 第一层 Attention 融合试点

```text
node tests/prefill-attention.mjs
node tests/browser-prefill-attention.mjs
```

数值测试使用真实权重、Tokenizer 和完整聊天模板，覆盖 252 组 Token/Head/输出维度，核对 16,282 个页面数值及 8,316 项完整 A×V 乘积。验证输入来自第一层 RMSNorm、GQA 头映射、未来权重为 0、Float32 输出精确一致，以及追加后原 Prefill 记录不变。`PREFILL_REPORT` 可指定数值报告。

浏览器检查主画面和复用的六步、Token/Head/维度联动、原位返回与进度恢复、手动推进、隐藏播放入口、外部 Decode 与新 Prefill 的隔离。检查 1366×768、1440×900 的单屏边界、公式、文字和矩阵；1024×768 允许同一外层阅读区域滚动。`PREFILL_SCREENSHOTS` 可指定截图目录。交付和数据来源说明见 `docs/prefill-attention/README.md`。

## Autoregressive Generation 四页手动教学

```text
node tests/autoregressive-lesson.mjs
node tests/autoregressive-scope.mjs
node tests/browser-autoregressive.mjs
```

使用实际 Qwen 模型与默认采样配置生成至 EOS，核对每轮完整输入 ID、Prefill/Decode、24 层 GQA 缓存增长及历史缓存不变；检查 27,648 个 K/V 分量和 112 个页面数值源。直接执行未改动的原 `emitToken`，覆盖 EOS、结束标记、最大长度与普通标点。异步读取失败和旧回复不能显示伪造数据。

浏览器覆盖四页 × 四种尺寸 × 生成中/完成两种状态，共 32 组布局；检查真实追加、只读历史回放、14Q/2KV/64 维、首末层与缓存位置、完整回答、主动完成课程和 Sampling 回退。`AUTOREGRESSIVE_REPORT` 可输出数值记录，`AUTOREGRESSIVE_SCREENSHOTS` 可指定十六张截图目录。42 个其他模块/推理/布局源文件与基线保持一致。其余可选计算阶段当前保留 **38 个浏览器微步骤**，下面较早记录中的数量为当时状态。交付与修改文件清单见 `docs/autoregressive/README.md`。

## Probability & Sampling 四页手动教学

```text
node tests/probability-lesson.mjs
node tests/probability-scope.mjs
node tests/browser-probability.mjs
```

复用原 `distribution → randomAt → choose`，用真实 Qwen Logits 逐项核对五种温度下共 758,325 个完整有效词表概率；覆盖 23 组筛选/归一化/区间快照、Top-p 跨阈值与 p=1、组合顺序、Greedy 和非最高分采样，以及真实/历史轮次的输入与配置隔离。`PROBABILITY_REPORT` 可输出数值报告，`PROBABILITY_SCREENSHOTS` 可指定截图目录。

浏览器检查四页 × 四种尺寸、33 组实际布局，逐容器/文字/公式/SVG/底栏检查裁切与滚动，核对真实 Worker 分数、候选筛选、随机区间、独立模拟配置、进度与回退。正式生成后保存的随机数和 Token 必须与预览一致；教学本身不追加 Token。其余四个原计算阶段的浏览器回归当前为 **46 个微步骤**，以下较早模块记录中的数量为当时状态。交付、十七张实际截图和完整修改清单见 `docs/probability/README.md`。

## Final RMSNorm & Logits 三页手动教学

```text
node tests/final-logits-lesson.mjs
node tests/final-logits-scope.mjs
node tests/browser-final-logits.mjs
```

真实数据检查覆盖 33 个位置的完整 896 维 Final RMSNorm、独立 Final γ 与实际 epsilon、全部 151,936 行的完整 LM Head 点积、真实权重共享操作数、Top 10 原始分数排序及有效 Tokenizer ID/存储填充行的区别。第一页保留正文追踪向量，第二/三页明确使用最后有效位置预测下一 Token；另查真实追加后的新位置和历史轮次。`FINAL_REPORT` 可输出数值报告，`FINAL_SCREENSHOTS` 可指定十二张截图目录。

浏览器覆盖三页、四种尺寸、默认/边界候选 24 组实际布局，逐容器与逐行检查裁切、公式、底栏和滚动；核对真实 Worker 向量、权重、逐项乘积及 Logits，并检查手动进度、候选/Token/位置切换、SwiGLU 回退和原 Sampling 衔接。内部 stage 9 的原计算元数据保留。当前原浏览器回归保留其余五个计算阶段的 **58 个微步骤**；以下较早模块中的数量是当时的历史记录。交付与文件清单见 `docs/final-logits/README.md`。

## SwiGLU FFN 四页手动教学

```text
node tests/swiglu-lesson.mjs
node tests/swiglu-scope.mjs
node tests/browser-swiglu.mjs
```

真实数据测试覆盖四个 Token、24 层的 Gate/Up/Down 全维点积核对、466,944 个精确 SiLU/Float32 乘积、残差来源、真实转置权重切片及页面数值。另查异步旧回复、读取失败和跨矩阵分块时不展示伪造值。`SWIGLU_REPORT` 可输出数值报告，`SWIGLU_SCREENSHOTS` 可指定十六张截图的目录。

浏览器验证四页、四种尺寸、完整内容/公式/SVG 边界、真实 Worker 权重与向量、同维配对、维度选择与手动进度、FFN RMSNorm 回退和 Final RMSNorm 衔接。旧 SwiGLU 十个微步骤的计算元数据保留，界面替换为四页；`browser-attention-regression.mjs` 当前保留其他六个计算阶段的 64 个原微步骤。其余教学模块与模型/矩阵引擎源码保持不变。交付见 `docs/swiglu/README.md`。

## FFN RMSNorm 三页手动教学

```text
node tests/ffn-rmsnorm-lesson.mjs
node tests/browser-ffn-rmsnorm.mjs
node tests/rmsnorm-scope.mjs
```

数据测试逐维核对真实 `residual = Float32(input + projected)`，而非单独 Attention 输出；使用本层独立 `rms2` 和 `post_attention_layernorm.weight`，检查四个 Token、24 层的完整 RMS/epsilon/γ/输出，并独立核对后续 gate/up 投影的 48 个分量。`FFN_RMS_REPORT` 可输出数值记录，`FFN_RMS_SCREENSHOTS` 可指定十二张截图的目录。

浏览器覆盖三页、四种尺寸、逐行文字/公式/SVG 的裁切边界、移动端整页滚动、手动进度、Token/层/维度选择、Attention 回退及 SwiGLU 衔接。原 `browser-attention-regression.mjs` 当前保留其余七个计算阶段的 74 个微步骤；FFN 的原七个可视化微步骤由本模块三页取代，计算元数据和引擎仍不变。Attention 前 RMSNorm 的源文件与其他教学模块保持不变。交付见 `docs/ffn-rmsnorm/README.md`。

## Attention 前 RMSNorm 三页手动教学

```text
node tests/rmsnorm-lesson.mjs
node tests/rmsnorm-scope.mjs
node tests/browser-rmsnorm.mjs
```

真实权重测试逐项核对四个正文 Token、全部 24 层的完整 896 维 RMS、实际 epsilon、可学习 γ 及 Float32 归一化和输出，检查局部五维不会代替完整计算。`RMS_REPORT` 可输出核对 JSON；`RMS_SCREENSHOTS` 可指定截图目录。浏览器验证三页在三种桌面尺寸的单屏布局、Token/层/维度选择、手动进度及往返、无自动播放、进入 Attention 和独立 FFN RMSNorm。

本次仅将内部阶段 2 的原七个计算微步骤组织成三页课件，课程和数学引擎保留。当前 `browser-attention-regression.mjs` 保留其他八个计算阶段的 81 个原微步骤；Tokenization、Embedding、Attention 及本模块分别使用对应浏览器入口。FFN RMSNorm（内部阶段 7）仍使用原七步和独立真实数据。截图、修改清单与核对结果见 `docs/rmsnorm/README.md`。

## Embedding & Position 第 2～4 页

```text
node tests/embedding-continuation.mjs
node tests/embedding-continuation-scope.mjs
node tests/browser-embedding-continuation.mjs
```

真实数据检查覆盖完整 `33×896` 输入矩阵、全部 Query Heads 和二维维度对、两层与四个正文位置的 Q/K 旋转，直接核对运行时 Float32 结果及图中坐标。当前模型底数为 `1,000,000`，采用 `j` 与 `j + headDim/2` 的分半配对，不能套用相邻存储维度或底数 `10,000`。浏览器通过原 `inspectRope` 读取真实 cos/sin，并检查单屏布局、Token/Head/维度对/层切换、Q/K 坐标图、无自动播放、与第 1 页往返以及进入原 RMSNorm。

`EMBEDDING_CONTINUATION_REPORT` 可输出真实数据核对 JSON，`EMBEDDING_CONTINUATION_SCREENSHOTS` 可指定截图目录。第 1 页源码、样式和数据读取保持不变；原浏览器回归保留其余九个计算阶段的 88 个微步骤，Embedding 四页分别由两个专用浏览器测试覆盖。交付见 `docs/embedding-continuation/README.md`。

## Embedding & Position 第 1 页

```text
node tests/embedding-intro.mjs
node tests/embedding-intro-scope.mjs
node tests/browser-embedding-intro.mjs
```

数据测试读取项目真实 INT8 Embedding 权重、真实 Tokenizer 和完整聊天前向记录，核对四个正文 Token 的 ID、实际位置、Embedding 行索引、全部 3584 个向量分量，以及页面 20 个原始分量值。`EMBEDDING_REPORT` 可输出核对 JSON；`EMBEDDING_SCREENSHOT_DIR` 可指定截图目录。

旧的查表相关内部步骤 1–3 合并到第 1 页。第 2～4 页仍保留内部标识 4/5/6，现在使用独立课件渲染，显示进度保持 1/4–4/4。首屏浏览器测试验证无自动播放、四个 Token 同步高亮/查表、三种桌面尺寸及移动端、进入新第 2 页和回退。首屏实现本身未改动，范围检查见续页测试。

原浏览器回归入口保留尾部三个 Embedding 视图及其余原阶段检查；新的首屏由独立测试覆盖。实际截图、来源与结果见 `docs/embedding-intro/README.md`。

## 当前 Tokenization 六页手动教学

启动 `python serve.py --port 8880` 后运行：

```text
node tests/tokenization-lesson.mjs
node tests/browser-tokenization.mjs
node tests/stage-navigation.mjs
node tests/bpe-navigation-scope.mjs
node tests/browser-stage-navigation.mjs
```

前者用真实 `tokenizer.json` 核对 UTF-8、全部 14 次合并的边界与优先级、词表 ID 和聊天模板位置；后者逐页操作，检查 BPE 概览单击下一步进入第 4 页，并核对字符与字节、Token 与 ID 双向选择、跨页状态、无自动播放、三个桌面尺寸和移动端，以及进入原 Embedding / Attention 的行为。`TOKENIZATION_SCREENSHOT_DIR` 可指定截图目录，`TOKENIZATION_REPORT` 可指定真实数据核对 JSON。交付截图及每页目标、文案见 `docs/tokenization/README.md`。

`browser-attention-regression.mjs` 保留其余十个阶段的原微步骤、动画、失败重试和真实生成测试；Tokenization 与 Attention 各由对应手动课程测试覆盖。原历史浏览器脚本保留作当时 UI 的基线。导航显示层现将 12 个内部计算标识映射为 9 个教学阶段；旧计算视图通过 Attention 内的可选入口保留。导航浏览器测试另查 Attention→FFN 及回退、六页进度、Layer/Token/Head 保留和无重复推理；当前截图与说明见 `docs/bpe-navigation/README.md`。

## 当前 Attention 六步手动教学验收

先启动 `python serve.py --port 8880`，再运行：

```text
node tests/attention-slides.mjs
node tests/attention-labels.mjs
node tests/attention-scope.mjs
node tests/browser-attention-single-screen.mjs
node tests/browser-attention-regression.mjs
```

现行 Attention 从 1/6 开始，通过点击下一步推进，不使用教学播放时间线。前一浏览器入口检查六步与五种尺寸、完整二维 Mask、Softmax 行对照、真实 Worker 数值、无自动推进及自由探索；后一入口沿用原其他 11 阶段的 100 个微步骤及原交互回归，只适配进入 Attention 时的静态终点。原 `browser-teaching.mjs` 保留为第三轮 112 步基线，不作为现行 Attention 六步课程的直接入口。`browser-attention-course.mjs` 兼容入口调用现行六步验收。

`LAB_URL` 可指定服务地址，`SCREENSHOT_DIR` 可指定截图输出目录。现行交付与测试记录见 `ATTENTION_LESSON.md`，最终截图在 `docs/attention-manual/`。以下各轮原数学、矩阵、模型、协议与缓存测试继续执行。

在仓库根目录运行：

```text
python -m unittest discover -s tests -p test_serve.py -v
node tests/learning-math.mjs
node tests/inference-explorer.mjs
node tests/model-cache.mjs
node tests/worker-protocol.mjs
node tests/matrix-engine.mjs
node tests/workbench-shell.mjs
node tests/lesson-motion.mjs
node tests/lesson-rendering.mjs
node tests/computation-lessons.mjs
node build.mjs
```

第三轮浏览器验收：启动服务后运行 `node tests/browser-teaching.mjs`，默认 `LAB_URL=http://127.0.0.1:8880/`，`SCREENSHOT_DIR` 可保存真实运行截图。它逐步操作全部 112 个微步骤和逐阶段的上一步/微步骤重播，核对三句教学说明；另查暂停帧不变与恢复、快速点击、上下文/学习深度切换、Worker 读取失败和重试、减少动态效果、390/360px、真实生成和 K/V 回放。审计教学步骤不触发 append。Softmax 的前七步会检查确实进入 Softmax 矩阵，而非仅更换解释。

`lesson-motion.mjs` 用可控时钟验证 124 个初始/微步骤配置、取消与最新请求优先、暂停恢复、首帧/中途失败及静态终点；`lesson-rendering.mjs` 验证局部覆盖层的平方、完整均方、归一化/Gamma、稳定 Softmax/Mask 零值、乘积/前缀和，并检查源值不变。测试中的小矩阵只用于单元测试，不进入产品。

第三轮执行记录（2026-12-05）：以上单元、协议、服务、构建与真实权重测试通过，包含 116 组矩阵数值核对、124 个教学画面和 832 个已有计算场景；权重、激活、上下文与缓存未被检视修改。本次完整 Wq 概览核对耗时 10.1ms（一次本机测量，不是设备性能保证）。真实 Chrome 全部 112 步、前后/重播、暂停续播、异步取消、失败重试、减少动态效果与真实生成通过。原矩阵浏览器回归通过 94 条有界张量回复和全部目标宽度；原工作台回归通过 1440/1024/760/390/360px、数学实验、历史回放和刷新缓存恢复；无浏览器脚本错误。844px 高度下，390/360px 中央可滚动区域均为 370px，教学栏 71px，真实生成区 67px。实际截图与文案见 `TEACHING_SYSTEM.md`。

第二轮浏览器验收：启动 `python serve.py --port 8877` 后运行 `node tests/browser-matrix-engine.mjs`。`LAB_URL` 默认 `http://127.0.0.1:8877/`；其他浏览器与截图配置沿用下述环境变量。它实际操作 Q/K/V、Attention、Aggregation、SwiGLU、Canvas 框选/缩放、Vector/RoPE、Embedding 和 LM Head，检查有界数据回复、检视不触发推理、1440/1024/390/360px 布局及检视后的真实生成。

第二轮真实权重回归在原有测试中新增 116 组完整矩阵计算核对：Q/K/V 的输入行和权重列、不同层与 GQA 头、Attention 权重与运行时逐项一致、完整 A×V、FFN/LM Head、残差和门控。测试同时确认权重、激活、KV 缓存和上下文长度未被检视修改，并对完整 Wq 概览施加粗粒度性能上限；实际耗时由测试输出。

第二轮执行记录（2026-12-05）：矩阵基础、真实权重、协议、数学、采样、缓存、结构和服务测试通过。新增 Chrome 矩阵验收通过全部四个场景、94 条有界张量回复、1440/1024/390/360px 布局、检视后真实生成及下一轮 34×34 记录；无浏览器脚本错误。详细接口、文件清单和范围边界见 `MATRIX_ENGINE.md`。

第一轮工作台的浏览器集成验收：先启动 `python serve.py`，在安装了 `playwright-core` 和 Chrome 的 Node 环境运行 `node tests/browser-workbench.mjs`。可用 `LAB_URL` 指定本地服务、`PLAYWRIGHT_MODULE` 指定模块路径、`CHROME_PATH` 指定浏览器，`SCREENSHOT_DIR` 指定截图目录。测试使用随项目提供的真实权重，不替换 Worker 或模型。

浏览器测试覆盖 12 阶段、阶段完成衔接、Token/Layer/Head 联动、Q8→KV2、未来遮罩、已有数学实验、真实单 Token 生成、连续生成暂停、历史回放隔离、检查器开关与 Escape、导航收起，以及 1440/1024/760/390/360px 布局。最后刷新页面，验证缓存恢复不再请求二进制权重分片，并检查无浏览器脚本错误。

第一轮执行记录（2026-12-05）：以上全部命令及浏览器集成验收通过。真实权重回归覆盖 76 个教学步骤画面、832 个计算场景、36 个学习视图、36 个工作台视图与 180 个检查器视图。服务启动的 6 个 Python 测试全部通过。浏览器确认各验收宽度无页面横向溢出、教学栏始终可见、刷新恢复无需重新请求权重分片；控制台无脚本错误。

体验收尾验收（2026-12-05）：在原有结构上增大文字、提供分词与词嵌入初始预览、将步骤说明移至中央图形旁，并默认折叠检查器的详细核对。Chrome 在 1440/1024/390/360px 宽度、844px 高度下通过布局与重要操作可见性检查；390/360px 的 Q/K/V 阶段中央可滚动区域为 370px，教学栏为 71px。真实单 Token 生成、连续生成暂停、历史回放、实验、缓存恢复和真实权重计算回归均通过；无浏览器脚本错误。推理引擎、Worker 和缓存实现未修改。

只有 `computation-lessons.mjs` 需要先准备 `qwen2.5/q8-v1/`。它使用项目真实权重核对计算画面、GQA 聚合、SwiGLU、残差、采样、回放和下一轮位置衔接；其他测试不需要权重。

数学测试不需要权重，覆盖 Softmax 平移及雅可比、缩放方差、RoPE 相对旋转、RMSNorm 尺度条件、残差、SiLU 导数与温度熵导数。真实权重测试还覆盖完整投影行、候选词向量、36 种学习视图、深度切换、实验重置、只读边界及生成回放。

新增验收覆盖：

- `inference-explorer.mjs`：Temperature、Top-k、Top-p、组合顺序、跨阈值候选、填充词表排除、候选概率和；张量统计、遮罩差异、FP32 注意力复算、GQA 分界头与 A×V 来源。该文件的合成输入只用于单元测试，不进入产品界面。
- `model-cache.mjs`：JSON 缓存命中、损坏恢复、分片哈希版本地址、缓存完整性、存储不可用时的降级。
- `worker-protocol.mjs`：请求关联、加载与 Prefill 进度、Decode 元数据、只读检视、重置与非法请求。使用测试替身验证消息协议；真实 Worker 另以浏览器验收。
- `workbench-shell.mjs`：唯一主工作区和检查器、统一底部控制栏、无重复采样控件、DOM 引用完整性、36 个冷启动视图及 180 个检查器视图、窄屏布局约定、页面构建和部署模块完整性。
- `computation-lessons.mjs`：832 个真实权重计算场景与 36 种学习视图；完整 FFN 权重行、缓存副本、真实注意力概率复算、局部来源、跨深度选择、矩阵延迟渲染、张量比较、教学采样隔离、计时播放/暂停/重置、从末轮重新播放历史、实际回答保存、生成期间暂停与极端分数 Softmax 溢出回归。20 次缓存注意力检视设有 5 秒的粗粒度性能回归上限，输出实际耗时；这不是长上下文性能基准。

浏览器人工验收应覆盖：首次模型读取与再次缓存恢复；Q8→KV2 的投影读取；未来遮罩单元格；播放与暂停；真实单 token 生成；连续生成暂停；Prefill 33→Decode 34 的长度变化；读取 Worker K/V 并与激活核对；重复教学采样不追加回答；390px 与桌面布局。系统减少动态效果设置与静态演示开关均应保留可用的数字和操作。


## Prefill 通用 Transformer Layer

需要真实 `qwen2.5/q8-v1/` 权重。数值测试：`node tests/prefill-layer.mjs`；浏览器测试先启动 `python serve.py --port 8880`，再运行 `node tests/browser-prefill-layer.mjs`。

覆盖全部 24 层、同一次记录的独立参数和张量、两次残差、层间完整向量对应、代表层全部四个教学模块、原位展开与续看、详细页切层和不受学习进度限制的首 Token 预测入口。总览／详细页截图及本轮实测记录见 [Prefill Layer](../docs/prefill-layer/README.md)。

原 `browser-prefill-attention.mjs` 继续覆盖保留的 Attention 汇总画布及六页，从 Layer 总览进入该画布；`PREFILL_SCREENSHOTS` 可指定独立回归输出目录。
