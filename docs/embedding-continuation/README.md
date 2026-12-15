# Embedding & Position 第 2～4 页

本次只替换后续三个教学页面，保留第 1 页 `embedding-intro.js` 的布局、文案、样式和数据读取。继续沿用模块入口、Token 追踪、内部页面标识 1 / 4 / 5 / 6 及显示进度 1/4–4/4。四页均由用户手动推进；没有播放、定时动画或自动跳步。

## 实际截图

| 页面 | 1366×768 | 1440×900 | 1024×768 |
| --- | --- | --- | --- |
| 2 · 输入矩阵 | [截图](embedding-2-1366x768.png) | [截图](embedding-2-1440x900.png) | [截图](embedding-2-1024x768.png) |
| 3 · 位置处理 | [截图](embedding-3-1366x768.png) | [截图](embedding-3-1440x900.png) | [截图](embedding-3-1024x768.png) |
| 4 · 真实 RoPE | [截图](embedding-4-1366x768.png) | [截图](embedding-4-1440x900.png) | [截图](embedding-4-1024x768.png) |

另有 [K 的真实坐标图](embedding-4-key-1024x768.png)。所有桌面尺寸均检查标题、公式、主要可视化、说明和导航同时可见；390×844 下允许局部内容滚动，底部导航可用。

## 第 2 页：从向量堆叠到完整 X

每个 Token 对应一条真实 Embedding，按完整输入的 Position 排列成 X。页面中间显示正文四个 Token 的前五个真实分量，右侧显示它们在完整矩阵中的对应位置，并折叠其余上下文行。

- 当前正文：`你 / 叫 / 什么 / 名字`，4 个 Token。
- 当前完整聊天模板上下文：33 个 Token，包含系统、角色及特殊 Token。
- 实际 `X` Shape：**33×896**，不是 4×896。
- `X[p,d]` 来自已有前向记录 `rows[p].token[d]`，并独立对照 `Embedding[ids[p],d]` 的真实有效权重。
- 完整矩阵 29,568 个分量逐项一致。正文四行处于位置 24–27，分别查词表行 56568 / 99882 / 99245 / 101419。这些数字由当前真实 Tokenizer 和模型读取，产品代码不硬编码。

Token ID 是词表索引，Position 是 X 的行位置，Embedding 是该行的向量。显示局部窗口不会改变完整矩阵的 Shape、行序或数据。

## 第 3 页：位置作用在后续 Q/K

“我喜欢你 / 你喜欢我”只作为顺序和含义的概念示意，不替换固定教学输入，也不假称另一组真实 Tokenizer 结果。

流程明确为：Token Embedding → 输入矩阵 X → RMSNorm → Q/K/V 投影；Q⁰、K⁰ 经过 RoPE 后得到 Q、K，V 从旁路保留内容表示，不进行 RoPE 旋转。没有画成 Embedding 加 Position Embedding，也没有将 RoPE 说成在此直接修改 X。

## 第 4 页：实际模型的二维旋转

这里提前查看后续所选层的真实投影与 RoPE 结果，避免把它误认为 Embedding 阶段已经执行的操作。完成模块后仍先进入原 RMSNorm 阶段，再按真实模型顺序继续。

实际配置从现有运行时和模型描述读取：

- Query Heads：14；KV Heads：2；单头维度 `dₕ=64`。
- RoPE 底数：**Θ=1,000,000**，来自 `qwen2-runtime.js` 导出的真实参数。
- 频率：`ωⱼ = Θ^(−2j/dₕ)`，角度：`θ = Position × ωⱼ`。
- 当前实现按**前后半维度配对**：`j` 与 `j+dₕ/2`，因此默认实际维度是 **0 / 32**，不是相邻存储维度 0 / 1。
- Q/K 分别读取 `qRaw→q`、`kRaw→k`；K 按 `floor(queryHead/(queryHeads/kvHeads))` 选择真实共享 KV Head。
- cos/sin 通过原 Worker 的 `inspectRope(position,pair)` 获取，未更改接口、旋转表或推理实现。

图中的坐标端点直接来自真实张量。Q、K 量级差异较大，可以切换绘制 Q 或 K；各自前后共用同一真实坐标尺度，并显示实际刻度。右侧始终保留 Q/K 两组数值、旋转角度及 Q 的两项计算，不用装饰箭头代替数据。维度对、Head、预览层和 Token 切换均保留当前页与进度。

默认「你」、Position=24、第 1 层、Q1→KV1、维度 0/32 的核对例子：

| 项 | 真实数值（此处节选小数） |
| --- | --- |
| ω₀ / θ | 1 / 24 rad（模 2π 约 5.150444） |
| cos θ / sin θ | 0.4241790175 / −0.9055783749 |
| Q⁰ | [−0.0304373093, 0.0582113191] |
| Q | [0.0398040451, 0.0522553883] |
| K⁰ | [−8.4372043610, 6.7786693573] |
| K | [2.5597312450, 10.5159187317] |

对四个正文位置、模型第 1/24 层、全部 14 个 Query Heads、全部 32 个维度对核对 **14,336 个 Q/K 旋转分量**。按原 Float32 cos/sin 运算并舍入后，与运行时逐项完全一致；最大相对模长差约 `8.13×10⁻⁸`，来自 Float32 舍入。V 和原始张量、缓存长度均未被改写。

完整数值与配置见 [verification.json](verification.json)。

## 测试结果

- `tests/embedding-continuation.mjs`：完整 X 与权重对应、真实 RoPE 参数/配对/GQA、所有头与维度对、真实 SVG 坐标、模长及只读性检查通过。
- `tests/browser-embedding-continuation.mjs`：三个桌面尺寸和移动端、真实 Worker 数值、四个 Token / 三个 GQA Head / 三个维度对、层切换、Q/K 绘图切换、前后导航、1/4–4/4 进度与进入 RMSNorm 通过；无重复 Prefill/Append，无浏览器脚本错误。
- `tests/browser-embedding-intro.mjs`：第 1 页真实查表、四个 Token、三个桌面尺寸和移动端、无自动播放、与新第 2 页往返通过。
- `tests/embedding-continuation-scope.mjs`：第 1 页源码/模板/样式/数据读取及其他 25 个模型、Tokenizer、矩阵、课程、Attention、导航和基础布局源文件与 `eb34908` 基线一致。
- `tests/computation-lessons.mjs`：116 组真实矩阵证明、124 个教学画面、832 个真实权重场景及原采样/缓存/生成回归通过。
- `tests/browser-attention-regression.mjs`：其余九个原计算阶段的 88 个微步骤、前后/重播、暂停续播、失败重试、移动端、真实生成与 K/V 回放通过。
- `tests/browser-attention-single-screen.mjs`：原 Attention 六页与五种尺寸、真实数据、自由探索、手动 FFN 跳转及真实生成通过。
- 原工作台结构、部署清单、数学覆盖层、动画控制、Attention 标签、构建及差异格式检查通过。

运行浏览器测试前启动 `python serve.py --port 8880`。`EMBEDDING_CONTINUATION_REPORT` 指定数值报告路径，`EMBEDDING_CONTINUATION_SCREENSHOTS` 指定截图目录。范围检查依赖原 Git 基线，真实数值测试使用项目已有模型文件。

## 修改文件

- `embedding-continuation.js`：第 2～4 页独立渲染、真实输入矩阵和旋转记录读取、静态数学坐标图、限定在续页的样式。
- `app.js`：复用原四页入口/进度，接入续页、原 RoPE 请求、选择状态及手动导航；第 1 页渲染函数与实现文件不改动。
- `.github/workflows/pages.yml`：静态文件清单增加续页模块，未发布或推送。
- `tests/embedding-continuation.mjs`、`tests/browser-embedding-continuation.mjs`、`tests/embedding-continuation-scope.mjs`：数值、交互、布局及范围检查。
- `tests/browser-embedding-intro.mjs`：保留首屏核对，后续衔接预期改为新第 2 页。
- `tests/computation-lessons.mjs`、`tests/browser-attention-regression.mjs`：加载新只读课件，原数学与其余阶段断言保留。
- `tests/README.md`：当前测试入口说明。
- 本目录：实际截图、真实数值核对报告与交付说明；没有新增独立验收页面。
