# Probability & Sampling：四页手动教学

本次只替换导航 08（内部 stage 10）的教学呈现，保留原阶段索引及全部采样计算。固定问题仍为「你叫什么名字」，数据来自项目实际 Qwen2.5-0.5B-Instruct INT8 推理结果。

## 第 3 页集合关系修正

仅替换 `filterPage` 中的一句解释，改为：“两种方法的筛选标准不同，但在同一概率分布下，由于都按照概率从高到低排列，最终保留的候选集合是嵌套的。”

现有两个排序一致的候选表及按真实保留数判断子集的逻辑保持原样；页面没有交叉而互不包含的集合示意，因此未新增图形或调整布局。Top-k 固定保留数量、Top-p 按累计阈值决定数量的区别继续保留。

[本次包含关系核对](top-k-top-p-correction.json) 保存完整真实 Token ID 集合和浏览器检查结果：

| 同一组真实概率分布下的参数 | Top-k 数量 | Top-p 数量 | 包含关系 |
|---|---:|---:|---|
| 真实配置 T=0.7，k=20，p=0.8 | 20 | 1 | Top-p ⊂ Top-k |
| 教学对照 T=0.7，k=1，p=0.9 | 1 | 2 | Top-k ⊂ Top-p |
| 教学对照 T=0.7，k=1，p=0.8 | 1 | 1 | 两者相同 |

默认 Top-p 集合为「我是」ID 104198；它确实属于完整 Top-k 的 20 个 ID。全部对照使用原 `distribution`，正式推理参数没有修改。

本次重跑原 `probability-lesson.mjs`、`probability-scope.mjs`、`learning-math.mjs` 均通过：758,325 项完整词表概率、23 组筛选/区间快照及 363 项页面数值保持一致。另直接比较修改前后的真实数据渲染，第 1、2、4 页 HTML 完全一致。

第 3 页在四种尺寸、默认与边界参数下的 8 组布局检查通过，未裁切或遮挡；只替换本页四张截图及原布局报告中的第 3 页记录，没有生成 Token。

本次修改文件：`probability-lesson.js`（一处教学句子）、本 README、`top-k-top-p-correction.json`、`layout-checks.json`（仅第 3 页记录）以及四张 `probability-3-*.png`。计算逻辑、CSS、其他页面及其截图均未改动。

## 四个实际页面

### 1/4 · 完整词表 Softmax

![Softmax，1366×768](probability-1-1366x768.png)

### 2/4 · Temperature 对照

![Temperature，1366×768](probability-2-1366x768.png)

### 3/4 · Top-k 与 Top-p

![候选筛选，1366×768](probability-3-1366x768.png)

### 4/4 · 真实配置下的选择预览

![Sampling，1366×768](probability-4-1366x768.png)

### 多候选采样的教学模拟

![教学模拟：T=2，完整分布采样，1366×768](probability-4-teaching-sampling-1366x768.png)

这张附图明确标为教学模拟：沿用同一组真实 Logits，观察 T=2 的完整分布采样。随机数落入「我」的区间，选择了非最高概率候选。它不修改正式配置，也不写入上下文。

| 尺寸 | Softmax | Temperature | Top-k / Top-p | Sampling |
|---|---|---|---|---|
| 1366×768 | [截图](probability-1-1366x768.png) | [截图](probability-2-1366x768.png) | [截图](probability-3-1366x768.png) | [截图](probability-4-1366x768.png) |
| 1440×900 | [截图](probability-1-1440x900.png) | [截图](probability-2-1440x900.png) | [截图](probability-3-1440x900.png) | [截图](probability-4-1440x900.png) |
| 1024×768 | [截图](probability-1-1024x768.png) | [截图](probability-2-1024x768.png) | [截图](probability-3-1024x768.png) | [截图](probability-4-1024x768.png) |
| 390×844 | [整页截图](probability-1-390x844.png) | [整页截图](probability-2-390x844.png) | [整页截图](probability-3-390x844.png) | [整页截图](probability-4-390x844.png) |

## 真实数据和配置

- 完整聊天上下文有 33 个位置。四页始终读取当前查看轮次**最后有效位置 32**的 Logits；生成后或回看历史时，使用对应轮次的上下文长度与分数，不把正文追踪 Token 的向量混入预测。
- Logits 存储长度为 151,936。现有引擎按全部 **151,665 个有效 Token ID**计算概率，排除 271 个词表填充行。真实 Tokenizer 的有效标签数量与该范围一致。
- 默认真实配置直接取现有状态：`T=0.7, method=top-p, k=20, p=0.8, seed=42`。历史页面取该轮保存的配置和随机数，待生成轮取当前正式配置。
- 第一页明确展示 **T=1、未筛选**的标准 Softmax，以对应核心公式；第二页对照同一组 Logits 的 0.7 / 1 / 1.5 三个温度，并单列当前观察温度。这些对照不改正式配置。
- 教学参数保存在独立 `probabilityDemo` 状态，重新抽样使用独立序号；它们不写入 `state.config`、正式生成历史、模型参数或 KV Cache。

当前正式配置下，「我是」ID 104198 的筛选前概率为 `0.8870000359919574`，已经超过 Top-p 阈值 0.8。因此只保留一个候选，重归一化后概率为 1。默认第四页如实展示这一结果，不人为改温度或概率来制造多候选。

## 复用的实际计算

概率、保留标记、筛选后概率和最终 Token 均来自原 `engine.js` 的 `distribution`、`randomAt`、`choose`，没有另写采样引擎。

1. `distribution` 先把 `z/T` 写入 Float32Array，再通过原稳定 Softmax 计算完整有效词表概率。
2. Top-k 保留前 k 个候选；Top-p 包含跨过阈值的候选，保留最小前缀。当前引擎在 `p=1` 时明确保留全部有效候选，界面也标注该边界规则。
3. 组合策略先 Top-k，再按 Top-k 保留的原概率质量归一化后做 Top-p；不会将两个独立筛选表误当成组合执行结果。
4. 最终采样分布重新归一化，再按引擎顺序构建累计区间 `[左,右)`。随机数等于某一区间右端点时进入下一个区间，与 `choose` 的严格小于判断一致。
5. Greedy 只选最高概率候选，不显示随机落点，也不称为随机采样。

稳定化指数和累计区间是只读教学观察。Softmax 分母使用全部有效位置、按引擎相同的 ID 顺序累加；不会对 Top 5 或可见窗口重新归一化。概率区间图对省略候选合并显示，保留它们的完整概率质量，不赋予虚构宽度。

数值做舍入显示，悬停可查看原值。温度缩放遵循现有 Float32 精度，指数及累加遵循现有 JavaScript Number 实现；完整概率和按 `1e-12` 容差核对。

## 数值核对

[verification.json](verification.json) 保存真实配置、五种温度的完整词表核对、各策略的保留集合与边界、采样随机数、区间和 Token。

- **758,325 项概率核对**：五种温度 × 151,665 个有效候选，与按完整 Logits 独立计算的指数、分母和概率逐项一致。
- **23 组筛选/采样快照**：五种真实策略、四组 k/p 参数，以及零点、精确累计端点、最大可生成随机数附近的三个区间边界检查。
- Top-k 保留数、Top-p 前一项累计概率与跨越项、p=1、组合顺序、保留质量和筛选后概率和均通过。
- **363 个页面数据来源值**核对通过，覆盖 Logit、指数、完整分母、温度概率、累计概率、筛选标记、最终区间和随机数。
- 正式配置、原 Logits、最终隐藏向量和模型缓存均未被教学观察修改；另验证实际追加后的末位及回看旧轮次的数据来源。

同一真实最高分候选在不同温度下的筛选前概率：

| Temperature | 「我是」概率 | 完整有效词表概率和 |
|---|---|---|
| 0.1 | 0.999999615604 | 1.00000000000000 |
| 0.7 | 0.887000035992 | 0.99999999999968 |
| 1 | 0.779106802409 | 1.00000000000001 |
| 1.5 | 0.500105146879 | 1.00000000000004 |
| 2 | 0.152298919005 | 1.00000000000005 |

真实配置的预览随机数为 `0.12848330102860928`，最终分布只含「我是」的 `[0,1)` 区间，因此选择 ID 104198。浏览器测试随后明确点击原正式生成按钮，记录的真实随机数和 Token 与该预览一致。

另用同一组真实 Logits 的完整分布采样验证非最高分选择：T=0.7、教学抽样序号 19，`r=0.9145189796108752` 落入 `[0.8870000359922441,0.9945136453302855)`，选择「我」ID 35946。它被明确标注为教学模拟。附图采用 T=2 的另一个教学样本，完整配置、随机数及区间见布局报告中的 `teachingSample`。

## 布局、交互和真实生成核对

[layout-checks.json](layout-checks.json) 保存 **33 组**实际检查：四页 × 四种尺寸 × 默认/边界模拟状态共 32 组，加一组多候选采样状态。

检查每个教学容器及底栏的 clientHeight、scrollHeight、overflow，逐行核对文字及其裁切祖先，检查 MathML 符号、SVG 数据图、页底说明、按钮与进度是否相交。三种桌面尺寸单屏显示；移动端为整页滚动，无嵌套纵向滚动和内容裁切。移动端底栏隐藏重复的提示文字，确保完整的下一阶段按钮与进度各自可见。

交互覆盖候选点击、五种温度、Top-k/Top-p 边界、策略切换、Greedy 无随机标记、多次手动模拟抽样、恢复正式配置、前后翻页和 1/4–4/4 进度保持。点击普通公式或文字不会触发抽样。隐藏的播放控件即使被程序触发也不会自动推进。

整个教学过程没有 Append；只有测试明确离开本模块并点击原「生成 1 Token」时产生一次真实 Append。随后回到第四页，正确显示保存的真实选择。第一页回退进入 Final RMSNorm & Logits，第四页明确点击下一步才进入原 Autoregressive Generation。

## 测试入口与回归

```text
node tests/probability-lesson.mjs
node tests/probability-scope.mjs
node tests/browser-probability.mjs
node tests/computation-lessons.mjs
node tests/browser-final-logits.mjs
node tests/browser-attention-regression.mjs
node tests/browser-attention-single-screen.mjs
node tests/browser-embedding-intro.mjs
node tests/learning-math.mjs
node tests/matrix-engine.mjs
node tests/model-cache.mjs
node tests/worker-protocol.mjs
node tests/lesson-motion.mjs
node tests/lesson-rendering.mjs
node tests/inference-explorer.mjs
node tests/workbench-shell.mjs
node tests/stage-navigation.mjs
python -m unittest tests/test_serve.py
node build.mjs
```

PowerShell 可用 `$env:PROBABILITY_REPORT='docs/probability/verification.json'` 指定数值报告；`PROBABILITY_SCREENSHOTS` 指定浏览器输出目录。默认连接本地 `http://127.0.0.1:8880/`。

原真实计算的 **116 组矩阵证明、124 个教学画面、832 个计算场景、36 个学习视图、36 个工作台视图、180 个检查器视图**通过。其余四个原计算阶段的 **46 个浏览器微步骤**，包括播放暂停/恢复、取消、Worker 失败重试、减少动态效果、真实生成与 KV 回放通过；Final 三页、Attention 六页和 Embedding 首屏回归通过。原数学、矩阵、缓存、Worker、教学运动、数值覆盖层、工作台/部署与六个服务测试通过。

范围检查确认 **41 个**其他课程、Final、Autoregressive Generation 视图、Tokenizer、模型、矩阵、Worker、教学元数据与工作台布局源码与基线 `4fa56ec` 完全相同。原 stage 10 的微步骤计算元数据保留，只有该模块的教学呈现和手动衔接替换为四页。

## 修改文件清单

- `probability-lesson.js`：四页课件、现有引擎的只读观察、完整词表统计、参数对照、候选边界、累计区间和模块限定布局。
- `app.js`：仅为 stage 10 接入四页手动进度、独立模拟参数/抽样序号、候选选择及前后模块衔接。
- `.github/workflows/pages.yml`：静态部署包含新增课件文件。
- `tests/probability-lesson.mjs`、`tests/probability-scope.mjs`、`tests/probability-layout-audit.mjs`、`tests/browser-probability.mjs`：真实数值、保护范围、完整布局与交互检查。
- `tests/computation-lessons.mjs`、`tests/browser-attention-regression.mjs`、`tests/browser-attention-single-screen.mjs`、`tests/browser-embedding-intro.mjs`、`tests/browser-final-logits.mjs`：原测试适配 Sampling 四页与手动衔接，其余检查保留。
- `tests/README.md`：新增验证入口及当前回归范围。
- 本目录 `README.md`、`verification.json`、`layout-checks.json` 和十七张 PNG：四页实际截图、教学模拟附图与核对记录。

没有修改模型推理、Tokenizer、权重、采样引擎、其他教学页面或整体工作台；不推送远程。
