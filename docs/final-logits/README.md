# Final RMSNorm & Logits：三页手动教学

仅替换导航 07（内部 stage 9）的教学呈现，保留原计算索引和自由探索接口。最后一层隐藏状态 → Final RMSNorm → 真实 LM Head → 原始 Logits；Softmax 和采样细节仍由下一模块负责。

## 实际页面

### 1/3 · Final RMSNorm

![Final RMSNorm，1366×768](final-logits-1-1366x768.png)

### 2/3 · LM Head 矩阵乘法与候选点积

![LM Head，1366×768](final-logits-2-1366x768.png)

### 3/3 · Logits 与概率的区别

![Logits，1366×768](final-logits-3-1366x768.png)

| 尺寸 | 第 1 页 | 第 2 页 | 第 3 页 |
|---|---|---|---|
| 1366×768 | [截图](final-logits-1-1366x768.png) | [截图](final-logits-2-1366x768.png) | [截图](final-logits-3-1366x768.png) |
| 1440×900 | [截图](final-logits-1-1440x900.png) | [截图](final-logits-2-1440x900.png) | [截图](final-logits-3-1440x900.png) |
| 1024×768 | [截图](final-logits-1-1024x768.png) | [截图](final-logits-2-1024x768.png) | [截图](final-logits-3-1024x768.png) |
| 390×844 | [整页截图](final-logits-1-390x844.png) | [整页截图](final-logits-2-390x844.png) | [整页截图](final-logits-3-390x844.png) |

## 真实数据来源与位置

实际加载的是项目提供的 **Qwen2.5-0.5B-Instruct INT8 权重**。以下数字均来自真实运行报告，产品不将它们写成配置常量。

- 固定正文「你叫什么名字」由真实 Tokenizer 输出四个 Token，完整聊天模板共 33 个位置。
- 第一页默认追踪「你」：ID 56568，完整输入 Position 24。可以切换正文 Token，或选择最后预测位置查看其 Final RMSNorm。
- 第二、三页使用当前计算轮次的**最后有效位置 32**，其 Token ID 为 198，显示为换行符 `↵`。该位置的隐藏向量用于预测后续 Token；不能拿正文「你」的向量与最后位置的 Logits 混配。
- 完整隐藏状态形状为 `[33,896]`，每个位置独立进行 Final RMSNorm。该模块读取实际配置的最后一层，保留其他模块原有的 Layer 选择状态。
- 原始输入取 `rows[position].layers[config.layers-1].output`：已经完成最后一层 FFN 残差相加。归一化和输出取该位置的 `final.normalized`、`final.out`；γ 取独立的 `model.norm.weight`（`norms.final`），epsilon 为运行时的 `1e-6`。
- 全词表分数直接读取当前轮次的真实 Worker `logits`；切换教学页不会重新执行模型推理。测试同时检查追加一个真实 Token 后的新末位，以及回看旧轮次时的向量/分数来源。

## 权重共享与矩阵布局核对

已核对当前 `Qwen2.logits(row)` 的实际实现：`matvec(row.final.out, this.embedding)`，其中 `this.embedding` 是 `model.embed_tokens.weight` 的同一个权重对象。因此，**当前项目加载的实现共享输入 Embedding 与 LM Head 权重**；这个结论不由相同形状推断，也不推广到所有 Qwen2.5 型号。

只读适配器验证当前运行时代码中的实际操作数，再通过原有 `inspectTensor` 的 `embedding` 名称读取真实权重行。遇到不匹配的 LM Head 实现会停止该页的权重展示，不默认使用 Embedding 代替未知输出权重。没有修改运行时或张量读取协议。

| 项目 | 实际形状 |
|---|---|
| 最后有效位置的归一化隐藏向量 h | `1 × 896` |
| 存储的 LM Head 权重 W_LM | `151936 × 896` |
| 矩阵乘法实际使用 W_LMᵀ | `896 × 151936` |
| 完整 Logits：h W_LMᵀ | `1 × 151936` |

界面为便于阅读，按候选 Token 行展示存储矩阵的三行、前五个特征，并明确标记实际乘法使用转置。选中候选的同维 h、W 和逐项乘积互相对应；完整 Logit 使用全部 896 维，绝不对局部五项求和后冒充最终分数。

存储矩阵的 151,936 行中，真实 Tokenizer 有效 ID 共 151,665 个；其余 271 行为词表填充。Top 10 通过真实 Tokenizer 标签筛选有效 ID，并按**原始 Logit**排序，不经过温度、Softmax 或采样筛选。

## 数值核对结果

[verification.json](verification.json) 记录完整核对结果、Top 10、当前追踪向量、预测向量与候选权重片段。

- 完整 33 个位置 × 896 维，共 **29,568** 个 Final RMSNorm 分量，逐项核对完整向量均方、真实 epsilon、除数、Float32 归一化及真实 γ 输出；全部一致。
- 独立使用完整 896 维 INT8 权重与行缩放，核对全部 **151,936** 个 Logit；与真实运行时最大差异 **0**。
- 页面 **2,400** 个数据来源值核对通过，覆盖四个正文 Token、追踪/预测两种位置、三页及不同候选，包括负分数和最后一个有效 Tokenizer ID。
- Top 10 的真实 Token 文本、ID、分数与完整词表排序完全一致。
- 权重切片读取失败时显示读取说明并禁止下一步，延迟回复不能覆盖已切换的页面。展示操作不修改隐藏状态、γ、权重、缓存或原 Logits。

「你」在 Position 24 的真实均方为 `4.54392363514171`，含 epsilon 的除数为 `2.131648337588006`。其原始输入前五维为 `[-1.9000225067, -0.0020489693, 1.2224842310, -2.6789262295, 0.3738388717]`，最终输出前五维为 `[-6.7686095238, -0.0066083432, 4.1578202248, -8.7971744537, 1.1673431396]`。

用于预测的最后有效位置 32 有不同的隐藏向量：`[-0.2388748378, 5.7490081787, 9.8484277725, 2.1840558052, 6.0771360397, …]`。最高分候选为「我是」ID 104198，完整点积结果为 `21.89289093017578`。这只是最高的原始分数，不代表已经采样选中。

数值展示做了舍入，悬停可查看原值。局部权重是原检查接口返回的反量化 Float32 切片，局部乘积用于对应特征；完整 Logit 直接来自运行时的 INT8 累加与行缩放，不能用展示的舍入值复算并替代完整结果。

## 布局与交互

[layout-checks.json](layout-checks.json) 保存三页 × 四种尺寸 × 默认/边界候选两组状态，共 **24 组**检查，覆盖 **2,296 个容器、1,718 行文字**。逐容器记录 clientHeight、scrollHeight 和 overflow；检查实际文字行、所有裁切祖先、公式符号、求和式横向阅读顺序、页面边界和底栏遮挡。

三种桌面尺寸单屏显示，无裁切和内部纵向滚动。移动端使用整页滚动，无嵌套纵向滚动；每个计算区域及底部说明均可完整到达，底部控制保持可用。

交互验证包括四个 Token 切换、追踪/预测位置切换、候选行和 Top 候选点击、直接输入候选 ID、负 Logit 查看、同步权重和点积、前后翻页与进度恢复。三页没有 Play、定时演示或自动跳步；只有用户点击下一步才会前进。第三页点击下一步进入原 Probability & Sampling，回到本模块仍恢复第三页；第一页回退进入原 SwiGLU 模块。

## 验证入口

```text
FINAL_REPORT=docs/final-logits/verification.json node tests/final-logits-lesson.mjs
node tests/final-logits-scope.mjs
node tests/browser-final-logits.mjs
node tests/computation-lessons.mjs
node tests/browser-swiglu.mjs
node tests/browser-attention-single-screen.mjs
node tests/browser-attention-regression.mjs
node tests/browser-embedding-intro.mjs
node tests/workbench-shell.mjs
node tests/learning-math.mjs
node tests/matrix-engine.mjs
node tests/model-cache.mjs
node tests/worker-protocol.mjs
node tests/lesson-motion.mjs
node tests/lesson-rendering.mjs
node tests/inference-explorer.mjs
node tests/stage-navigation.mjs
python -m unittest tests/test_serve.py
node build.mjs
```

PowerShell 使用 `$env:FINAL_REPORT='docs/final-logits/verification.json'` 设置报告路径；`FINAL_SCREENSHOTS` 可指定浏览器输出目录。浏览器默认连接 `http://127.0.0.1:8880/`，等待真实导航和模型结果就绪后执行。

原真实计算回归的 **116 组矩阵证明、124 个教学画面、832 个计算场景、36 个学习视图、36 个工作台视图、180 个检查器视图**通过。其余五个计算阶段的 **58 个原浏览器微步骤**，包括暂停/恢复、取消、Worker 失败重试、减少动态效果、真实生成与 KV 回放通过。SwiGLU 四页、Attention 六页、Embedding 首屏回归通过。原数学、矩阵、缓存、Worker 协议、教学运动、数值覆盖层、工作台/部署和六个服务测试通过。

范围检查确认 **34 个**其他课程、Sampling/Generation 视图、Tokenizer、模型、Worker、矩阵、课程元数据和工作台布局源码与基线 `c3c9357` 完全相同。内部 stage 9 原微步骤元数据仍保留，只有其中央教学呈现与手动路由替换为三页。

## 修改文件清单

- `final-logits-lesson.js`：三页课件、真实记录适配、LM Head 绑定核对、原始候选排序、只读权重切片、局部点积与模块限定布局。
- `app.js`：仅为内部 stage 9 接入三页手动进度、Token/候选/位置状态及前后模块衔接。
- `.github/workflows/pages.yml`：静态部署包含新增课件文件。
- `tests/final-logits-lesson.mjs`、`tests/final-logits-scope.mjs`、`tests/final-logits-layout-audit.mjs`、`tests/browser-final-logits.mjs`：真实数值、保护范围、实际边界和交互检查。
- `tests/computation-lessons.mjs`、`tests/browser-attention-regression.mjs`、`tests/browser-attention-single-screen.mjs`、`tests/browser-embedding-intro.mjs`、`tests/browser-swiglu.mjs`：仅适配 Final 三页/手动衔接，保留其余原测试；等待条件明确要求导航和模型就绪。
- `tests/README.md`：新增验证入口与当前回归范围。
- 本目录 `README.md`、`verification.json`、`layout-checks.json` 和十二张 PNG：实际页面与检查记录。

没有修改模型推理、权重、Tokenizer、矩阵计算、其他教学页面或整体工作台。不推送远程。
