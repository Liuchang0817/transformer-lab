# Prefill · 通用 Transformer Layer 教学融合

当前入口：左侧“一次完整的 LLM 推理”下的独立 **Prefill** 阶段，面包屑为“推理过程 › Prefill › Transformer Layer”。不再归属 Attention 课程。最新页面、主线状态及验证见 [推理主线](../inference-mainline/README.md)；以下保留首轮 Layer 数据融合记录。

## 审查结论与真实接口映射

Worker 的原 `prefill` 回复含 `rows`、`logits`、`cache`；每个 `rows[position]` 包含 24 个 `layers[layerIndex]`。`app.js` 保留完整 Prompt IDs 和外层数组快照。不同层具有各自的参数和输出，结构相同。

特别区分：运行时 `row.token` 是 Token Embedding 向量，**不是 Token ID**。ID 从 `record.ids[position]` 读取；Position 是该完整聊天模板输入的位置。

| 模块 | 原有接口／组件 | 数据来源 |
| --- | --- | --- |
| Layer 输入 | 原记录 | `record.rows[position].layers[layerIndex].input` |
| Attention 前 RMSNorm | `attentionRmsRecord()`、`renderRmsNorm()` | 该层 `input / rms1`，`norms.blocks[layerIndex].rms1` |
| Q/K/V 与 RoPE | 原 Attention 六页 | 该层 `qRaw / kRaw / q / k / v`，完整位置对应同一层记录 |
| Score、Mask、Softmax | 原 Attention 六页 | 从该层真实 Q/K 只读复算中间量，结果对应该层 `weights[queryHead]`；未来位置按因果约束为 0 |
| 单头／多头／O Projection／第一次残差 | `prefillAttentionRecord()`、`headsRecord()`、原六页 | 该层 `weights / mixed / projected / input / residual`；参数按同一层只读读取 |
| FFN RMSNorm | `ffnRmsRecord()`、`renderFfnRmsNorm()` | **Attention 残差结果** `residual`、该层 `rms2` 和独立 `norms.blocks[layerIndex].rms2` |
| SwiGLU | `swigluRecord()`、`createSwiGLULesson()`／`renderSwiGLU()` | 该层 `rms2.out / gate / up / activated / compressed / output`；Gate/Up/Down 权重由原 `inspectTensor` 接口带同一层索引读取 |
| 第二次残差／Layer 输出 | 原记录 | `output = residual + compressed`，按运行时 Float32 结果展示 |

所有必要字段已存在，未增加推理记录、修改 Worker 或更换底层计算。ε 来自原 RMSNorm 计算实现的真实常量。SiLU 单独中间值由原教学接口只读计算，运行时记录的 `activated` 是 SiLU(Gate) 与 Up 的 Float32 乘积。

## 一套通用 Layer 上下文

```js
getPrefillLayerContext({
  record: prefillRecord,
  position: selectedPosition,
  layerIndex: selectedLayerIndex,
  config: tensorConfig,
  norms,
  tokenById
});
```

实现位于 `prefill-layer.js`。返回真实阶段、记录编号、Token、Position、Layer、完整输入输出、两次 RMSNorm、Q/K/V、Attention、多头和输出投影、两次残差以及 SwiGLU 的原有数据对象；不复制或改写张量。

`getTransformerLayerContext()` 是其公共只读底层接口，可接收完整、位置对齐的 Prefill 或 Decode 记录。只有 Prefill 接入本轮 UI；未制作 Decode 页面或执行机制。对真实追加一个 Token 后的完整 Decode 记录，另外验证了该接口在第 1、12、24 层的数据读取。仅有当前 Decode 行而没有完整位置对齐上下文的记录不会被当作完整记录展示。

## 自主选层与模块复用

- 从 `config.layers` 生成选择按钮，默认 Layer 1；任意层可直接点选。详细页也可使用共享 Layer 下拉框直接切层。
- 同一套总览包含四个模块、真实输入输出摘要、形状、全维 RMS 除数、当前 Head 权重、两次残差及层间关系。每个向量摘要仅列前 3 项，完整维度明确标注。
- 点击模块在当前中央区域复用原教学：RMSNorm 3 页、Attention 6 页、FFN RMSNorm 3 页、SwiGLU 4 页。原 Attention 权重／Value 汇总主画面也保留在“查看完整权重与汇总”入口。
- `prefillAttentionRecord()` 改为读取 `view.layer`，默认仍是第 1 层；Attention 原适配器本来已支持 `layerIndex`，现在传入当前所选层。
- 页码、RMS 维度、SwiGLU 特征／输出维度、Attention Key／维度和 Head 保存在同一记录的查看状态中。各模块独立保留进度；切层保持查看步骤，切换的数据来自新层。没有 24 份页面或逐层完成状态。
- 模块展开不调用 `go()`，也不切换 `state.stage` 来冒充独立课程。原有试点外层路由标识继续沿用，模块由单独状态分发。退出后恢复原课程的 Layer／Token／Head／页码及 Attention 探索状态。
- 返回、切层和教学翻页只读记录；SwiGLU 需要权重时只发原只读检查请求。没有 Prefill 重算、自动播放或自动跳页。

## 层间联系与后续预测

总览展示上一层 Output = 本层 Input，以及本层 Output = 下一层 Input，可点选相邻层作为快捷入口。第一层连接 Token Embedding，末层连接 Final RMSNorm。

总览底部可直接进入已有 **Final RMSNorm & Logits**，选择初始 Prefill 轮次及最后有效位置，作为第一个回答 Token 的预测来源。刚进入总览、尚未查看任何模块或其他 Layer 时即可进入；不以查看层数或课程页数作为条件。本轮没有新增首 Token 页面，后续仍沿用原 Probability & Sampling。

运行时仍按输入 Token 逐个执行完整 24 层前向。教学展示的是已完成记录与明确标注的只读复算，不宣称模型按用户点选顺序执行、在算子间暂停或实际采用未经验证的并行调度。

## 修改文件职责

| 文件 | 职责 |
| --- | --- |
| `prefill-layer.js` | 通用只读上下文、单套 Layer 总览、自由选层、层间提示、限定范围的浅色和嵌入布局 |
| `prefill-attention.js` | 动态层索引；共享上下文增加实际 Layer／Token ID／Position，原 Attention 汇总画布保留 |
| `app.js` | 总览与四个现有模块的原位分发、独立进度和选择保存、共享层切换、只读权重更新回调、直接进入原预测课程 |
| `.github/workflows/pages.yml` | 静态资源列表包含 `prefill-layer.js`；未发布或推送 |
| `tests/prefill-layer.mjs` | 24 层真实数值、独立 γ、两次残差、全维层间衔接与只读范围核对 |
| `tests/browser-prefill-layer.mjs` | 代表层完整教学、自由跳层、详细页切层、返回／续看、布局和首 Token 预测入口测试 |
| `tests/browser-prefill-attention.mjs` | 原 Prefill Attention 回归从新增总览进入保留的汇总画布；其余数值与状态检查继续保留 |
| `docs/prefill-layer/` | 本说明、实际数值核对、浏览器记录及真实页面截图 |

`style.css`、Tokenizer、Chat Template、模型权重、运行时、Worker、矩阵引擎和原有各独立教学组件均未修改。

## 本轮实际执行的检查

- 全部 **24 个 Layer 索引**，6 个代表位置（含正文与模板）共 **144 个真实上下文**，核对 **522,288 项数值**。
- 138 组完整相邻层向量连接精确相等，包含 Layer 1→2、11→12、23→24。每组比较完整隐藏向量，不以局部预览代替。
- 每层两套 γ 均引用相应层的真实独立参数；RMS 使用完整隐藏向量。两次残差均按 Float32 与运行时相等。
- 24 层各验证 3 个 Query Head 的真实完整 A×V 输出；记录的原始字节指纹保持不变。
- 浏览器主验收：Layer 1、2、12、24 的四个模块全部教学页，另有 1440×900 的代表页；共 **78 个布局状态**、2,672 个总览／RMSNorm／SwiGLU 数值和 **10,779 个 Attention 真实值**核对。
- 实际验证默认 Layer 1、直接点选 Layer 24、全部 24 索引、详细页切到 Layer 12／24、Token／Head／维度切换、返回和继续、尚未学习时直接进入已有首 Token 预测。
- 主验收过程中只有最初一次 Prefill，无 Append；原位查看和切层不执行新推理。浏览器无脚本错误。
- 原数值测试已运行并通过：Prefill Attention、RMSNorm、Attention Heads、FFN RMSNorm、SwiGLU，以及综合计算／教学视图回归。
- 原浏览器回归已运行并通过：Prefill Attention（21 个布局、4,095 个真实值）、独立 Attention 六页（五种尺寸）、独立 RMSNorm（12 个布局）、独立 FFN RMSNorm（24 组布局审查）和独立 SwiGLU（四种尺寸）。均验证原课程导航、选择、手动翻页与真实数据；无浏览器错误。
- 构建、工作台、阶段导航和 Worker 协议测试通过。静态范围核对确认原组件和底层计算文件与 `b031be9` 完全一致。

真实记录：[verification.json](verification.json)。浏览器实测：[browser-checks.json](browser-checks.json)。运行命令及回归结果：[regression-results.json](regression-results.json)。这些是本轮运行结果，不是交付方提供的外部测试记录。

## 实际截图

- 总览：1366×768（本地文件：`layer-overview-1366x768.png`）、1440×900（本地文件：`layer-overview-1440x900.png`）。
- Layer 1：RMSNorm（本地文件：`layer-1-rms-2-1366x768.png`）、Attention（本地文件：`layer-1-attention-6-1366x768.png`）、SwiGLU（本地文件：`layer-1-swiglu-4-1366x768.png`）。
- Layer 12：FFN RMSNorm（本地文件：`layer-12-ffnRms-2-1366x768.png`）、Attention（本地文件：`layer-12-attention-5-1366x768.png`）。
- Layer 24：Attention（本地文件：`layer-24-attention-6-1366x768.png`）、SwiGLU 与第二次残差（本地文件：`layer-24-swiglu-4-1366x768.png`）。
- 其他模块和分辨率截图见本目录，命名包含实际 Layer、模块与页码。返回 Layer 24 总览（本地文件：`returned-layer-24-1440x900.png`）。返回／续看同时通过浏览器交互断言验证，未只用截图代替状态测试。

## 尚未扩展的范围

未制作完整 Decode 界面、首 Token 新页面、多层比较实验、PCA 或新的推理机制。复用接口仅提供后续连接能力。78 个主要布局检查针对本轮指定的两种桌面尺寸；未将其表述为移动端完整验收。

本轮只本地提交，不推送 GitHub。


## 复验命令

先准备真实模型权重并启动 `python serve.py --port 8880`，浏览器测试使用本机 Chrome 和已安装的 Playwright。

```text
node build.mjs
node tests/prefill-layer.mjs
node tests/browser-prefill-layer.mjs
node tests/prefill-attention.mjs
node tests/rmsnorm-lesson.mjs
node tests/attention-heads.mjs
node tests/ffn-rmsnorm-lesson.mjs
node tests/swiglu-lesson.mjs
node tests/computation-lessons.mjs
node tests/browser-prefill-attention.mjs
node tests/browser-attention-single-screen.mjs
node tests/browser-rmsnorm.mjs
node tests/browser-ffn-rmsnorm.mjs
node tests/browser-swiglu.mjs
node tests/workbench-shell.mjs
node tests/stage-navigation.mjs
node tests/worker-protocol.mjs
```

本轮旧浏览器回归用其输出目录环境变量写到 `_site/` 下独立临时目录，避免覆盖已交付的历史截图。

本轮验收截图保留在本地，不随最新代码版本提交；上述截图名称为本地文件索引。
