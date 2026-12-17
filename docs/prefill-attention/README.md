# Prefill 第一层 Attention 融合试点

此处记录首轮试点及浅色恢复。当前入口已扩展为一套支持自由选择 24 层的完整 Layer 教学，见 [通用 Transformer Layer](../prefill-layer/README.md)；原 Attention 汇总与六页继续保留。

当前入口已迁移至左侧“一次完整的 LLM 推理”下的独立 **Prefill** 阶段，不再挂在 Attention 课程下。最新导航与截图见 [推理主线](../inference-mainline/README.md)。主画面、六步查看和返回仍使用同一个工作台、同一个中央区域；以下保留首轮试点记录。

## 改动范围

- 主画面用连续画布展示第一层 RMSNorm 后输入、当前 Query 的完整权重行、所选 Value 列、逐项乘积和真实单头输出。可选择 Token、完整序列位置、Query Head、Key 和输出维度。
- 点击“展开这一步的计算”复用现有 Attention 六页。共同上下文栏持续显示输入记录、Prefill、第 1 层、完整输入长度、追踪位置与 GQA 映射。没有第二套教程导航。
- “上一步”“下一步”和“收起计算”均由用户主动点击；最后一步返回主画面。再次展开保留 Token、Head、输出维度、选中来源与页码。
- 当前试点已恢复原工作台浅色主题；保留单屏排列、手动翻页和原位返回。嵌入模式精简重复的总结与过渡说明，原独立课程的说明保留。视觉恢复的范围、对照与最新检查见 [浅色恢复记录](light-theme/README.md)。

## 数据接入与计算含义

`app.js` 在原 Worker 的真实 `prefill` 回复完成后保存记录：完整输入 IDs、原张量记录的引用、末位 Logits、原 Prefill 元数据以及本次执行的记录编号。只复制外层数组，未重新生成张量或推理。外部 Decode 追加到当前运行时后，试点仍读取原 Prefill 的 33 个位置；原实验重置并执行新的 Prefill 时创建新记录。

本模型的真实配置为 24 层、隐藏维度 896、14 个 Query Heads、2 个 KV Heads、每头 64 维。正文「你叫什么名字」由真实 Tokenizer 得到 4 个 Token，完整聊天模板输入为 33 个。所有 ID、位置、GQA 映射和维度均从 Tokenizer/模型配置读取。

| 画面对象 | 实际数据来源 |
| --- | --- |
| Attention 输入 | `record.rows[position].layers[0].rms1.out`，完整 896 维 |
| Q⁰ / K⁰ / V | 同一位置、第一层的 `qRaw / kRaw / v`；Q/K 的 RoPE 前后状态沿用原组件 |
| 权重行 | `layers[0].weights[queryHead]`；运行时只保存可访问前缀，界面对未来位置显式显示因果零值 |
| Value 与逐项贡献 | 原 V 的共享 KV Head 切片；对所选维度读取完整 A 行 × V 列，使用现有 `dotTrace` |
| 单头输出 | 原 `mixed` 中当前 Query Head 的 64 维切片 |
| 多头、投影、残差 | 同一条记录的 `mixed / projected / input / residual`，原 Attention 第 6 页 |

主画面只列输入/输出前五个分量；V 表格截取少量位置与特征，并标出显示范围。**求和始终使用完整 33 个位置**，不是只对屏幕中几行重算。归一化也使用全部有效位置；未来贡献为零。

这里呈现的是已完成 Prefill 的记录与只读计算回放。未遮罩的完整 QKᵀ 分数行（包括未来位置的教学对照）、点积展开和 Softmax 中间量由已有记录只读复算；原运行时的输入、投影、权重、聚合输出和残差作为真实结果展示。原实现逐位置前向、在 Head 循环内计算；试点不宣称算子暂停或实际并行执行，也不把权重解释为自然语言思考。

## 实际验证

```text
node tests/prefill-attention.mjs
node tests/browser-prefill-attention.mjs
node tests/computation-lessons.mjs
node tests/browser-attention-single-screen.mjs
node tests/browser-attention-regression.mjs
node tests/stage-navigation.mjs
node tests/workbench-shell.mjs
node tests/worker-protocol.mjs
```

- 数值：真实 Qwen 权重下 252 组 Token/Head/维度组合，核对 16,282 个显示值、8,316 个完整 A×V 乘积；Float32 输出与运行时精确相等。原记录的字节指纹保持不变，追加新 Token 后仍是原 Prefill。数值示例、配置、指纹和受保护文件见 [verification.json](verification.json)。
- 嵌入：浏览器另外核对 4,095 个原 Attention 六页的实际数值；同一次查看仅有最初一次 Prefill，没有额外 Decode。验证隐藏播放入口、返回/续看、首个模板位置、最后一个 Head 与最后一个输出维度。
- 状态：在其他模块显式生成一个 Token 后回到试点，仍读取原来的 33 个位置；显式重置后才出现新 Prefill 编号。原课程在第 4 层、另一 Token/Head 和自由探索模式下进入试点，退出后这些状态均恢复。
- 布局：1366×768 与 1440×900，共主画面加六步的 **14 组单屏检查**，核心文字、公式与矩阵不裁切、不重叠，主阅读区无纵向滚动。另查 1024×768 的 7 个状态，允许一个外层阅读区域滚动；局部矩阵保留必要的滚动窗口，底部按钮始终可见。结果见 [layout-checks.json](layout-checks.json)。
- 范围：39 个其他教学、Tokenizer、Worker、模型/张量引擎、原工作台布局源文件与基线 `748ac18` 保持一致。原综合测试的 116 个矩阵证明、124 个教学帧、832 个计算场景及学习/工作台视图通过；原六页和可选计算视图继续使用原回归测试。

未扩展 Decode、其他层的推理界面或 FFN 教学。网站发布流程仅增加新模块文件；本轮按要求本地提交，未自动推送。

## 首轮黑底版本截图（保留作对照）

当前浅色版本截图见 [浅色恢复记录](light-theme/README.md)。

| 画面 | 1366×768 | 1440×900 |
| --- | --- | --- |
| Prefill 主画面 | 截图（本地文件：`overview-1366x768.png`） | 截图（本地文件：`overview-1440x900.png`） |
| Q/K/V | 截图（本地文件：`step-1-1366x768.png`） | 截图（本地文件：`step-1-1440x900.png`） |
| 匹配分数 | 截图（本地文件：`step-2-1366x768.png`） | 截图（本地文件：`step-2-1440x900.png`） |
| Causal Mask | 截图（本地文件：`step-3-1366x768.png`） | 截图（本地文件：`step-3-1440x900.png`） |
| Softmax | 截图（本地文件：`step-4-1366x768.png`） | 截图（本地文件：`step-4-1440x900.png`） |
| Attention × Value | 截图（本地文件：`step-5-1366x768.png`） | 截图（本地文件：`step-5-1440x900.png`） |
| 多头融合与残差 | 截图（本地文件：`step-6-1366x768.png`） | 截图（本地文件：`step-6-1440x900.png`） |

## 修改文件

- `prefill-attention.js`：主画面、上下文、同一次计算的数据适配及保留布局的浅色样式。
- `app.js`：记录快照、现有导航入口、原位展开/返回、状态恢复和手动控制接线。
- `attention-lesson.js`、`attention-guided.js`：复用六步，支持嵌入上下文和选择快照恢复。
- `attention-softmax.js`、`attention-value.js`、`attention-heads.js`：嵌入时的简洁说明；保留原课程说明。
- `matrix-view.js`：恢复原有浅色画布配色，未更改取值、计算或索引。
- `.github/workflows/pages.yml`：静态部署包含新模块。
- `tests/prefill-attention.mjs`、`tests/browser-prefill-attention.mjs`、`tests/README.md`：真实数值、状态、布局和回归说明。
- `docs/prefill-attention/`：本说明、两份检查记录和 14 张实际截图。

本轮验收截图保留在本地，不随最新代码版本提交；上述截图名称为本地文件索引。
