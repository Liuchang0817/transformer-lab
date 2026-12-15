# FFN RMSNorm：独立的三页教学

本次只重构导航 **05 FFN RMSNorm**（保留内部阶段标识 `7`）。继续使用真实 Qwen2.5 Tokenizer、固定问题「你叫什么名字」和现有完整聊天前向记录。首次追踪「你」，Token、层、维度选择及前后翻页保留当前学习状态。

## 最重要的数据关系

当前 Qwen2.5 实现严格遵循：

```text
H₀ = RMSNorm_Attn(X)
A  = Attention(H₀)              // 多头拼接及输出投影后的结果
H₁ = Float32(X + A)             // 第一条残差连接
H₂ = RMSNorm_FFN(H₁)            // 本模块
F  = SwiGLU_FFN(H₂)
H₃ = Float32(H₁ + F)            // 第二条残差连接
```

FFN RMSNorm 的输入是 `rows[position].layers[layer].residual`，即 **Attention 输出先与本层输入残差相加之后的隐藏状态**，不是单独的 `.projected`。γ 来自对应层 `post_attention_layernorm.weight`，通过已有 `norms.blocks[layer].rms2` 读取；归一化与最终输出直接显示 `.rms2.normalized` 和 `.rms2.out`。

当前完整隐藏维度为 **896**，从加载模型配置读取；epsilon 使用当前运行时的 **1e-6**。完整均方、实际除数均来自完整向量，五维只作局部展示。实际除数为 `sqrt(mean(x²)+epsilon)`，不使用另存的、不含 epsilon 的 `.rms` 作为除数。没有均值中心化，也没有额外 β。

## 实际截图

| 页面 | 1366×768 | 1440×900 | 1024×768 | 390×844 视口 |
| --- | --- | --- | --- | --- |
| 1：FFN 前为什么再次归一化 | [截图](ffn-rmsnorm-1-1366x768.png) | [截图](ffn-rmsnorm-1-1440x900.png) | [截图](ffn-rmsnorm-1-1024x768.png) | [完整页面](ffn-rmsnorm-1-390x844.png) |
| 2：完整均方根计算 | [截图](ffn-rmsnorm-2-1366x768.png) | [截图](ffn-rmsnorm-2-1440x900.png) | [截图](ffn-rmsnorm-2-1024x768.png) | [完整页面](ffn-rmsnorm-2-390x844.png) |
| 3：独立 γ 与最终 FFN 输入 | [截图](ffn-rmsnorm-3-1366x768.png) | [截图](ffn-rmsnorm-3-1440x900.png) | [截图](ffn-rmsnorm-3-1024x768.png) | [完整页面](ffn-rmsnorm-3-390x844.png) |

第一页明确显示两条残差连接及两次 RMSNorm 的位置，并展示当前真实残差向量前五维与前十六维正负柱图。第二页将真实 FFN 输入对应到平方、全维平均、epsilon、开方、相除。第三页对齐展示同五维的 x、x̂、γ、y，支持任意实际隐藏维度的局部计算；γ 是每个维度独立的训练参数，不必等于 1。

沿用已修复的 RMSNorm 布局：桌面无内部纵向滚动，移动端采用整页滚动，不嵌套纵向滚动容器。只有用户主动点击下一步才会继续；没有播放、定时演示或自动跳转。第三页之后手动进入现有 SwiGLU FFN，第一页可返回此前保存的 Attention 页面。

## 复用方式与范围

`ffn-rmsnorm-lesson.js` 直接复用已有 `rmsRecord`、`renderRmsNorm` 的公式、真实数值条带、完整计算过程、γ 示例、柱图和已修复的响应式布局。它先读取真实 `residual/rms2/FFN γ`，再用一个只读的视图适配层接入现有渲染器；适配层沿用旧的字段名称，但引用的始终是 **FFN 数据**，不覆盖任何模型记录。

FFN 自己的标题、说明、第一页面流程及进入 SwiGLU 的提示通过具名区域组合；若共享组件结构变化，会明确报错，避免静默替换错误的区域。Attention 前 RMSNorm 的源码、公式、数据、DOM、文案和样式 **逐字节保持不变**。模型、Worker、矩阵引擎、Tokenization、Embedding、Attention、SwiGLU 实现、课程计算元数据和基础工作台样式均保持不变。

## 数值核对

默认「你」、第 1 层的真实记录：

| 项目 | 数值 |
| --- | --- |
| Token ID / 完整上下文位置 | 56568 / 24（读取 Tokenizer） |
| 完整均方 | 0.00028261719768267165 |
| epsilon | 0.000001 |
| 实际除数 | 0.016840938147344157 |
| 第 0 维残差输入 | 0.021839261054992676 |
| 第 0 维归一化 | 1.2967959642410278 |
| 第 0 维 FFN γ | 0.609375 |
| 第 0 维最终输出 | 0.7902350425720215 |

这些是实际报告值，产品没有硬编码。四个 Token 的前五维详细数据见 [verification.json](verification.json)。

- 四个 Token × 全部 24 层，共 **96** 条完整向量。逐维确认输入严格等于运行时 Float32 的 `X + projected`。
- **86,016** 个归一化分量及 **86,016** 个最终输出与运行时精确一致，γ 与原始 `post_attention_layernorm.weight` 对应。
- **1,320** 个页面原始数值和柱图坐标与真实 FFN 张量对应，未复用 Attention 前数值。分别核对除法与乘 γ 后的 Float32 舍入。
- **48** 组真实 gate/up 投影分量核对，确认最终 `.rms2.out` 确实进入 SwiGLU FFN 的两条输入分支。
- 输入、归一化结果、输出、参数和缓存均未被展示操作修改。

## 测试与布局检查

```text
node tests/ffn-rmsnorm-lesson.mjs
node tests/browser-ffn-rmsnorm.mjs
node tests/rmsnorm-scope.mjs
node tests/computation-lessons.mjs
node tests/browser-rmsnorm.mjs
node tests/browser-stage-navigation.mjs
node tests/browser-attention-single-screen.mjs
node tests/browser-attention-regression.mjs
node tests/workbench-shell.mjs
node build.mjs
```

`FFN_RMS_REPORT` 可指定数值报告路径，`FFN_RMS_SCREENSHOTS` 可指定截图目录；浏览器默认服务为 `http://127.0.0.1:8880/`。

布局记录见 [layout-checks.json](layout-checks.json)：三页 × 四种尺寸 × 默认/末层末维状态，共 **24 组**，检查 **1,848 个容器、1,537 行文字**。逐容器核对高度、溢出及裁切祖先，逐行核对文本，并检查公式符号、SVG 及底栏遮挡；均无裁切或嵌套纵向滚动。桌面单屏，移动端全部区域可滚动到并完整阅读。浏览器还检查四个 Token、层 0/7/23、维度 0/4/895、前后翻页、独立学习进度、无自动播放、无重复推理、Attention 回退及 SwiGLU 衔接。

原真实计算回归的 116 组矩阵核对、124 个教学画面和 832 个计算场景通过；原其余七个计算阶段的 **74** 个浏览器微步骤，以及暂停/恢复、取消、失败重试、减少动态效果、真实生成与 KV 回放通过。Attention 前 RMSNorm、Attention 六页、Embedding 首屏及 BPE/导航衔接的浏览器回归通过。数学、采样、矩阵、模型缓存、Worker 协议、教学动画、工作台结构、构建及六个服务测试通过。两处 RMSNorm、Attention、Embedding 和 Tokenization 的手动教学由各自浏览器入口覆盖。

## 修改文件清单

- `ffn-rmsnorm-lesson.js`：独立 FFN 数据适配、复用教学组件、FFN 文案和真实 Pre-Norm 流程。
- `app.js`：仅为阶段 7 接入三页手动教学、独立页码/维度、进度及衔接。
- `.github/workflows/pages.yml`：静态站点复制新增模块。
- `tests/ffn-rmsnorm-lesson.mjs`、`tests/browser-ffn-rmsnorm.mjs`：真实数据、前后残差顺序、SwiGLU 输入及四种尺寸检查。
- `tests/rmsnorm-scope.mjs`、`tests/computation-lessons.mjs`、`tests/browser-rmsnorm.mjs`、`tests/browser-stage-navigation.mjs`、`tests/browser-attention-regression.mjs`、`tests/browser-attention-single-screen.mjs`、`tests/browser-embedding-intro.mjs`：测试入口适配 FFN 新手动教学，保留其他阶段的检查。
- `tests/README.md`：新增本模块验证说明。
- `docs/ffn-rmsnorm/README.md`、`verification.json`、`layout-checks.json` 及十二张 PNG：实际交付记录。

本次不修改其他教学模块，不推送远程。
