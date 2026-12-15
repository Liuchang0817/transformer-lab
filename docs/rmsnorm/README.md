# Attention 前 RMSNorm：三页手动课件

本模块对应内部阶段 `2`（导航 `03 RMSNorm`）。输入继续使用「你叫什么名字」，正文 Token 来自真实 Qwen Tokenizer；完整聊天上下文为 33 个位置，正文为 4 个 Token。首次打开默认追踪「你」。层选择、Token 选择和计算维度更新均保留当前页码。已有生成位置的追踪也继续读取对应的真实前向记录。

## 本轮布局修复（基线 0505756）

本轮产品改动**仅限 `rmsnorm-lesson.js` 的 CSS**。三页的教学文字、公式、DOM、数值格式、真实张量读取和计算代码均与基线完全相同；`app.js`、模型引擎、epsilon、γ 和原数值报告保持不变。

- 桌面：外层采用具有内容最小高度的网格，主教学区按内容高度布局，移除 `.rn-main` 的独立滚动。外层保留必要的滚动兜底，不再用 `overflow:hidden` 隐藏超出的教学内容。三个指定桌面尺寸中，三页及底部控制均单屏可见，无纵向滚动条。
- 移动：仅 RMSNorm 页面采用文档整体纵向滚动，取消中央区及主内容区的嵌套纵向滚动。向量的五个数值自然分成两行，计算表达式允许换行；底部教学控制保持可见。离开 RMSNorm 后恢复其他模块原布局。
- 没有缩小核心公式字号或删除教学内容；只调整内容高度、柱图留白、容器排列和必要换行。

新的检查覆盖 **24 组实际布局**：三页 × 四种尺寸 × 默认状态/末层末维状态，共检查 **1,832 个子容器**及 **1,467 行文字**。逐个记录子容器 `clientHeight/scrollHeight`、宽度、overflow，以及主要内容边界；逐行检查文字和裁切祖先，同时检查公式符号、SVG 子图形及底栏遮挡，均无裁切或嵌套纵向滚动。移动端逐块滚动到真实内容位置，确认均可完整阅读，按钮可点击。

另在 1024×600 的较矮窗口中，用相同 DOM 和真实数据加载旧版 CSS，复现第二页 **53 处裁切边界问题**及 `.rn-main` 内部滚动；换回新版后，三页均无文字、公式或 SVG 裁切，仅有一个外层滚动容器。详细结果见 [layout-checks.json](layout-checks.json) 的 `legacyReproduction` 与 `fallbackLayouts`。

本轮验证通过：完整 896 维 RMS、真实 epsilon/γ、86,016 个归一化分量与 86,016 个输出分量；Token/Layer/Dimension 切换、前后翻页、进度及移动端离开本模块后的布局恢复。工作台结构、局部教学渲染和构建测试通过。

本轮修改清单：`rmsnorm-lesson.js`（仅 CSS）、`tests/browser-rmsnorm.mjs`、`tests/rmsnorm-layout-audit.mjs`、`tests/rmsnorm-scope.mjs`、本说明、`layout-checks.json` 和本目录十二张实际截图。其余模块及原 `verification.json` 均未修改。

## 实际页面

| 页面 | 1366×768 | 1440×900 | 1024×768 | 390×844 移动视口 |
| --- | --- | --- | --- | --- |
| 1：为什么需要归一化 | [截图](rmsnorm-1-1366x768.png) | [截图](rmsnorm-1-1440x900.png) | [截图](rmsnorm-1-1024x768.png) | [完整页面](rmsnorm-1-390x844.png) |
| 2：完整向量怎样计算 RMS | [截图](rmsnorm-2-1366x768.png) | [截图](rmsnorm-2-1440x900.png) | [截图](rmsnorm-2-1024x768.png) | [完整页面](rmsnorm-2-390x844.png) |
| 3：可学习参数 γ | [截图](rmsnorm-3-1366x768.png) | [截图](rmsnorm-3-1440x900.png) | [截图](rmsnorm-3-1024x768.png) | [完整页面](rmsnorm-3-390x844.png) |

十二张截图均为本轮真实运行重新生成；移动端为 390×844 视口下的完整文档长图，保留全部教学内容。

第一页展示前 5 个输入值及前 16 维的真实正负柱图，解释整体尺度。第二页用公式和流程对应平方、全维平均、加 epsilon、开方及原向量相除，前五维仅作局部示例。第三页对齐展示 x、x̂、y，输出单元同时标出该维真实 γ；可以选择任意实际隐藏维度查看计算。原始数值保存在单元属性和悬停提示中，页面为便于阅读舍入到五位有效数字。

三页均由用户主动点击下一步推进；没有时间线、播放、自动跳转或额外验收页面。第三页之后手动进入现有 Attention。底部保留原上一步、下一步和学习进度。

## 真实数据与数学核对

来源是现有运行时保存的 `rows[position].layers[layer].input`、`rms1.normalized`、`rms1.out`；γ 来自同层 `input_layernorm.weight`，通过已有 `norms.blocks[layer].rms1` 读取。后续层输入取该层 `.input`，不误用初始 Token Embedding，也不使用 FFN RMSNorm 的 residual/rms2。

当前模型隐藏维度 **896**、层数 **24**，从真实模型配置读取。实际 epsilon 来自 `qwen2-runtime.js` 的 `RMS_NORM_EPS = 1e-6`。采用实际除数 `sqrt(mean(x²)+epsilon)`；运行时另存的 `.rms` 不含 epsilon，页面没有把它误当作实际除数。没有减均值，没有 β。

RMS 对每个 Token 的完整 896 维独立计算。归一化和乘 γ 均直接显示运行时 Float32 结果，核对时分别处理除法和乘法后的 Float32 舍入。共同除数保留各维相对比例（舍入除外），γ 则可以改变最终比例，不宣称所有 Token 范围完全一致或保证消除梯度爆炸。

默认「你」、第 1 层的真实核对：

| 项目 | 数值 |
| --- | --- |
| Token ID / 完整聊天位置 | 56568 / 24（来自 Tokenizer） |
| 完整平方和 | 0.17233002611187984 |
| 完整均方 | 0.0001923326184284373 |
| epsilon | 0.000001 |
| 实际除数 | 0.013904410035252748 |
| 第 0 维输入 | 0.013660340569913387 |
| 第 0 维归一化 | 0.9824466109275818 |
| 第 0 维 γ | -0.046875 |
| 第 0 维最终输出 | -0.04605218395590782 |

以上是本次实际运行报告，不是产品硬编码数据。四个 Token 的前五维输入、平方、归一化、γ、输出，以及全维核对统计见 [verification.json](verification.json)。

## 检查结果

- 真实权重：四个正文 Token × 全部 24 层，共 **96** 条完整向量；**86,016** 个归一化分量与 **86,016** 个最终输出逐项精确相等。γ 同时核对原始模型参数，检查 **1,320** 个页面原始数值，并核对 SVG 柱图与真实输入一致。输入、参数和缓存未改变。
- 布局：三页 × 三种桌面尺寸，共 **9** 个默认布局均无整页、中央区域或主要内容裁切；另检查 390×844 移动端整页滚动及底栏。本轮新增末层末维状态、逐行文字/公式/SVG 检查与矮窗口回归。[layout-checks.json](layout-checks.json) 保存实际几何结果。
- 交互：四个 Token、层 0/7/23、维度 0/4/895、局部分量点击、前后往返、选择状态及 1/3–3/3 进度通过。隐藏的播放入口也不能推进页面。只发生一次初始 Prefill，无教学 Append。
- 衔接：RMSNorm → Attention，Attention 六页 → FFN 及返回通过。FFN RMSNorm 仍为内部阶段 7，使用独立 rms2 数据及原七个教学步骤。
- 原真实计算回归：116 组矩阵证明、124 个教学画面、832 个实际计算场景、36 个学习视图、36 个工作台视图和 180 个检查器视图通过。
- 原浏览器回归：其余八个计算阶段的 **81** 个微步骤、失败重试、取消、暂停/恢复、减少动态效果、真实生成和 KV 回放通过。Attention 六页全交互、Embedding 四页、BPE 与导航衔接浏览器回归通过；无浏览器脚本错误。
- 原数学、矩阵、缓存、Worker 协议、动画、局部教学渲染、工作台结构、构建及 6 个服务测试通过。范围检查确认 **27** 个 Tokenizer、Embedding、Attention、FFN、课程、模型、Worker、矩阵及工作台布局源码与基线 `5a97ed1` 一致。

执行入口：

```text
node tests/rmsnorm-lesson.mjs
node tests/rmsnorm-scope.mjs
node tests/browser-rmsnorm.mjs
node tests/computation-lessons.mjs
node tests/browser-attention-regression.mjs
node tests/browser-attention-single-screen.mjs
node tests/browser-stage-navigation.mjs
node tests/browser-embedding-intro.mjs
node tests/browser-embedding-continuation.mjs
```

`RMS_REPORT=docs/rmsnorm/verification.json` 输出真实数据报告；`RMS_SCREENSHOTS` 可指定截图目录。浏览器测试需先启动本地服务，默认地址 `http://127.0.0.1:8880/`。原有测试命令见 `tests/README.md`。

## 模块初次交付文件（0505756）

- `rmsnorm-lesson.js`：三页呈现、真实记录适配、数学排版、向量可视化及模块限定样式。
- `app.js`：仅为阶段 2 接入三页手动教学、进度、选择及下一阶段衔接。
- `.github/workflows/pages.yml`：静态站点复制清单包含新增页面模块。
- `tests/rmsnorm-lesson.mjs`、`tests/rmsnorm-scope.mjs`、`tests/browser-rmsnorm.mjs`：数据、范围、浏览器检查。
- `tests/computation-lessons.mjs`、`tests/browser-attention-regression.mjs`、`tests/browser-attention-single-screen.mjs`、`tests/browser-stage-navigation.mjs`、`tests/browser-embedding-intro.mjs`、`tests/browser-embedding-continuation.mjs`：原测试适配 RMSNorm 的三页入口及手动状态，保留其他模块测试。
- `tests/README.md`：现行验证入口。
- `docs/rmsnorm/README.md`、`verification.json`、`layout-checks.json`、PNG：交付记录及实际截图；本轮已更新布局记录和四种尺寸的截图。

未更改模型、Tokenizer、矩阵引擎、Worker、真实张量接口、FFN RMSNorm 计算逻辑或其他教学页面；不推送远程。
