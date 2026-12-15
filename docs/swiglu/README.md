# SwiGLU FFN：四页手动教学

本次仅替换导航 **06 SwiGLU FFN**（内部标识仍为 `8`）的教学呈现。问题仍为「你叫什么名字」，Token、ID、完整聊天位置和推理数据均读取当前真实 Qwen2.5 模型。默认追踪「你」，完整上下文为 33 个位置，正文为四个真实 Token。

## 四个实际页面

| 页面 | 1366×768 | 1440×900 | 1024×768 | 390×844 视口 |
| --- | --- | --- | --- | --- |
| 1：整体结构 | [截图](swiglu-1-1366x768.png) | [截图](swiglu-1-1440x900.png) | [截图](swiglu-1-1024x768.png) | [完整页面](swiglu-1-390x844.png) |
| 2：Gate / Up 两组权重 | [截图](swiglu-2-1366x768.png) | [截图](swiglu-2-1440x900.png) | [截图](swiglu-2-1024x768.png) | [完整页面](swiglu-2-390x844.png) |
| 3：SiLU 与同维相乘 | [截图](swiglu-3-1366x768.png) | [截图](swiglu-3-1440x900.png) | [截图](swiglu-3-1024x768.png) | [完整页面](swiglu-3-390x844.png) |
| 4：Down 矩阵映射 | [截图](swiglu-4-1366x768.png) | [截图](swiglu-4-1440x900.png) | [截图](swiglu-4-1024x768.png) | [完整页面](swiglu-4-390x844.png) |

第一页用同一个真实输入分出两条路径，在输入、Gate、Up、门控结果和最终输出附近展示局部真实分量。第二页以紫色和蓝色区分两组实际权重；同一个输入、两张 5×3 权重切片、各八个输出分量及同步选中列共同解释投影。第三页展示真实 Gate 分量在 SiLU 曲线上的位置，以及八行对齐的 Gate、SiLU、Up 和乘积；选择维度时整行同步高亮。第四页把五个真实 h 分量、Down 对应列、局部逐项乘积和完整求和终值放在一起，并对比原 FFN 输入和变换输出的前五维。

这些都是局部预览；没有把五维或八维预览当作完整投影。页面中的显示值为方便阅读舍入，悬停和数值属性保留原值。移动端将长公式等价分行展示，不缩小全部文字。

## 真实数据、维度与运算方向

当前配置读取结果为隐藏维度 **896**、中间维度 **4864**、模型层数 **24**。产品不硬编码这些维度。

| 运算 | 存储权重形状 | 界面实际乘法 |
| --- | --- | --- |
| Gate | Wgate：4864×896 | x [1×896] × Wgateᵀ [896×4864] |
| Up | Wup：4864×896 | 同一个 x [1×896] × Wupᵀ [896×4864] |
| Down | Wdown：896×4864 | h [1×4864] × Wdownᵀ [4864×896] |

当前这三个投影没有额外偏置。统一采用行向量约定：

```text
x = 本层 FFN RMSNorm 的真实输出
g = x Wgateᵀ
u = x Wupᵀ
a = SiLU(g) = g / (1 + exp(-g))
h = a ⊙ u
y = h Wdownᵀ
```

`x/g/u/h/y` 分别直接对应同一 Token、同一层记录中的 `rms2.out/gate/up/activated/compressed`。SiLU 数值复用现有 `buildMatrixScene` 的只读 Float64 SiLU 数据视图；运行时不先把 a 舍入为 Float32，而是在乘 Up 后将 h 保存为 Float32。曲线上的点也使用所选真实 Gate 和对应 SiLU 值。

Gate 和 Up 是不同的学习参数。Up 不是原始 Token 内容，SiLU 调节值不是概率或人为开关；SiLU 可以为负，也可以大于 1。逐元素乘法的第 j 维只对应另一分支第 j 维，不求和，结果仍为 4864 维。

真实权重通过原有 `RemoteMatrix` 和 Worker `inspectTensor` 有界读取；权重按转置后的运算方向展示。局部乘积使用实际 INT8 参数的 Float32 反量化切片，完整终值读取原有运行时结果，不通过局部求和代替完整运算。没有重新实现 FFN 推理引擎。

### 残差路径不与 FFN 输入混淆

```text
R = Attention 输出与本层输入残差相加后的状态
x = RMSNorm_FFN(R)
y = SwiGLU(x)                     // 页面展示的 FFN 变换输出，尚不含残差
Z = Float32(R + y)                 // 当前真实运行时已完成的本层残差结果
```

残差相加用的是归一化之前的 R，不是 x。第四页明确显示 y 与本层最终 Z 的区别，并展示选中维度的真实残差数值。得到的是更新后的隐藏表示，不是新生成的 Token；各模型层重复同样结构，之后才查看末层的 Final RMSNorm 与 Logits。

## 数值核对结果

四个正文 Token、全部 24 层均参与检查：

- **864** 组完整 Gate / Up / Down 权重列点积核对，每次使用全部 896 或 4864 个输入分量。本次独立核对与运行时的最大差异为 **0**。
- **466,944** 个 SiLU 及 Float32 逐元素乘积逐项精确相等。
- **86,016** 个残差分量确认使用 `Float32(R + y)`。
- **4,832** 个实际页面原始值与对应 Token、层、维度和真实转置权重切片一致。
- 参数读取、页面渲染和计算检视不修改源张量、模型参数或缓存；教学仅初始 Prefill 一次，没有 Append 或重复推理。

默认「你」、第 1 层、第 0 维的实际结果：

| 项目 | 原始数值 |
| --- | --- |
| x₀ | 0.7902350425720215 |
| Gate g₀ | 0.4722789525985718 |
| Up u₀ | 0.47900083661079407 |
| SiLU(g₀) | 0.29088747492961126 |
| Float32(SiLU(g₀) × u₀) | 0.13933534920215607 |
| 完整 Down 输出 y₀ | -0.47697699069976807 |
| 残差输入 R₀ | 0.021839261054992676 |
| 本层残差结果 Z₀ | -0.4551377296447754 |

这些是实际报告值，不是产品常量。三个投影的存储/逻辑形状、完整输入长度、前五项真实权重与局部乘积、完整运行时输出，以及四个 Token 的向量数值见 [verification.json](verification.json)。

## 布局与交互检查

[layout-checks.json](layout-checks.json) 保存四页 × 四种尺寸 × 默认/末层末维状态，共 **32 组**检查，覆盖 **4,160 个容器、2,704 行文字**。逐容器记录高度与溢出，逐行检查文字及裁切祖先，检查公式符号、求和式的横向阅读顺序、SVG 曲线/真实点边界和底栏遮挡。所有目标尺寸均无裁切、无嵌套纵向滚动；桌面单屏，移动端整页滚动，底部控制可见。

交互验证覆盖四个 Token、层 0/7/23、中间维度 0/17/4863、输出维度 0/17/895、权重列/表格维度点击、前后翻页、独立页码与维度保持，以及 FFN RMSNorm 回退和原 Final RMSNorm 衔接。没有播放、定时动画或自动跳步；异步读取只刷新当前页，始终需要点击下一步才能继续。

另用真实检查回复验证延迟返回、旧层数据返回、跨权重分块读取及读取失败：旧回复不能覆盖当前层；尚未读完的权重显示读取状态，不填入伪造数值；失败显示说明并阻止继续，可改变层/维度重试。

## 测试命令与范围

```text
node tests/swiglu-lesson.mjs
node tests/swiglu-scope.mjs
node tests/browser-swiglu.mjs
node tests/computation-lessons.mjs
node tests/browser-ffn-rmsnorm.mjs
node tests/browser-attention-single-screen.mjs
node tests/browser-attention-regression.mjs
node tests/browser-embedding-intro.mjs
node tests/workbench-shell.mjs
node build.mjs
```

`SWIGLU_REPORT` 可指定数值报告路径；`SWIGLU_SCREENSHOTS` 可指定截图目录。浏览器测试默认使用本地服务 `http://127.0.0.1:8880/`。

原真实计算回归的 116 组矩阵证明、124 个教学画面、832 个计算场景、36 个学习视图、36 个工作台视图和 180 个检查器视图通过。其余六个计算阶段保留的 **64** 个原浏览器微步骤，以及暂停/恢复、取消、失败重试、减少动态效果、真实生成和 KV 回放通过。FFN RMSNorm、Attention 六页和 Embedding 首屏浏览器回归通过。原数学、矩阵、Worker 协议、教学动画、数值覆盖层、工作台结构及构建检查通过。

范围检查确认 **31** 个两处 RMSNorm、Tokenizer、Embedding、Attention、Final 阶段视图、模型、Worker、矩阵、课程和工作台布局源码与基线 `d5cea17` 完全相同。原内部阶段 8 的十个微步骤元数据保留，只有该阶段的教学呈现替换成四页手动课件。

## 修改文件清单

- `swiglu-lesson.js`：四页渲染、真实记录适配、矩阵切片、只读 SiLU 图、选中状态、异步权重及模块限定布局。
- `app.js`：仅为阶段 8 接入四页、手动进度、独立维度/页码与前后衔接。
- `.github/workflows/pages.yml`：静态站点复制新增模块。
- `tests/swiglu-lesson.mjs`、`tests/swiglu-scope.mjs`、`tests/swiglu-layout-audit.mjs`、`tests/browser-swiglu.mjs`：数值、范围、深度布局与交互验证。
- `tests/computation-lessons.mjs`、`tests/browser-attention-regression.mjs`、`tests/browser-attention-single-screen.mjs`、`tests/browser-ffn-rmsnorm.mjs`、`tests/browser-embedding-intro.mjs`：原测试入口适配 SwiGLU 四页，其余检查保留。
- `tests/README.md`：验证入口说明。
- `docs/swiglu/README.md`、`verification.json`、`layout-checks.json` 和十六张 PNG：实际截图与检查记录。

没有修改其他教学模块或底层计算，不推送远程。
