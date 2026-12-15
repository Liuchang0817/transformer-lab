# Tokenization 六页教学交付

本次仅改动第 01 阶段的教学界面与入口绑定。六页分别渲染，只在中央区域替换当前页；没有追加长页面，没有播放按钮或教学定时器。第 3 页已简化为 BPE 作用、真实分词结果和 Token 形式示意；单击下一步进入第 4 页，上一步返回第 2 页。底层真实合并记录保留供数据核对，默认课堂不逐次演示。

## 每页目标与解释文案

| 页 | 核心问题 / 教学目标 | 页面解释 | 下一步 |
| --- | --- | --- | --- |
| 1 | 模型拿到的原始输入是什么？认识原始字符串。 | 我们看到的是文字，但计算机内部需要先用数字表示它们，Tokenizer 才能进一步处理。只展示原始正文，不提前给出分词结果或 ID。 | 用 UTF-8 将文字编码为字节。 |
| 2 | 文字如何变成字节？区分字符、字节和 Token。 | UTF-8 负责将文本编码为字节；后面的 BPE 才会根据词表和合并规则，将这些字节组合成 Token。字符可点击，详情显示真实字节及其范围。 | 依据真实 BPE 规则合并相邻字节符号。 |
| 3 | BPE 如何将字节组织成 Token？理解 BPE 依据词表和合并规则组织字节的作用。 | BPE 根据预先学习的合并规则，将字节序列组织成词表中的 Token。页面直接呈现真实 Token 结果；字符、词语、子词/片段均另标为概念示意。 | 查看最终 Token 序列与对应文本片段。 |
| 4 | 最终文本被分成了哪些 Token？认识模型实际使用的离散文本单位。 | Tokenization 的结果不是简单地按字符切分，而是根据模型词表和合并规则得到的一组离散单位。Token 可以是一个字、完整词语、子词，也可能是部分字节。 | 在词表中找到每个 Token 的数字编号。 |
| 5 | 每个 Token 如何获得数字编号？区分 Token、词表 ID 和序列位置。 | Token ID 决定查词表中的哪一项；Position 决定 Token 在当前序列中的位置。ID 不表示语义大小，也不是序列位置。聊天模板中的模型位置与从 0 开始的正文序号另行对照。 | 按原顺序组成最终 Input IDs。 |
| 6 | 模型最终拿到了什么？认识交付给后续模型的有序 ID 序列。 | Tokenizer 完成后，模型获得了一组 Token ID。接下来会使用这些 ID，从 Embedding 矩阵中查出对应的向量表示。正文序列与加入角色模板后的完整输入明确分开，完整 IDs 可展开查看。 | 用户主动点击进入原有 Embedding & Position。 |

文案来源：`tokenization-lesson.js` 的 `TOKENIZATION_COURSE` 与页面渲染函数。

## 真实数据来源

固定正文为「你叫什么名字」。继续复用 `lesson.js / prepareQuestion()`、现有 `Qwen2Tokenizer.encode()`、`inspect()`、`vocab`、`merges`、`bytes` 和 `labels`；没有更改分词算法或增加另一套分词器。

- `qwen2.5/tokenizer.json` 的 SHA-256：`c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`。
- UTF-8 来自真实 `TextEncoder`：6 个字符，18 个字节。
- 合并记录来自 `inspect()`：全部 14 次按实际顺序重放。每次以记录中的 start / split / end 连接相邻块，并核对实际规则 rank；当前固定正文的每次选择均为候选中最小 rank。
- 第 3 页默认只讲 BPE 的作用和真实结果；合并路径、候选规则与 rank 不再进入主教学画面。底层读取接口与来源核对仍保留。
- 最终 Token：`你 / 叫 / 什么 / 名字`；正文 IDs：`[56568, 99882, 99245, 101419]`。数字是当前真实词表的核对结果，产品代码没有硬编码这些 ID。
- 正文序号是 0–3；当前聊天模板中的模型位置是 24–27，完整模板输入共 33 个 Token。这些值由 `prepareQuestion()` 读取并计算，页面不手写位置。

详细字节、合并记录、词表 ID、正文及模板位置见 [verification.json](verification.json)。

## 实际页面截图

| 页面 | 1366×768 | 1440×900 | 1024×768 |
| --- | --- | --- | --- |
| 1 · 输入文本 | [截图](page-1-1366x768.png) | [截图](page-1-1440x900.png) | [截图](page-1-1024x768.png) |
| 2 · UTF-8 | [截图](page-2-1366x768.png) | [截图](page-2-1440x900.png) | [截图](page-2-1024x768.png) |
| 3 · BPE 作用与真实结果（当前版本） | [截图](../bpe-navigation/bpe-1366x768.png) | [截图](../bpe-navigation/bpe-1440x900.png) | [截图](../bpe-navigation/bpe-1024x768.png) |
| 4 · Token 序列 | [截图](page-4-1366x768.png) | [截图](page-4-1440x900.png) | [截图](page-4-1024x768.png) |
| 5 · Token ID | [截图](page-5-1366x768.png) | [截图](page-5-1440x900.png) | [截图](page-5-1024x768.png) |
| 6 · Input IDs | [截图](page-6-1366x768.png) | [截图](page-6-1440x900.png) | [截图](page-6-1024x768.png) |

三个桌面尺寸均保持正文、主要可视化、解释及底部导航同屏。移动端允许中央内容区域滚动，导航保持可用。第 1、2、4、5、6 页内容未变，截图保留上一版本的导航；本次新导航截图与测试结果见 `../bpe-navigation/README.md`。

## 修改文件

- `tokenization-lesson.js`：独立的六页课件、真实记录重放、局部选择及限定到本模块的样式。
- `app.js`：第 01 阶段渲染入口、手动导航、真实数据准备和选择状态；未改其他阶段的计算逻辑。
- `.github/workflows/pages.yml`：静态发布文件清单增加新模块；未发布或推送。
- `tests/tokenization-lesson.mjs`、`tests/browser-tokenization.mjs`：真实来源、合并顺序、页面与交互检查。
- `tests/computation-lessons.mjs`：原应用测试夹具加载新教学模块，增加手动合并与禁止跳过断言；原数值核对保留。
- `tests/browser-attention-single-screen.mjs`、`tests/browser-attention-regression.mjs`：将第 01 阶段的新手动课程行为纳入预期，其余阶段仍按原行为检查。
- `tests/README.md`：现行测试入口说明。
- 本目录：实际截图、来源核对 JSON 与交付说明。

## 验证入口

启动 `python serve.py --port 8880`，运行：

```text
node tests/tokenization-lesson.mjs
node tests/browser-tokenization.mjs
node tests/computation-lessons.mjs
node tests/browser-attention-single-screen.mjs
node tests/browser-attention-regression.mjs
node tests/workbench-shell.mjs
node tests/lesson-motion.mjs
node tests/lesson-rendering.mjs
node tests/attention-slides.mjs
node tests/attention-labels.mjs
node build.mjs
```

数据报告可用 `TOKENIZATION_REPORT=docs/tokenization/verification.json` 输出；截图目录可用 `TOKENIZATION_SCREENSHOT_DIR` 指定。Tokenizer、推理引擎、Worker、矩阵计算、Attention 六页及工作台基础布局文件均未修改。

实际检查结果（2026-12-15）：

- 六页真实数据、全部 14 次 BPE 来源、候选 rank、完整字节顺序、词表 ID、模板位置和只读性核对通过。
- Chrome 的 1366×768、1440×900、1024×768 和 390×844 页面与交互检查通过；三个桌面尺寸无整页滚动，BPE 默认页已改为作用概览与真实结果，四组 Token/ID 映射同时可见。
- Attention 六页、五种尺寸、全部真实数值、原自由探索、手动 FFN 跳转及真实生成回归通过。
- 其余十个阶段的 94 个原微步骤通过，包括前后/重播、相同帧暂停续播、快速点击、上下文/深度切换、Worker 读取失败重试、移动端、真实生成与 K/V 回放；无浏览器脚本错误。
- 116 组真实矩阵证明、124 个教学画面、832 个真实权重场景及原学习/检查器视图检查通过；权重、模型、缓存及激活未被教学检视改写。
- 工作台结构、部署模块清单、动画控制、数值覆盖层、Attention 数据标签、构建和差异格式检查通过。

无未完成项。未展开或重构 Embedding & Position；最后一页仅通过用户点击进入其原有教学模块。
