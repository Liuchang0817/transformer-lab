# Autoregressive Generation 四页教学

仅替换导航 09（内部 stage 11）的教学内容与手动路由。模型、Worker、Tokenizer、采样算法、权重和其他教学模块保持原实现。

## 四页与实际截图

1. 自回归原理：完整上下文、下一 Token 预览，以及明确标记为结构示意的因果可见性图。
2. Token 追加：真实输入 ID、追加位置、长度变化；历史为浅色，最新追加为紫色，尚未提交的预测为蓝色虚线。
3. KV Cache：真实 Prefill/Decode 记录、各层缓存结构、GQA 共享关系与真实 K/V 切片。
4. 完整循环：Prefill → Logits → Sampling → 实际停止判断 → 继续时追加并 Decode；展示完整真实回答与停止原因。

| 页面 | 1366×768 | 1440×900 | 1024×768 | 390×844 |
| --- | --- | --- | --- | --- |
| 1 | [截图](autoregressive-1-1366x768.png) | [截图](autoregressive-1-1440x900.png) | [截图](autoregressive-1-1024x768.png) | [截图](autoregressive-1-390x844.png) |
| 2 | [截图](autoregressive-2-1366x768.png) | [截图](autoregressive-2-1440x900.png) | [截图](autoregressive-2-1024x768.png) | [截图](autoregressive-2-390x844.png) |
| 3 | [截图](autoregressive-3-1366x768.png) | [截图](autoregressive-3-1440x900.png) | [截图](autoregressive-3-1024x768.png) | [截图](autoregressive-3-390x844.png) |
| 4 | [截图](autoregressive-4-1366x768.png) | [截图](autoregressive-4-1440x900.png) | [截图](autoregressive-4-1024x768.png) | [截图](autoregressive-4-390x844.png) |

前 3 页截图处于真实生成 3 轮后的检查点；第 4 页截图展示真实生成至 EOS 的完整回答。每张图由实际页面截取，移动端为整页截图。

## 真实输入与生成记录

本项目实际模型为 Qwen2.5-0.5B-Instruct INT8。使用原有固定输入「你叫什么名字」及真实聊天模板。正文是 4 个 Token，完整 Prompt 为 33 个，前置模板 24 个、回答模板 5 个；正文位置与 Token ID 从 Tokenizer 读取。页面可展开完整解码文本及全部输入 ID。

验证采用实际默认配置：temperature=0.7，method=top-p，k=20，p=0.8，seed=42。每步复用原来的 `distribution/rankedFor → randomAt → choose → emitToken → append` 路径，没有新增生成引擎。下一 Token 的预览与随后实际选择逐项相等。

本次真实回答：

> 我是来自阿里云的超大规模语言模型，我叫通义千问。

共 18 次真实选择，前 17 个普通 Token 实际追加并 Decode，第 18 个为 EOS。第一个追加位置为 33；输入长度从 33 增长到 50。每轮完整输入 ID、选择 ID/文本、随机数、追加状态、缓存字节数和停止原因记录在 [verification.json](verification.json)。回答只解码真实选择序列，停止标记单独显示；没有预置回答字符串。

原 `emitToken` 在选择 Token 后、追加前检查 EOS、END_OF_TEXT 和最大选择次数 64。因此终止轮不会再追加或执行 Decode，包括达到上限时选中的普通 Token。界面明确呈现这一实际顺序，普通标点不作为 EOS。本项目没有在此新增 Stop Sequence。

## Prefill、Decode 与 GQA 核对

| 阶段 | 实际处理 Token 数 | 输入/缓存长度 | 全部层 K/V 字节数 |
| --- | ---: | ---: | ---: |
| Prefill | 33 | 33 | 811008 |
| Decode 1 | 1 | 34 | 835584 |
| Decode 2 | 1 | 35 | 860160 |
| Decode 3 | 1 | 36 | 884736 |
| 最后一次 Decode | 1 | 50 | 1228800 |
| EOS 停止 | 0 | 50 | 1228800 |

配置和元数据来自模型与原 Worker：24 层、14 个 Query Heads、2 个 KV Heads、每头 64 维。每层 K、V 各自的逻辑形状为 `[L, 2, 64]`；底层保存逐位置的 Float32 K/V 数组。总字节数为 `24 × L × 2(K/V) × 2(KV Heads) × 64 × 4`。

真实 GQA 对应关系为 Q1–Q7 → KV1、Q8–Q14 → KV2。缓存保存 2 组 KV，并非 14 组；Decode 仍读取历史 K/V 参与注意力，只省去历史 Token 的重复前向计算。无缓存栏明确为计算量对照，没有声称重新运行了无缓存模型。

数值测试逐轮核对首层/末层、两个 KV Heads、首位/Prompt 末位/新增位置，共 27,648 个 K/V 分量与真实激活值精确相等。每次 Decode 前后检查全部历史缓存对象身份和字节哈希，确认既有 K/V 未改写。

历史回放使用已记录的真实前缀、缓存元数据和现有缓存切片，不回滚 Worker，不重新采样或 Decode。页面明确区分检查点前缀长度与 Worker 最新长度。

## 功能与布局验证

```text
node tests/autoregressive-lesson.mjs
node tests/autoregressive-scope.mjs
node tests/browser-autoregressive.mjs
node tests/computation-lessons.mjs
node tests/browser-probability.mjs
node tests/browser-attention-regression.mjs
node tests/browser-attention-single-screen.mjs
node tests/browser-embedding-intro.mjs
node tests/browser-final-logits.mjs
```

`AUTOREGRESSIVE_REPORT` 可指定数值报告路径；`AUTOREGRESSIVE_SCREENSHOTS` 可指定截图目录。浏览器需要正在运行的本地应用，默认 `http://127.0.0.1:8880/`，可用 `LAB_URL` 更改。

- 数值检查：18 轮真实采样到 EOS；完整输入 ID 与缓存长度对应；112 个页面数值源核对；原 `emitToken` 与基线源码一致。直接执行该原函数的 EOS、结束标记和最大长度测试均无额外追加；覆盖普通标点、异步旧回复和读取失败。
- 范围检查：42 个其他教学模块、模型/矩阵引擎、Tokenizer、Worker、课程与整体布局源文件与 `8df117f` 一致。
- 浏览器检查：四页 × 四种尺寸 × 生成中/生成结束两种状态，共 32 组实际布局。逐容器检查 clientHeight/scrollHeight、文字行边界、MathML、图形、底栏和溢出祖先。桌面主内容无纵向滚动、无裁切；移动端整页滚动，无主内容嵌套纵向滚动。可选完整上下文在桌面为有界阅读区域，移动端随整页展开。
- 交互检查：页面切换、历史回退与前进不追加；真实生成按钮一次只推进一个 Token；加载、等待、隐藏播放入口均不自动生成；首末层/两个 KV Heads/首末位置切换；第 4 页逐次点击至 EOS，再主动完成课程；完成后仍能回看前三页和返回 Sampling。
- 原有综合计算测试：116 个矩阵证明、124 个动画计划、832 个真实计算值及 36 个学习/工作台检查通过；模型缓存、Worker 协议、矩阵/学习数学、渲染、导航、部署资源与服务测试通过。其余可选计算阶段保留 38 个浏览器微步骤；Attention 六页、Embedding 查表和 Probability/Sampling 的独立浏览器测试覆盖衔接与真实数据。Final RMSNorm/Logits 原浏览器测试也通过四种尺寸、24 组布局和真实权重/Logits 核对。其较早一次运行报告的第 2 页滚动问题，在基线与当前版本的独立对照中均未复现，随后完整单独重跑通过；该模块未修改。

完整布局结果与真实浏览器生成记录见 [layout-checks.json](layout-checks.json)。不新增验收页面或教学流程外的工程面板。

## 修改文件清单

产品文件：

- `autoregressive-lesson.js`：四页内容、真实记录适配、只读缓存控制器及模块内样式。
- `app.js`：stage 11 手动课程、页面/检查点状态、单 Token 生成入口与缓存查看接线。
- `.github/workflows/pages.yml`：部署包含新教学模块。

测试文件：

- `tests/autoregressive-lesson.mjs`
- `tests/autoregressive-layout-audit.mjs`
- `tests/autoregressive-scope.mjs`
- `tests/browser-autoregressive.mjs`
- `tests/computation-lessons.mjs`
- `tests/browser-attention-regression.mjs`
- `tests/browser-attention-single-screen.mjs`
- `tests/browser-embedding-intro.mjs`
- `tests/browser-probability.mjs`
- `tests/README.md`

交付记录：本 README、`verification.json`、`layout-checks.json` 和上表 16 张截图，均位于 `docs/autoregressive/`。
