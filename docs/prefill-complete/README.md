# 完整 Prefill 教学接入

## 实施前映射

| Prefill 步骤 | 已有模块 | 本轮处理 | 数据来源 |
| --- | --- | --- | --- |
| Prompt / Tokenization | `renderTokenization` 六页 | 原位复用完整课程，加真实聊天模板上下文 | `prepareQuestion`、真实 Tokenizer、`prefillRecord.ids` |
| Embedding & Position | `renderEmbeddingIntro` + `renderEmbeddingContinuation` 四页 | 共用原组件，适配完整 Prompt 中任意位置 | `rows[position].token`、真实配置、Worker `inspectRope` |
| Transformer Layer | 已有四类课程和 Layer 总览 | 保留 24 层自由选择与原位展开 | 当前位置/Layer 记录及独立 γ |
| KV Cache | 原来只有单页前缀/数据展示 | 新建来源、存储、增长、读取四页 | `layers[layer].kRaw/k/v/q/weights/mixed` |
| Prefill 完成 | 原来单页交接 | 完整处理状态和最后位置输出交接 | 全部位置/Layer 记录、固定最后位置末层输出 |

运行时审查：Worker 对 Prompt IDs 按序调用 `model.forward`；每个位置依次经过各层。每层计算 `qRaw/kRaw`，Q/K 应用 RoPE，V 直接投影，随后 `cache.push({k,v})`，再从缓存读取 Attention。Worker 完成全部 Prefill 后返回记录。K/V 与返回的层记录来自同一数组；只读界面不需要新增执行接口。增长视图基于本层真实 K/V 的前缀，不声称是实时暂停或全层同一时刻的快照。

## 已有模块怎样真正复用

Prefill 第一、二步直接渲染原 `renderTokenization` 六页、`renderEmbeddingIntro` / `renderEmbeddingContinuation` 四页，不是摘要页或独立课程跳转。查表、完整输入矩阵、位置解释、真实二维 Q/K RoPE 以及原 Token/字节/维度交互均保留。

正文仍取真实 `prepareQuestion` 的分词记录；完整 Chat Template、system/user/assistant 片段、特殊 Token ID 与 Position 从同一记录呈现。正文分词和完整模型输入分别标注。原课程用于正文分词示例；若追踪模板位置，说明文字会明确区分，不拿正文 Token 冒充该模板位置。

Embedding 接收同一次 Prefill 的完整 `rows` / `ids`，选中正文时沿用原四个正文行；选中模板位置时，仅将当前附近四个真实位置作为显示窗口。完整矩阵仍是实际 `T×d`。原组件新增可选 `scopeLabel`，避免把含模板的窗口误称为正文；默认独立课程文案不变，没有复制查表或旋转算法。

RoPE 页通过原 Worker `inspectRope` 读取当前 Position / pair 的真实 Float32 cos/sin；Q/K 前后值读取当前 Layer 和 GQA 映射。异步返回按记录、位置和维度对隔离；不会把旧位置的旋转结果混入新位置。不使用 Embedding + Position Embedding 的绝对位置相加方式。

第三步继续复用原 Layer 页面和 RMSNorm 三页、Attention 六页、FFN RMSNorm 三页、SwiGLU 四页。24 层无解锁门槛，两个残差和原完整计算不变。模块摘要按钮仅移入标题行节省空间。

## 本轮新建教学

**KV Cache 四页：**

1. 为什么缓存 K/V：同一 RMSNorm 输入的 Q、K⁰、RoPE 后 K、直接投影 V；Q 不进入 KV Cache。
2. 数据组织：每层、Position、KV Head、特征维度和扁平索引；K/V 两个对应局部矩阵，点击单元格可追踪位置/维度。
3. 手动前缀回放：已有 `p` 个位置 + 新位置 K/V → `p+1` 个位置；位置条、前后按钮与真实数值同步，历史值不改动。
4. 读取：用当前真实 Prefill 的 Q 对缓存 K 做完整单头点积，读取实际 Attention Weight 与 V 的一个贡献，再与完整输出对应。Decode 只作后续复用说明，不执行新 Token。

实际实现为 `cache[layer][position].k/v`，每项保存 `kvHeads × headDim` 个 Float32 数。逻辑 K、V 张量每层各 `[T, kvHeads, headDim]`，不是 `[T, queryHeads, headDim]`。本模型实测 14Q / 2KV / 64 维，Q1–7 共享 KV1，Q8–14 共享 KV2；Query 输出并不因此相同。切换 KV Head 会同步到对应 Query 组，保持展示来源一致。

界面缓存值来自冻结的 Prefill 记录，而不是读取可能已被外部 Decode 增长的实时 Worker 缓存。数值测试对全部层、位置和 KV Head 与 `model.inspectCache` 逐分量核对，证明来源一致。前缀只读重建，不裁切 Worker 缓存；原始点积与单项贡献是基于已有真实记录的教学回算，完整输出和权重直接来自运行时。

**Prefill 完成两页：**第一页面核对全部 Prompt 位置、所有 Layer 输出和完整缓存状态；第二页并列对照学习追踪位置与真正的预测入口。实际交接固定为 `rows[T−1].layers[layers−1].output`，不随当前 Token 改变。这里不重复 Final RMSNorm / Logits / Sampling 教学。Worker 实际已计算并返回末位置 Logits；界面的步骤是查看记录的教学顺序，不是模型暂停执行的顺序。

## 上下文、返回与独立课程

主线仍为 `surface='inference'`、`inferencePhase='prefill'`。`prefillPilot` 保留 recordId、Position、Layer、Query Head、Key 和输出维度；`flowPages` 分别保存 Prompt、Embedding、Cache、完成页的本地页码、字符、RoPE pair 与向量选择，原 Layer 模块状态继续独立保存。

进入 Prefill 默认从完整 Tokenization 开始。上一步/下一步先手动推进当前课程，再进入下一流程环节；也可直接选择五步和任意 Layer，不要求逐一查看全部位置/层。侧栏模块在 Prefill 中调用同一组件并记住来源步骤，返回时还原流程位置和进度；展开页的“独立学习本模块”明确切换到原独立课程上下文。退出、重新进入 Prefill 继续原记录与查看状态。

没有新增自动播放、计时器、自动跳步、重复 Prefill 或隐式生成请求。

## 修改文件及职责

| 文件 | 本轮职责 |
| --- | --- |
| `app.js` | 五步各自课程页码、原输入课程原位渲染、异步 RoPE 读取、Cache 交互、来源步骤返回及独立入口 |
| `prefill-input.js`（新） | 原 Tokenization / Embedding 的薄数据适配、真实模板上下文及局部布局；不实现第二套课程 |
| `embedding-intro.js`、`embedding-continuation.js` | 只增加可选显示范围标签，默认课程/数据/计算不变 |
| `prefill-kv.js`（新） | 四页 Cache 教学、纯只读记录适配、GQA、矩阵和手动增长 |
| `prefill-completion.js`（新） | 完整处理/缓存核对、末位置输出交接两页 |
| `prefill-flow.js` | 五步外壳与新课接入，删除被替换的简化输入摘要和单页 Cache，保留辅助 Cache 摘要 |
| `prefill-layer.js` | 只把原摘要选择器移入摘要标题行，数值接口和 24 层结构保留 |
| `.github/workflows/pages.yml` | 发布资源包含 `prefill-flow.js` 和三个新模块，避免静态站缺少导入；未推送/部署 |
| `tests/prefill-complete.mjs`（新） | 真实 Cache、共享输入页面、增长/只读性、末位置交接及受保护源文件核对 |
| `tests/browser-prefill-complete.mjs`（新） | 全流程/原模块实机浏览器、数值、状态与严格布局检查及截图 |
| `tests/browser-prefill-flow.mjs` | 历史命令委托更完整的同一浏览器套件 |
| `tests/browser-tokenization.mjs` | 独立课程回归显式进入 Tokenization，适应已变更的主线默认首页 |
| `tests/computation-lessons.mjs` | 最小 DOM 测试补齐新导入；原断言保留 |
| `tests/prefill-attention.mjs` | 历史范围保护允许本轮两处 Embedding 范围标签适配，数学断言保留 |
| `tests/README.md`、相关交付目录 | 运行方法、当前/历史结果区分、实际截图和原始数据报告 |

模型权重、Runtime、Worker、Tokenizer、张量读取/矩阵计算引擎、原四类 Layer 课程、`style.css` 和 `page.html` 均未修改。原 `PREFILL_CSS` 未删除；本轮补回其在五步外壳中遗漏的加载，沿用原浅色矩阵和原教学紧凑布局。

## 实际验证与边界

本机使用真实权重、原 Worker、正常 HTTP 服务和 Chrome，无替代传输或模拟数值。当前执行结果详见 [regression-results.json](regression-results.json)，不是沿用上一轮的交付方记录。

- `prefill-complete.mjs`：202,752 个 Runtime Cache 分量完全一致，11,376 个显示源值，全部 Prompt 位置 × 四页共 132 个 Embedding 渲染，原六页 Tokenization；GQA、存储字节数和外部 Decode 后旧记录保持不变。见 [verification.json](verification.json)。
- `prefill-layer.mjs`：24 层、144 个真实上下文、518,688 个数值、138 组完整向量层间衔接。见 [layer-verification.json](layer-verification.json)。
- `prefill-attention.mjs`：252 个案例、16,282 个显示源、8,316 项完整 A×V，真实运行时输出一致。见 [attention-verification.json](attention-verification.json)。
- `browser-prefill-complete.mjs`：99 组布局、85 组原始数据检查以及 559 个输入/Cache/完成页数值。两种桌面尺寸的所有新课程、Layer 1/12/24 四模块全部分页、24 层直达、切换/返回/继续、GQA、首尾前缀、独立入口和固定最后位置交接；一次 Prefill，零 append。见 [browser-checks.json](browser-checks.json)。
- `computation-lessons.mjs`：116 个矩阵证明、124 个教学帧、832 个原计算场景、36 个学习视图、36 个工作台视图、180 个检查视图；生成/暂停/重置与溢出回归通过。
- 原输入数值测试：Embedding 的 3,584 个实际权重分量、完整输入矩阵的 29,568 个值、14,336 个真实 Q/K 旋转分量，以及真实 UTF-8/BPE/ID 规则均通过。
- 原独立课程浏览器：`browser-tokenization.mjs`、`browser-embedding-intro.mjs`、`browser-embedding-continuation.mjs` 均通过原桌面/移动端、真实值、选中状态与手动导航检查；`browser-attention-single-screen.mjs` 的六页/五尺寸、Mask/Softmax/Value、自由探索、隐藏播放阻断及实际生成回归通过。
- `worker-protocol.mjs` 与 `node build.mjs` 通过。`inference-journey.mjs`、`stage-navigation.mjs`、`workbench-shell.mjs` 是静态结构/发布清单检查，49 个发布模块完整；不把它们当成实机浏览器证据。

布局不是只检查 document：检查文字 Range、隐藏溢出祖先、公式/SVG、底栏与中央滚动边界。普通解释区没有内部纵向滚动；保留原 `.av-table-scroll` / `.matrix-scroll` 的必要局部矩阵查看能力。扩展 Chat Template/完整 IDs 的可选详情展开后允许阅读区域自然变长，不裁切内容；默认知识页在目标桌面尺寸一屏呈现。

本轮未开发完整 Decode，首 Token / Decode / 停止主线页面仍明确标注待接入。完整新 Prefill 的移动端未列入已通过的桌面验收；原独立课程移动端结果以实际回归命令为准。其他历史目录中的旧截图、文件模式传输说明不代表本轮环境或本轮结果。

## 实际截图索引

| 验收内容 | 1366×768 | 1440×900 |
| --- | --- | --- |
| 原 Tokenization 教学与真实模板 | 第 1 页（本地文件：`prompt-1-1366x768.png`）、Token ID（本地文件：`prompt-5-1366x768.png`） | 第 1 页（本地文件：`prompt-1-1440x900.png`） |
| 原 Embedding 查表 | 查表（本地文件：`embedding-1-1366x768.png`） | 查表（本地文件：`embedding-1-1440x900.png`） |
| 输入矩阵 / 真实 RoPE | 矩阵（本地文件：`embedding-2-1366x768.png`）、RoPE（本地文件：`embedding-4-1366x768.png`） | RoPE（本地文件：`embedding-4-1440x900.png`） |
| Transformer Layer 总览 | Layer 12（本地文件：`layer-12-1366x768.png`） | 总览（本地文件：`layers-1-1440x900.png`） |
| RMSNorm 展开 | 完整平方/RMS（本地文件：`layer-12-rms-2-1366x768.png`） | — |
| Attention 展开 | 匹配分数（本地文件：`layer-12-attention-2-1366x768.png`） | — |
| FFN RMSNorm 展开 | 残差输入归一化（本地文件：`layer-12-ffnRms-2-1366x768.png`） | — |
| SwiGLU 展开 | 双分支（本地文件：`layer-12-swiglu-2-1366x768.png`） | — |
| KV Cache 第一步 | K/V 来源（本地文件：`cache-1-1366x768.png`） | K/V 来源（本地文件：`cache-1-1440x900.png`） |
| Cache 存储 / 增长 / 读取 | 存储（本地文件：`cache-2-1366x768.png`）、增长（本地文件：`cache-3-1366x768.png`）、读取（本地文件：`cache-4-1366x768.png`） | 增长（本地文件：`cache-3-1440x900.png`） |
| 不同 Layer 的 Cache | Layer 12（本地文件：`cache-growth-l12-p1-1366x768.png`）、Layer 24（本地文件：`cache-growth-l24-p32-1366x768.png`） | — |
| Prefill 完成 | 完整状态（本地文件：`complete-1-1366x768.png`）、最后位置交接（本地文件：`complete-2-1366x768.png`） | 最后位置交接（本地文件：`complete-2-1440x900.png`） |

本轮验收截图保留在本地，不随最新代码版本提交；上述截图名称为本地文件索引。
