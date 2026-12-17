# 首 Token、Decode、停止与完整回答

## 实施前审查

| 环节 | 现有实现 / 数据 | 本轮编排 |
| --- | --- | --- |
| Prefill 输出 | `prefillRecord` 保存完整 IDs、所有位置/Layer、末位置 Logits、Cache 元数据 | 保持不可变，首 Token 固定取最后有效位置 |
| Final RMSNorm / LM Head | `final-logits-lesson.js` 三页，`scope='prediction'`；Runtime `logits(row)` 实际使用 Embedding 权重 | 原组件读取同次预测记录，保留权重来源验证与完整点积 |
| Probability / Sampling | 原四页；`rankedFor` 调用 `distribution`，`randomAt(seed,index)` 与 `choose` | 同一配置和 Logits，预览与确认分离；观察参数不改变正式选择 |
| 原生成器 | `emitToken()` 先选 Token，检查 EOS / END_OF_TEXT / MAX_NEW，非停止才 append | 保留原独立实现，主线在编排层分开确认和 Decode |
| Decode | Worker `append([id])` 只处理一个新位置，返回该位置 24 层、Logits、Cache | 保存真实前后记录，历史回放不请求 append |
| Layer 教学 | `getTransformerLayerContext` 已支持位置对齐的 Decode 记录 | 共用现有渲染/四个计算课程，不复制第二套 |
| Cache | Runtime 按层在位置上 `push({k,v})`，K 为 RoPE 后、V 为直接投影；GQA 14Q / 2KV | 共用四页 Cache 教学，显示旧前缀与新位置追加 |
| 自回归 / 停止 | 原四页与 `generationStop()` | 继续复用完整课程，加真实回答和轮次交接；停止 Token 不追加 |

主线与独立课程共享同一个真实 Worker 执行记录，保留各自查看上下文。待输入的选择不会冒充已完成检查点：原 Autoregressive 组件接收已完成轮次子集，执行入口另行明确标注。主线选中的待输入 Token 在独立生成中也只会追加一次，不再采样。无需加载第二份权重或改变 Worker 执行机制。

## 改动边界与复用

| 文件 | 改动 |
| --- | --- |
| `generation-flow.js` | 编排层保存真实采样记录；显式单 Token Decode；防重复执行；按轮次构造只读预测/Decode 记录 |
| `generation-lesson.js` | 浅色上下文栏、首 Token 结果、显式执行入口、真实 Cache 摘要、停止与回答/历史窗口；未复制任何计算课程 |
| `app.js` | 将原 Final 三页、Probability 四页、Autoregressive 四页接入五阶段主线；抽取共用 Layer 课程调用；保留每轮 Layer/Head/维度/课程页；原 `emitToken()` 函数体不变 |
| `prefill-layer.js` | 增加共用渲染入口，已有 Prefill 包装入口仍仅接受 Prefill；Decode 注明仅处理新位置；可注入当前轮 Cache 摘要 |
| `prefill-kv.js` | 原四页支持 Decode 数据适配；查询固定为新位置，历史 Key 可选；按真实位置追加，不修改 Cache 计算 |
| `prefill-completion.js` | 仅将“首 Token 待接入”的旧交接句更新为现已接入的手动流程，计算、向量、布局不变 |
| `inference-journey.js` | 撤下过时的三阶段占位文案；新阶段交给共享生成编排渲染 |
| `.github/workflows/pages.yml` | 静态资源清单加入两个新编排文件；本轮未推送、未部署 |

`final-logits-lesson.js`、`probability-lesson.js`、`autoregressive-lesson.js`、四个 Layer 原课程、Tokenization/Embedding、全局 `style.css`、引擎、Worker、Tokenizer、权重均未修改。桌面密度调整仅限新阶段的上下文重复部分和辅助间距；完整公式、选中乘积和真实向量继续由原组件展示。

## 真实执行顺序

1. **首 Token**：`prefillRecord` 最后有效位置 → 原 Final RMSNorm/LM Head 三页 → 原 Probability 四页。学习追踪位置仍可保留在正文，例如 24；实际预测始终用最后有效位置 32。
2. **确认选择**：同一完整 Logits、当前真实配置、`randomAt(seed,index)`、`rankedFor`、`choose` 保存一次结果，包括 ID、筛选前后概率、随机数、输入长度、当轮 Cache 与完整 Logits。此时不请求 Worker。
3. **停止判断**：立即调用原 `generationStop`。EOS、END_OF_TEXT 或 MAX_NEW 成立就结束，既不追加，也不执行下一轮。
4. **显式 Decode**：非停止选择进入待输入状态，只有点击“执行本轮 Decode”才请求 `append([chosen])`。验证返回仅一个位置，保存该位置真实 Embedding、24 层、下一轮 Logits 和前后 Cache 长度。
5. **只读教学**：Layer 总览与 RMSNorm/Attention/FFN RMSNorm/SwiGLU 全部共用原组件。历史 K/V 由同次运行的实际记录读取，Autoregressive 原课程还会调用原 Worker `inspectCache`。
6. **循环与回放**：手动查看下一轮分数与采样，再选择下一 Token；各轮进度和原 Prefill 快照独立保存。回放只切换记录，不请求 Prefill/append。

观察参数和重新抽样仍属于原 Probability 的教学模拟。出现模拟观察时，正式确认按钮会停用；恢复真实配置后才能确认，观察不会改变正式推理参数。

## 数据范围与数学关系

本机模型实际配置：24 层，隐藏维度 896，14 个 Query Heads、2 个 KV Heads，每头 64 维，FFN 中间维度 4864。维度均来自运行时配置，不使用参考图答案。

- 新 Token 的完整位置 = 当轮输入长度；第一个为 33，第二个为 34。
- 每层 K/V 各 `[T,2,64]`，实际结构为 `cache[layer][position].k/.v`。Query Heads 按模型 GQA 映射共享 K/V，输出仍独立。
- Cache 新增的是 RoPE 后的 K 和直接投影的 V。历史前缀保持不变，Decode 只处理一个新 Token。
- Layer 前半残差为输入加 Attention 输出投影，FFN RMSNorm 接收此残差；后半残差再加 Down 输出。
- LM Head 实际绑定 Embedding 权重，保留原来源验证：`Qwen2.logits(row): matvec(row.final.out, this.embedding)`。
- 原完整矩阵点积、Softmax 分母、采样分布均未改动；局部展示不会重新归一化。
- 教学翻页为已完成计算的只读查看，未将其描述为逐算子暂停执行。

## 测试类型与复现命令

实际模型运行与静态检查分开记录。使用仓库本地 Qwen INT8 分片及真实 Tokenizer，浏览器为本机无头 Chrome，服务 `python serve.py --port 8880`。

```text
node tests/inference-generation.mjs
node tests/browser-inference-generation.mjs
node tests/prefill-complete.mjs
node tests/browser-prefill-complete.mjs
node tests/prefill-layer.mjs
node tests/final-logits-lesson.mjs
node tests/probability-lesson.mjs
node tests/autoregressive-lesson.mjs
node tests/computation-lessons.mjs
node tests/worker-protocol.mjs
node tests/stage-navigation.mjs
node tests/attention-slides.mjs
node tests/inference-journey.mjs
node build.mjs
python -m unittest discover -s tests -p test_serve.py -v
```

### 本轮真实数值测试

见 [verification.json](verification.json)：18 次真实选择、17 次只处理一个 Token 的 Decode，最后为 EOS。回答正文：

> 我是来自阿里云的超大规模语言模型，我叫通义千问。

这是本机默认配置的实际运行结果，页面没有预设这段回答。17 次 Decode 的 2,582,912 项完整词表 Logits 与另一独立 Runtime 的原顺序运行精确一致；731,136 个 Layer/残差分量、13,824 个 Cache 分量、1,584 个 Cache 页面数值通过核对。原 Prefill 记录的 SHA-256 在生成前后保持一致。停止后 Cache 长度为 50；第 18 个 EOS 不进入输入。

### 停止分支测试

自然运行实际遇到 EOS。另用明确标为测试条件的输入分数构造 EOS、END_OF_TEXT、MAX_NEW 和普通句号四个分支：前三者 append 次数为 0，普通句号为 1。它们只在测试文件中使用，不进入产品页面，不冒充模型自然生成结果。原未改动 `emitToken()` 的同类测试也通过，见 [autoregressive-regression.json](autoregressive-regression.json)。

### 原有计算回归

| 实际运行项目 | 结果 |
| --- | --- |
| 原 Prefill 全五步浏览器 | 99 组布局、85 组数值源、559 项输入/缓存/交接分量；一次 Prefill，零 append |
| 原 Prefill 数值 | 202,752 个 Cache 分量、11,376 个页面源、132 个 Embedding 页面组合 |
| 原 Layer 通用接口 | 24 层、144 个真实上下文、518,688 个分量、138 个完整层间向量衔接 |
| 原 Final RMSNorm / LM Head | 29,568 个归一化分量、151,936 个完整 896 维点积，最大差值 0；2,400 个页面源 |
| 原 Probability | 758,325 项完整词表温度概率，23 组筛选/归一化/区间检查，363 个页面源 |
| 原 Autoregressive | 18 次真实选择至 EOS，27,648 个 K/V 分量、112 个页面源；原生成函数不变 |
| 原综合计算与交互 | 116 项矩阵证明、124 个教学帧、832 个真实权重场景；生成/回放/参数隔离通过 |
| 服务单元测试 | 6 项通过 |

独立执行报告分别为本目录 `*-regression.json`。完整 Prefill 浏览器报告见 [prefill-browser-regression.json](prefill-browser-regression.json)；本机附带截图另存于 `_site/generation-regression/prefill/`，不会重复提交之前已有的 Prefill 截图。新主线浏览器报告及实际截图保存在本目录。

### 静态检查

新旧路由仍是五个字符串阶段；独立课程仍使用原 0–11 计算索引。Worker 协议、九项课程导航及六页 Attention 接口检查通过。JavaScript 语法、`git diff --check` 和页面构建通过；这些静态检查不作为真实推理测试的替代。

## 限制与未验证范围

- 本轮针对固定问题与本机 Qwen2.5-0.5B-Instruct INT8 实际配置；没有扩展模型或改换推理引擎。
- 桌面重点检查 1366×768 与 1440×900。没有新增移动端完整回归或不同浏览器压力测试。
- 自然运行达到 EOS；END_OF_TEXT/MAX_NEW 使用独立测试条件验证，不声称模型在自然运行中也生成了这些分支。
- Cache 字节数为 K/V 数据有效载荷，不含 JavaScript 对象开销。历史回放读取已存记录，不回滚当前 Worker Cache。
- 全部运行是本机交付方实测，用户验收尚未进行。本轮不包含 GitHub 推送或线上部署。

## 本轮浏览器实测与截图

见 [browser-checks.json](browser-checks.json)：106 组布局、74 组 Layer 页面真实数值源、334 个 Final/LM Head 页面分量、342 个 KV 页面分量。所有可见正文、公式、SVG、底部操作与滚动/裁切边界通过；原有矩阵局部视口保留必要滚动。未发现页面脚本错误。

真实 Worker 请求记录为一次 Prefill、17 次单 Token append，EOS 没有 append；教学翻页、选层、返回与回放均无额外前向。另开全新会话测试“主线选中 → 独立 Autoregressive 执行”：第一次只追加已保存的 ID 104198，第二次按原生成器继续；两次请求后实际缓存为 35，processed=1。独立课程的 Layer 24 / KV2 / Position 0 真实切片在两种桌面尺寸下核对通过。

| 要求画面 | 实际截图 |
| --- | --- |
| Final RMSNorm | 1366（本地文件：`first-1-1366x768.png`） · 1440（本地文件：`first-1-1440x900.png`） |
| LM Head 矩阵与完整点积 | 1366（本地文件：`first-2-1366x768.png`） · 1440（本地文件：`first-2-1440x900.png`） |
| Logits | 1366（本地文件：`first-3-1366x768.png`） · 1440（本地文件：`first-3-1440x900.png`） |
| Softmax | 1366（本地文件：`first-4-1366x768.png`） · 1440（本地文件：`first-4-1440x900.png`） |
| Temperature | 1366（本地文件：`first-5-1366x768.png`） · 1440（本地文件：`first-5-1440x900.png`） |
| Top-k / Top-p | 1366（本地文件：`first-6-1366x768.png`） · 1440（本地文件：`first-6-1440x900.png`） |
| Sampling | 1366（本地文件：`first-7-1366x768.png`） · 1440（本地文件：`first-7-1440x900.png`） |
| 第一个实际回答 Token | 实际选择（本地文件：`first-actual-token-1366x768.png`） |
| Decode 执行前 | 待输入状态（本地文件：`decode-pending-1366x768.png`） |
| 新 Token ID / 真实 Embedding | 输入与查表（本地文件：`decode-new-token-1366x768.png`） |
| Decode Layer 总览 | Layer 12（本地文件：`decode-layer-12-1366x768.png`） |
| Decode Attention 展开 | 六步中的 A×V（本地文件：`decode-layer-12-attention-5-1366x768.png`） |
| 历史 KV 读取 | 读取真实缓存（本地文件：`decode-cache-4-1366x768.png`） |
| 新 KV 追加 | 33→34（本地文件：`decode-cache-3-1366x768.png`） |
| 下一轮 Logits | 原 LM Head（本地文件：`decode-logits-2-1366x768.png`） |
| 真实 EOS / 完整回答 | 1366×768（本地文件：`complete-answer-1366x768.png`） · 1440×900（本地文件：`complete-answer-1440x900.png`） |
| 原自回归完整循环 | 复用四页中的最后一页（本地文件：`shared-autoregressive-4-1440x900.png`） |
| 独立课程原 Cache 检视 | Layer 24 / KV2（本地文件：`independent-shared-autoregressive-3-1366x768.png`） |

本目录还包含 Layer 12 的所有原计算课程截图及完整首 Token / KV / Logits / 概率两种桌面尺寸截图。完整 Prompt 使用可选展开入口；未展开内容不计为可见内容。主教学内容没有通过隐藏溢出满足单屏。

## 测试文件变更

- 新增 `tests/inference-generation.mjs`、`tests/browser-inference-generation.mjs`。
- `tests/browser-prefill-complete.mjs` 仅将旧“首 Token 占位”断言替换为实际七页入口断言，其余 99 项基线检查保留。
- `tests/inference-journey.mjs` 更新已接入阶段的路由契约；`tests/browser-inference-journey.mjs` 委托两套完整课程套件，避免重复维护旧占位页面测试。
- `tests/computation-lessons.mjs` 为现有 VM 测试环境接入新增编排模块，其原计算与交互断言保留。
- `tests/prefill-complete.mjs` 增加报告输出路径参数，避免覆盖已验收历史文档。
- `tests/README.md` 记录当前命令及历史入口的衔接。

Decode 输入页只将原组件末尾的下一步提示改为当前 Layer/KV 交接，保留全部查表与向量内容；更新后的真实截图及单独浏览器检查见 `context-caption-check.json`。

未发现本轮桌面/真实数据检查中的未解决问题；上述移动端、多浏览器和压力测试边界仍未验证。

本轮验收截图保留在本地，不随最新代码版本提交；上述截图名称为本地文件索引。
