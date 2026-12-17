# 推理主线与 Prefill · Transformer Layer

此目录保留导航分层重构时的记录。当前 Prefill 入口已发展为完整五步教学，Transformer Layer 是其中第三步；最新共享课程、KV Cache 与交接截图见 [完整 Prefill 教学](../prefill-complete/README.md)。

本轮把已有 Transformer Layer 放到独立的 Prefill 主线页面，保留原有浅色主题、24 层真实数据和四类原位教学。未更改模型、Tokenizer、Worker、矩阵计算或原课程内容。

## 导航与页面身份

- 一次完整的 LLM 推理：输入准备 → Prefill → 第一个回答 Token → Decode → 停止与完整回答。
- 独立计算学习：保留原有九个课程入口及 Attention 内的可选计算视图。
- 主线使用 `state.surface = 'inference'` 和字符串 `state.inferencePhase`，不借用 `state.stage = 4`。原数字阶段只服务独立课程和已有组件的数据适配。
- Prefill 的 DOM 页面身份是 `inference-prefill`；面包屑为“推理过程 › Prefill › Transformer Layer”；底部始终标记主线第 2/5 阶段。展开模块的局部页码放在上下文栏，不替代主线身份。
- Prefill 的下一步进入主线“第一个回答 Token”占位页。只有明确点击“独立学习”才进入已有 Final RMSNorm 等课程。

输入准备展示真实 Tokenizer、完整聊天模板和 Embedding Shape。本轮第 3、4、5 阶段仅建立明确标注“教学内容待接入”的主线页面，尚未把首 Token、Decode、停止循环融合进主线；原独立课程的对应功能仍然保留。导航点击不会生成 Token。

## Prefill 组织与复用

总览展示完整连续路径：Layer 输入 X → RMSNorm → Attention 输出 O → 残差 R=X+O → FFN RMSNorm → SwiGLU 输出 F → 残差 Y=R+F → Layer 输出 Y。

24 层均可直接选择；第一层上游是 Token Embedding，末层下游是 Final RMSNorm。选中模块只显示一份输入/输出、公式、作用与真实数值摘要；完整细节复用原 RMSNorm 三页、Attention 六页、FFN RMSNorm 三页、SwiGLU 四页。两个残差节点分别进入已有 Attention 第六页、SwiGLU 第四页。

当前输入、完整序列位置、Token ID、Query Head/GQA 映射与 Layer 保持在同一上下文栏。返回后保留 Token、Head、Key、维度和各模块页码；独立课程书签与主线查看状态分开保存。

## 数据来源

沿用原 `prefillRecord`、`getPrefillLayerContext`、`prefillAttentionRecord` 与张量只读接口，无第二套模型记录或教学示例。`rows[position].layers[layer]` 提供 input、rms1、mixed/projected、residual、rms2、gate/up/activated/compressed、output；各层 γ 来自 `norms.blocks[layer]`。配置来自实际模型：24 层、896 隐藏维、14 Query Heads、2 KV Heads、64 Head 维、4864 FFN 中间维。

向量局部明确注明省略；完整 A×V、RMS 与两次残差仍使用完整数据。这里只读查看已经完成的 Prefill，不表示模型逐算子暂停执行；没有把权重解释为自然语言思考。

## 修改文件职责

| 文件 | 职责 |
| --- | --- |
| `stage-navigation.js` | 直接构造主线/独立学习两个导航区域，保留原数字阶段映射 |
| `inference-journey.js`（新增） | 五阶段页面、真实输入准备、诚实占位、面包屑、主线进度与局部浅色样式 |
| `app.js` | 独立主线路由、模式切换与书签、主线底栏、手动翻页、原课程复用及异步更新隔离 |
| `prefill-attention.js` | 紧凑主线上下文，去掉旧嵌套导航样式，保留原 Attention 可视化和数据函数 |
| `prefill-layer.js` | 连续完整 Layer 路径、两个残差、单模块摘要、层间关系与展开页间距 |
| `.github/workflows/pages.yml` | 静态发布清单包含新页面模块；本轮未部署或推送 |
| `tests/inference-journey.mjs`、`tests/browser-inference-journey.mjs`（新增） | 路由身份、真实浏览器主线/课程切换、状态、占位与布局 |
| `tests/browser-prefill-layer.mjs`、`tests/browser-prefill-attention.mjs` | 原回归适配新入口/主线下一步，保留真实数据与布局断言 |
| `tests/computation-lessons.mjs` | 最小 DOM 模拟补齐新页面依赖，原独立课程回归明确使用 course 模式 |
| `tests/prefill-layer.mjs`、`tests/prefill-attention.mjs` | 报告输出位置与授权修改范围适配，数值核对保留 |
| `tests/README.md`、本目录 | 运行方法、实际截图、原始验证报告 |

`style.css`、`page.html` 和原四类课程源文件均保持不变。`node build.mjs` 正常生成页面，生成内容无变化。

## 实际验证

本机具有真实权重与 Chrome。下列数值/浏览器检查实际执行，不是仅静态检查：

- `prefill-layer.mjs`：全部 24 层，144 个真实上下文，518,688 个标量核对，138 组完整层间向量衔接；完整 RMS、独立 γ、GQA、A×V 和两次残差一致。只读前后哈希相同。见 [verification.json](verification.json)。
- `browser-prefill-layer.mjs`：78 个布局，108 组原始数据检查、10,779 个 Attention 详情值；所有 24 层可达，代表层 1/2/12/24 全部 16 页、1366×768 与 1440×900、切层/返回/继续及主线下一步。逐文字边界、隐藏溢出和中央滚动检查保留。见 [browser-checks.json](browser-checks.json)。
- `browser-inference-journey.mjs`：主线、侧栏、底栏、Layer 1/12/24 四模块、残差入口、独立 Attention 书签、主线占位及显式独立课程切换；只发生一次 Prefill，零追加。见 [journey-checks.json](journey-checks.json)。
- `computation-lessons.mjs`：116 个真实矩阵证明、124 个教学帧、832 个计算场景、36 个学习视图、36 个工作台视图和 180 个检查视图；原采样/生成/暂停/重置与数值溢出回归通过。
- `worker-protocol.mjs`：原 Worker 请求关联、Prefill/Decode/缓存读取与重置协议通过。
- `prefill-attention.mjs`：252 个真实 Token/Head/维度案例、16,282 个显示源值与 8,316 项完整 A×V，运行时输出精确一致；追加后原 Prefill 不变。见 [attention-verification.json](attention-verification.json)。
- `browser-prefill-attention.mjs`：21 组布局、4,095 个原始详情值、浅色主题与矩阵配色、外部 Decode/重置隔离、独立探索书签恢复。见 [attention-browser-regression.json](attention-browser-regression.json)。
- `browser-rmsnorm.mjs`：三页、12 张四尺寸截图、完整向量/γ/输出、Token/Layer/维度和回退。见 [rmsnorm-browser-regression.json](rmsnorm-browser-regression.json)。
- `browser-ffn-rmsnorm.mjs`：三页、24 组深层布局审计、真实残差输入和 FFN γ、独立课程状态与前后衔接。见 [ffn-rmsnorm-browser-regression.json](ffn-rmsnorm-browser-regression.json)。
- `browser-swiglu.mjs`：四页、四种尺寸、真实 Gate/Up 权重、逐元素 SiLU 配对、完整 Down 投影与独立课程进度。见 [swiglu-browser-regression.json](swiglu-browser-regression.json)。
- `browser-attention-single-screen.mjs`：原六页、五种尺寸、完整 Mask、Softmax 全分母、Value 汇总、真实源值、矩阵点击/键盘选择、自由探索、手动导航与实际生成回归通过。

静态结构检查：`inference-journey.mjs`、`stage-navigation.mjs`、`workbench-shell.mjs` 检查五个主线标识、旧九课程映射、未用字符串注入旧导航、无数字阶段伪装以及 45 个发布模块。浏览器和数值测试的最终执行清单另见 [regression-results.json](regression-results.json)。

## 实际截图

- 左侧导航（本地文件：`left-navigation-1366x768.png`）
- Prefill 总览 1366×768（本地文件：`prefill-overview-1366x768.png`）
- Layer 12 总览（本地文件：`layer-12-overview-1366x768.png`）
- Layer 12 展开 Attention（本地文件：`layer-12-attention-expanded-1366x768.png`）
- 返回 Prefill（本地文件：`layer-12-attention-returned-1366x768.png`）
- 底部主线导航（本地文件：`mainline-footer-1366x768.png`）
- 1440×900 总览（本地文件：`prefill-overview-1440x900.png`）

没有因缺少权重或浏览器而跳过上述检查。未宣称完成主线第 3–5 阶段，也未上线部署；移动端完整主线适配不属于本轮已验证的桌面范围。

本轮验收截图保留在本地，不随最新代码版本提交；上述截图名称为本地文件索引。
