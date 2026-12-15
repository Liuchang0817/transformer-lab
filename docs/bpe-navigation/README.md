# BPE 概览与教学导航衔接

本次只调整 Tokenization 第 3 页和课程导航/衔接。其余五页的正文渲染在三个选中 Token 下与 `0ef0ada` 基线完全一致；Attention 六页、模型、Tokenizer、Worker、矩阵计算及基础工作台布局源文件未修改。

## BPE 第 3 页

标题：**Tokenization · 3/6 · BPE 如何将字节组织成 Token？**

页面展示 UTF-8 字节 → BPE 分词器 → 真实 Token 序列，并用一句话解释：“BPE 根据预先学习的合并规则，将字节序列组织成词表中的 Token。”

当前正文「你叫什么名字」的真实结果是 `你 / 叫 / 什么 / 名字`，共 4 个 Token。点击任意 Token 可查看对应文本片段。字符、完整词语、子词/片段的三个小例子明确标注为形式示意，不作为本句的额外输出。

默认课堂不再展示候选规则、rank、合并前后字节块或逐次合并控制。下一步直接进入第 4 页，上一步直接返回第 2 页；所有页面继续由用户手动推进。`inspect()` 及底层真实合并记录保留，数据验证仍核对 18 个字节和全部 14 条实际合并记录。

实际截图：[1366×768](bpe-1366x768.png)、[1440×900](bpe-1440x900.png)、[1024×768](bpe-1024x768.png)。三个桌面尺寸的三个主要教学区域均同屏可见。

## 导航映射与回退

| 显示编号 | 教学模块 | 保留的内部 stage |
| --- | --- | --- |
| 01 | Tokenization | 0 |
| 02 | Embedding & Position | 1 |
| 03 | RMSNorm | 2 |
| 04 | Attention | 4（原 3 / 5 / 6 计算视图属于同组） |
| 05 | FFN RMSNorm | 7 |
| 06 | SwiGLU FFN | 8 |
| 07 | Final RMSNorm & Logits | 9 |
| 08 | Probability & Sampling | 10 |
| 09 | Autoregressive Generation | 11 |

侧栏、阶段标题的编号和底部阶段计数共用这份显示映射。没有重排模型阶段注册、张量索引或 Worker 路由。

Attention 下展开六页：认识 Q/K/V、计算匹配分数、Causal Mask、Softmax、Attention × Value、多头拼接与残差。已访问的页面可以点击返回；未来页面由下一步解锁，防止跳过主教学流程。完成课程后保留完成标记。

原 Q/K/V、聚合、输出投影与残差的独立计算视图保留在 Attention 组内的“可选计算视图”入口中，明确注明这些计算已经包含在课程中，不再作为被跳过的独立编号阶段。Attention 原有自由探索功能也保留。

原 RMSNorm 完成后进入 Attention；Attention 第 6 页完成后进入显示编号 05 的原 FFN RMSNorm。FFN 入口的上一步返回最后访问的 Attention 页面；重新点击 Attention 也恢复该页面。Layer、Token、Head 和已解锁进度保留。Layer 切换不将 Attention 强行重置到第 1 页。

实际截图：[Attention 六页导航](navigation-attention-1440x900.png)、[进入 FFN 后的导航](navigation-ffn-1440x900.png)。

## 数据与测试结果

真实数据继续来自项目的 Qwen2.5 Tokenizer。`encode()`、`inspect()`、真实词表和合并规则均未改动；正文 ID 为 `[56568, 99882, 99245, 101419]`，不是界面硬编码。详细来源、字节、合并记录、ID 与模板位置见 [原始数据核对 JSON](../tokenization/verification.json)。

以下检查均通过：

- `tests/tokenization-lesson.mjs`：真实 UTF-8、14 条合并记录/优先级、最终词表 ID、模板位置、只读性，以及简化 BPE 页面中的真实结果和示意标识。
- `tests/browser-tokenization.mjs`：六页独立切换、BPE 单击进入第 4 页及回退、点击 Token、ID 双向选择、跨页状态；1366×768、1440×900、1024×768、390×844；没有自动播放或教学生成。
- `tests/stage-navigation.mjs`：9 个显示编号映射到原 12 个内部阶段；六页课程与原可选计算入口保留。
- `tests/browser-stage-navigation.mjs`：RMSNorm → Attention → FFN、六页解锁与回访、FFN 返回第 6 页/最后访问页、Layer/Token/Head 保留、真实输出值返回前后完全一致、原计算视图入口、桌面与移动布局。整条路径只发生初始的 1 次 Prefill，没有重复 Prefill 或 Append。
- `tests/bpe-navigation-scope.mjs`：其他五页在三个选择状态下的正文 HTML 完全一致；21 个模型、Tokenizer、Attention、课程及基础布局文件保持不变（规范化 Windows 换行后核对）。
- `tests/browser-attention-single-screen.mjs`：Attention 六页和五种尺寸、真实矩阵数值、手动前后、无自动推进、自由探索、FFN 跳转及真实生成回归通过。
- `tests/browser-attention-regression.mjs`：其他原计算阶段的 94 个微步骤、前后/重播、暂停续播、快速点击、读取失败与重试、移动端、真实生成和 K/V 回放通过，无浏览器脚本错误。
- `tests/computation-lessons.mjs`：116 组真实矩阵证明、124 个教学画面和 832 个真实权重场景通过，模型、权重、缓存与激活未被改写。
- 工作台结构、部署文件清单、动画控制、数值覆盖层、Attention 标签、构建及差异格式检查通过。

启动 `python serve.py --port 8880` 后可运行上述浏览器测试。截图默认输出到本目录；可用 `NAVIGATION_SCREENSHOT_DIR` 指定其他目录。其他阶段的历史浏览器脚本只适配新的导航映射与入口，原数学和数据断言保留。

## 修改文件

- `tokenization-lesson.js`：仅替换第 3 页内容、文案及该页样式，移除默认合并细节展示；保留真实数据读取。
- `stage-navigation.js`：显示层映射、Attention 六页子导航和原计算视图入口。
- `app.js`：导航显示与已访问进度、BPE 直接前后切页、RMSNorm/Attention/FFN 衔接与回退、必要状态保留。
- `.github/workflows/pages.yml`：发布文件清单增加导航模块；未发布或推送。
- `tests/stage-navigation.mjs`、`tests/browser-stage-navigation.mjs`、`tests/bpe-navigation-scope.mjs`：新增本次导航和范围检查。
- `tests/tokenization-lesson.mjs`、`tests/browser-tokenization.mjs`、`tests/computation-lessons.mjs`、`tests/browser-attention-single-screen.mjs`、`tests/browser-attention-regression.mjs`：适配简化 BPE、导航分组和 Attention 页面恢复的预期，保留原数据核对。
- `tests/README.md`、`docs/tokenization/README.md`：更新第 3 页与测试入口说明。
- 本目录：本次实际截图与交付说明，没有增加独立验收页面。
