# Attention 第 1 页：Q / K / V 局部重构

验收日期：2026-12-09。基线：`9d2f2f6`。本次仅调整 Attention「认识 Q、K、V」引导页；未改动 Attention 第 2–6 页的课程内容、其他 11 个阶段、推理内核、Tokenizer 和矩阵计算。

## 页面与数据

- 标题、固定输入「你叫什么名字」和真实 Qwen Token 序列置顶；当前 Token 紫色高亮，保留 Head 选择。
- 三个 MathML 公式展示真实投影关系，包含转置与偏置；公式下只保留一句解释。
- 同一归一化输入 X 从顶部向下分成三条静态投影路径；Q 紫色、K 蓝色、V 绿色，分别说明查询、匹配、内容用途。
- 数据直接读取既有 Worker 前向记录：`rms1.out`、`qRaw`、`kRaw`、`v`。Q⁰ / K⁰ 明确标记为 RoPE 前，V 不旋转；无新增推理或张量计算。
- 所选 Query Head 按模型的 GQA 配置映射共享 KV Head。每组只显示维度 0–4，数字保留 3 位有效数字，鼠标提示保留真实原值；浏览器测试逐项核对原始张量与显示舍入。
- 区分 X 的 896 维、完整 Q 投影的 896 维、完整 K/V 各 128 维，以及所选单头的 64 维。这些数字均从运行时与模型配置读取。
- 删除本页重复的局部数值检查；保留简洁总结与下一页问题，本页不展开点积或 Attention Score。
- 第 1 页隐藏额外的上下文、自由探索入口与真实生成区，底部仅保留上一步、下一步、进度。后续页面保持原有行为。
- 仅用户点击下一步进入第 2 页；Token、Head、Layer 切换保持当前页，无自动推进、播放或教学生成。

## 实际截图

以下截图来自本地 Chrome、项目真实 Qwen2.5-0.5B-Instruct 权重与真实 Tokenizer，不使用示意数值。

- [1440 × 900](qkv-1440x900.png)
- [1366 × 768](qkv-1366x768.png)
- [1024 × 768](qkv-1024x768.png)
- [390 × 844](qkv-390x844.png)
- [360 × 844](qkv-360x844.png)

三个桌面尺寸均完整单屏显示，公式、关系图、维度注释和总结无重叠。手机端保留可读字号，在中央内容区滚动；底部导航始终可见。布局测量记录见 [verification.json](verification.json)。

## 修改文件清单

| 文件 | 修改内容 |
| --- | --- |
| `attention-qkv.js` | 新增仅用于第 1 页的静态关系图与局部响应式样式 |
| `attention-lesson.js` | 第 1 页标题与原有 Token / Head 控件整合，读取真实投影前单头切片 |
| `attention-guided.js` | 加载第 1 页样式；本页公式下保留单句说明 |
| `attention-slides.js` | 第 1 页接入三分支关系图，以总结与过渡问题替换重复数值检查 |
| `attention-course.js` | 仅更新第 1 页说明，准确标记 RoPE 前的数据 |
| `.github/workflows/pages.yml` | 静态打包列表加入新模块，避免发布后缺失依赖；未执行发布 |
| `tests/browser-qkv-page.mjs` | 新增真实张量、Token / Head / Layer、尺寸、手动翻页与截图验收 |
| `tests/attention-slides.mjs` | 为第 1 页提供投影前测试记录；保留已有其他页面断言 |
| `tests/browser-attention-single-screen.mjs` | 更新第 1 页标题与 RoPE 前数据断言，保留六页回归 |
| `docs/attention-page1/` | 本说明、5 张实际截图、布局与验收 JSON |

## 测试结果

| 检查 | 结果 |
| --- | --- |
| `node tests/browser-qkv-page.mjs` | PASS；全部 4 个真实正文 Token × Query Heads 1/8/14，另一层数据、15 个真实分量、GQA 映射、5 个尺寸、静态等待、手动下一步与返回；无脚本错误 |
| `node tests/browser-attention-single-screen.mjs` | PASS；六页 × 五种尺寸、真实 Worker 数据、Mask / Softmax / 加权结果、无自动推进、完整自由探索、其他阶段播放恢复和真实生成 |
| `node tests/browser-attention-regression.mjs` | PASS；其他 11 阶段 100 个微步骤、前后与重播、暂停恢复、快速点击、上下文与深度切换、失败重试、窄屏、真实生成；无脚本错误 |
| `node tests/computation-lessons.mjs` | PASS；116 组真实矩阵核对、124 个教学画面、832 个真实权重计算场景；权重、缓存、激活与模型长度未被检视修改 |
| `node tests/attention-slides.mjs` | PASS；投影公式、偏置、前五分量、真实切片来源和已有算式 |
| `node tests/attention-labels.mjs` | PASS；完整投影 / 单头维度、GQA 切片、数值标签 |
| `node tests/attention-scope.mjs` | PASS；19 个原有核心 / 布局 / 课程文件与既有基线一致，其他 11 个课程未改 |
| `node tests/workbench-shell.mjs` | PASS；工作台、控制栏、DOM 依赖、原有视图、构建和部署清单 |
| `node tests/matrix-engine.mjs` | PASS；矩阵形状、切片、转置、数值运算、GQA、只读来源 |
| `node build.mjs` | PASS；生成页面无源码差异 |
| 部署依赖检查 | PASS；静态模块的本地导入全部包含在打包清单中 |
| Attention 第 2–6 页内容对比 | PASS；课程条目和全部理解题与修改前提交逐项相等 |
| `git diff --check` | PASS |

教学理解效果尚未进行真人学习测试；上述结果验证页面结构、数据正确性与交互行为。
