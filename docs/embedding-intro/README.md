# Embedding & Position 第 1 页

本次仅重构 **Token ID 如何变成向量**。中央课件展示 Token ID → Embedding 矩阵对应行 → 真实向量，保留原工作台导航和上下文入口。没有提前讲解 RoPE、绝对位置向量相加或多 Token 矩阵构造。

## 实际页面

- [1366×768](embedding-intro-1366x768.png)
- [1440×900](embedding-intro-1440x900.png)
- [1024×768](embedding-intro-1024x768.png)

三种桌面尺寸均通过几何检查：标题、公式、查表链路、五个向量分量、解释、概念对照及底部导航同时可见；中央区域无纵向或横向溢出，五个分量无截断。390×844 下允许中央内容局部滚动，底部导航可见。

公式为 `eᵢ = E[tᵢ]`。Token ID 决定词表行，Position 表示当前序列位置，Embedding 是查表得到的实数向量。默认首个正文 Token 为「你」，切换 Token 后左侧映射、中央整行高亮和右侧向量同步更新，进度保留 1/4。

## 真实数据核对

继续使用当前项目真实 Qwen2.5 Tokenizer、模型配置和前向记录。显示向量来自 `rows[token.position].token`，这正是运行时按 ID 读取 Embedding 权重所得的 Float32 向量。

测试额外独立核对：

1. 模型的真实 INT8 权重与逐行 scale：`Float32(weight[id,d] × scale[id])`。
2. 原有 `inspectEmbedding(id)` 返回的完整向量。
3. 原有 `inspectTensor` 对 Embedding 指定行前五个分量的有界切片。

四组向量全部 3584 个分量一致，页面显示的 20 个原始分量逐项一致。UI 显示值经过四舍五入，悬停可查看完整原值；DOM 数据属性保存真实 Float32 值，没有手写数值。

| Token | 真实 Token ID | 完整输入 Position | 查表行索引 |
| --- | --- | --- | --- |
| 你 | 56568 | 24 | 56568 |
| 叫 | 99882 | 25 | 99882 |
| 什么 | 99245 | 26 | 99245 |
| 名字 | 101419 | 27 | 101419 |

当前正文是 4 个 Token，完整聊天模板上下文是 33 个 Token，两者在页首明确区分。以上 ID、Position 及矩阵维度都由真实数据读取，产品代码不硬编码。

当前 Embedding 存储 Shape 为 **151936 × 896**，从实际模型配置读取。这个存储矩阵包含词表填充行，不能将其行数直接当作 Tokenizer 的有效条目数。项目 Tokenizer 包含 151643 个基础 BPE 条目和 22 个附加 Token。页面只展示矩阵结构、高亮行的前五个特征色块和查得向量的前五个数，其他行明确标记“未展开”，没有生成伪造矩阵数值。

「你」的前五个真实原值为：

```text
[0.013660340569913387, -0.03630774840712547, 0.020490512251853943,
 0.001078448025509715, -0.006830170284956694]
```

其他 Token 的原值见 [verification.json](verification.json)。

## 后续页面的范围

原运行时把查表拆为内部步骤 1、2、3，之后还有三个视图。新首页将前三个查表环节合并为一个教学页面；下一步继续运行原内部步骤 4，后续依次运行原步骤 5、6，显示进度映射为 2/4、3/4、4/4。上一步可从原步骤 4 返回新首页。

后三个视图继续使用未改动的 `matrix-workbench.js`、`matrix-lesson.js` 和 `lesson-curriculum.js`；未重新实现或重写它们的内容、动画、计算与数据访问。Tokenization、Attention、FFN、其他阶段及基础工作台文件未改动。

## 测试结果

- `tests/embedding-intro.mjs`：4 个真实 ID/行/Position，3584 个完整向量分量和 20 个页面原值一致，Shape 与完整上下文长度正确，模型权重未被改写。
- `tests/browser-embedding-intro.mjs`：四个 Token 在三个桌面尺寸和移动端同步更新；无初始动画、隐藏播放入口也不能推进；进度保持 1/4；下一步进入原后续视图，回退保留 Token；从历史回放或其他词表行查看状态返回后，仍按当前 Token 正确续接。原最后三个视图继续工作，无重复 Prefill/Append 或浏览器错误。
- `tests/embedding-intro-scope.mjs`：25 个模型、Tokenizer、矩阵、课程、Tokenization、Attention、导航及基础布局源文件与 `20c043d` 基线一致；原尾部三个 Embedding 计划完全一致。
- `tests/computation-lessons.mjs`：116 组真实矩阵证明、124 个教学画面、832 个真实权重场景及原检查器/采样/缓存/生成回归通过。
- `tests/browser-attention-regression.mjs`：91 个原微步骤（含未改动的三个后续 Embedding 视图）、前后/重播、暂停续播、快速点击、失败重试、移动端、真实生成及 K/V 回放通过，无浏览器脚本错误。
- `tests/browser-attention-single-screen.mjs` 与 `tests/browser-tokenization.mjs`：Attention 六页/五种尺寸/自由探索与 Tokenization 六页/四种尺寸及全部真实数据交互通过；仅适配进入新手动首页的预期。
- 原工作台结构、部署文件清单、教学动画控制、数值覆盖层、导航映射与构建检查通过。

运行浏览器测试前启动 `python serve.py --port 8880`。范围测试需要原 Git 基线；真实权重测试需要项目已有的 `qwen2.5/q8-v1` 模型文件。

## 修改文件

- `embedding-intro.js`：独立的第 1 页课件、真实记录读取及仅在首屏生效的样式。
- `app.js`：仅加入首屏入口、Token 同步选择、手动翻页、与原后三个内部步骤的衔接和显示进度。
- `.github/workflows/pages.yml`：静态发布文件清单增加首屏模块，未发布或推送。
- `tests/embedding-intro.mjs`、`tests/browser-embedding-intro.mjs`、`tests/embedding-intro-scope.mjs`：数据、交互、布局与范围检查。
- `tests/computation-lessons.mjs`、`tests/browser-attention-regression.mjs`、`tests/browser-attention-single-screen.mjs`、`tests/browser-tokenization.mjs`：适配新的手动首屏及原后续步骤入口；原数学和数据断言保留。
- `tests/README.md`：当前验证入口。
- 本目录：实际截图、真实数据核对结果和交付说明，没有新增独立验收页面。
