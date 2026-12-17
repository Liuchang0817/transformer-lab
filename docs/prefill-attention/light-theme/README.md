# Prefill 第一层 Attention：恢复原浅色视觉

本轮只恢复视觉，不重新设计页面。进入试点、展开六步、返回主画面和退出后均使用原工作台配色。

## 文件与修改

| 文件 | 本轮修改 |
| --- | --- |
| `prefill-attention.js` | 只修改 `PREFILL_CSS`。移除深色全局变量、页头、模型状态、侧栏、底栏、检查器及六步组件配色覆盖；主画面改用原 `--ink / --muted / --line / --paper / --violet / --violet-dark / --violet-soft`。保留必要布局；浅紫底的小字和未来零值使用原深色文字，避免低对比。 |
| `matrix-view.js` | 删除 Prefill 标记触发深色画布的判断、配色分支和深色位图缓存标记。恢复与试点前 `748ac18` 完全相同的浅色渲染器；正负色、零值、Mask 斜纹、选中框、行列高亮及放大窗口沿用原实现。 |
| `tests/browser-prefill-attention.mjs` | 在原功能回归中增加工作台配色一致性、文字对比度和真实矩阵画布像素对照；验证选择、方向键、局部放大、2× 缩放和全范围恢复。新截图写入本目录，原黑底截图保留作对照。 |
| `docs/prefill-attention/README.md` | 更新当前视觉状态和最新检查入口，注明旧截图属于首轮黑底版本。 |
| 本目录 | 浅色实际截图、布局/配色/状态检查、真实数值核对及修改范围核对。 |

`style.css` 和 `app.js` 未修改。原 Attention 组件、六步教学内容、Tokenizer、Worker、推理/张量计算和 Prefill 数据接口均未修改。

## 移除的深色覆盖

- `body:has(#lab[data-prefill-pilot=true])` 对全局颜色变量的重定义，以及页头、模型状态的深色背景和浅色文字。
- Prefill 模式下侧栏、中央工作区、底栏、按钮和检查器的黑底配色。
- 对 `.attention-lesson / .attention-guide / .guide-rule / .guide-formula / .guide-result` 及 QKV、Score、Softmax、A×V、多头组件的大范围深色覆盖。组件恢复自身原有浅色背景和语义色。
- 矩阵 `draw()` 内的 Prefill 深色判断、`shade` 分支、`bitmapDark` 缓存条件。

权重行仍按真实数值显示原紫色的浅色强度，未来位置明确标记；未调整权重或重新归一化。主按钮白字配原紫色背景，选中项使用原浅紫色底与深紫色文字。

## 保留的布局与功能

原 `PREFILL_CSS` 未删除。与版本 `2e64c25` 比较，**317 项已有布局声明**保持不变，包含三栏画布、向量/权重行/乘积表、上下文和底栏排列、公式字号、间距、滚动策略、六步密度与响应式规则。核对见 [scope-checks.json](scope-checks.json)。

CSS 之前的 Prefill 数据适配与 HTML 渲染代码逐字未变。进入/退出和原位展开机制、Token/位置/Head/Key/维度/页码状态、真实完整 A×V 求和、已有手动翻页和返回逻辑均保留。

## 实际验证

- **布局：** 1366×768、1440×900，主画面加六步共 14 个状态，主阅读区纵向滚动范围均为 0；文字、公式、矩阵没有裁切或区域重叠，底栏可见。另查 1024×768 的 7 个状态，沿用原先单个外层阅读区域滚动策略。
- **视觉：** 普通课程进入前、试点主画面、六步、返回、退出后，原全局变量和工作台页头/状态/侧栏/底栏配色相同。试点的非画布、非 MathML 可见文字对比度检查无不合格项；公式及矩阵通过实际截图复查。
- **矩阵：** 用真实 Q、Masked Score、Attention Weight 三种张量，对比普通/Prefill 标记下的概览和局部画布；初始及放大后的像素完全一致。方向键选中 [2,4]、8×8 局部窗口、2× 缩放和恢复全范围均通过。
- **真实数据：** 252 组 Token/Head/维度、16,282 个显示值、8,316 项完整 A×V 乘积，与真实运行时一致；Float32 输出精确相等。原记录指纹不变。
- **浏览器功能：** 4,095 个六步真实数值核对通过；Token、Head、Key、维度、上/下页、原位展开、收起和续看正常。查看不会新增推理；外部 Decode 后仍读取原 Prefill，显式重置才创建新记录。退出后原课程 Layer/Token/Head/自由探索状态恢复。
- **原有测试：** 构建、工作台、导航、Worker 协议通过；116 个真实矩阵证明、124 个教学帧、832 个真实权重计算场景及学习/工作台/检查器回归通过；6 项本地服务测试通过。原 Attention 六页浏览器回归亦通过，覆盖 Mask 点击/方向键、Softmax、A×V、五种尺寸、自由探索、上一步及真实生成。

运行命令：

```text
node build.mjs
node tests/prefill-attention.mjs
node tests/browser-prefill-attention.mjs
node tests/computation-lessons.mjs
node tests/browser-attention-single-screen.mjs
node tests/workbench-shell.mjs
node tests/stage-navigation.mjs
node tests/worker-protocol.mjs
python -m unittest discover -s tests -p test_serve.py -v
```

检查记录：[布局/主题/状态](layout-checks.json)、[真实数据](verification.json)、[修改范围](scope-checks.json)。

## 实际截图与黑底对照

| 画面 | 浅色 1366×768 | 浅色 1440×900 | 首轮黑底 1366×768 |
| --- | --- | --- | --- |
| 主画面 | 查看（本地文件：`overview-1366x768.png`） | 查看（本地文件：`overview-1440x900.png`） | 对照（本地文件：`../overview-1366x768.png`） |
| Q/K/V | 查看（本地文件：`step-1-1366x768.png`） | 查看（本地文件：`step-1-1440x900.png`） | 对照（本地文件：`../step-1-1366x768.png`） |
| 匹配分数 | 查看（本地文件：`step-2-1366x768.png`） | 查看（本地文件：`step-2-1440x900.png`） | 对照（本地文件：`../step-2-1366x768.png`） |
| Causal Mask | 查看（本地文件：`step-3-1366x768.png`） | 查看（本地文件：`step-3-1440x900.png`） | 对照（本地文件：`../step-3-1366x768.png`） |
| Softmax | 查看（本地文件：`step-4-1366x768.png`） | 查看（本地文件：`step-4-1440x900.png`） | 对照（本地文件：`../step-4-1366x768.png`） |
| Attention × Value | 查看（本地文件：`step-5-1366x768.png`） | 查看（本地文件：`step-5-1440x900.png`） | 对照（本地文件：`../step-5-1366x768.png`） |
| 多头融合与残差 | 查看（本地文件：`step-6-1366x768.png`） | 查看（本地文件：`step-6-1440x900.png`） | 对照（本地文件：`../step-6-1366x768.png`） |

普通课程：进入前（本地文件：`ordinary-before-1366x768.png`）、退出后（本地文件：`ordinary-after-1024x768.png`）。截图来自真实本地模型和页面。

## 边界与尚未处理

- 本轮没有遗留的试点深色覆盖或已知功能故障，未扩展其他教学模块。
- 普通 Tokenization 原页面中 11 个灰色辅助标签低于 4.5:1 的严格文字对比标准；进入前和退出后的结果一致，记录在主题检查中。本轮按限定范围保留原页面，未顺带调整该模块。
- 1024×768 保留原有外层阅读滚动；本轮单屏验收以要求的两种桌面尺寸为准。没有扩大移动端验收范围。
- 仅本地提交，不推送、不发布线上版本。

本轮验收截图保留在本地，不随最新代码版本提交；上述截图名称为本地文件索引。
