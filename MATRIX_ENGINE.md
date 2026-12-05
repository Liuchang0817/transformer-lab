# 第二轮：矩阵与张量可视化

沿用第一轮工作台。中央展示矩阵与向量，元素信息继续进入右侧上下文检查器，真实生成与底部教学控制保持独立。

## 使用方法

1. 载入模型后，进入 Q/K/V 阶段。选择 Q、K 或 V 分支，在输出 C 的 Canvas 或行列索引中选择元素。
2. A 的输入行与 B 的权重列同步高亮。局部窗口自动定位参与项；在下方 k 控件中指定任意乘加位置，查看输入值、权重、乘积、前缀累加、完整和、偏置及原始模型结果。
3. 概览代表整个矩阵。鼠标拖动可框选；点击“放大选择”查看区域真实值，“全范围”恢复。局部窗口可滚动和缩放；洋红描边表示选中元素/区域，黑色虚线框表示当前可见窗口；正负值采用蓝/橙分色，零值中性，Mask 使用灰底斜纹。颜色强度采用平方根增强，不改变真实数值。行列数字同时可直接输入；Canvas 支持方向键。
4. Attention 阶段可切换 Softmax、Q×Kᵀ、缩放、Mask 和转置。Query/Key 对应真实 Token，未来位置明确显示 −∞→指数 0→权重 0。切换 Head 会按实际 GQA 配置关联共享 K/V。
5. Aggregation 展示 Attention Weight × V = H；SwiGLU 展示 Gate/Up 投影、SiLU、逐元素乘法、Down 和残差。
6. 窄屏在中央横向滑动查看 A/B/C，纵向滚动查看局部值和乘加过程。顶部输出索引与“检查输出”提供直接定位入口。

## 组件和文件

| 文件 / 组件 | 责任 |
| --- | --- |
| `tensor-data.js` | 只读逻辑矩阵、行/列主序和 strides、切片、转置、逐元素运算、逐行 Softmax、完整概览聚合、GQA、记录适配及完整 dot trace |
| `tensor-inspection.js` | Worker 内读取实际权重，提供维度元数据、完整分块概览和有界切片；不执行 forward，不更改缓存 |
| `matrix-view.js` / `MatrixView` | 完整二维概览 Canvas、虚拟化局部数值 Canvas、索引、行/列选择、框选、缩放、滚动和选择状态 |
| `VectorView` | 同一只读数据协议上的一维全维度概览与局部维度窗口 |
| `AttentionHeatmap` | 复用 MatrixView，增加 Token 行列标签、真实概率配色和 Causal Mask 标记 |
| `matrix-workbench.js` / `MatrixMultiplication` | A×B=C 联动和完整乘加轨迹；处理偏置和存储转置 |
| `buildMatrixScene` | 将 Embedding、RMSNorm、Q/K/V、Attention、Aggregation、输出投影、Residual、SwiGLU、Final RMSNorm/LM Head 接到同一协议 |

组件对现有前向记录进行只读切片和数学解释；不会在视图中重新执行模型推理。局部激活通过 getter 或 subarray 引用，权重只传概览、切片或一条乘法所需的列。

## 真实数据接口

Worker `load` 除原有 `norms` 外返回 `tensorConfig`。维度来自当前已解包的实际矩阵、归一化向量、块数和 RoPE 表：width、vocab、heads、kvHeads、headDim、intermediate、layers 和各投影 Shape。新组件不根据模型名称猜测维度。

新增消息：

```js
{request, action: 'inspectTensor', ids: [{
  name: 'q_proj', layer: 0, transposed: true,
  mode: 'slice', row: 0, col: 17, rows: 896, cols: 1
}]}
// {request, tensor: {shape, storedShape, row, col, rows, cols,
// values: Float32Array, quantized: Int8Array, scales: Float32Array, bias, dtype}}
```

`name` 可为 embedding、q/k/v/o_proj、gate/up/down_proj。每个切片最多 65,536 项，索引、尺寸和名称均验证。返回数组是有界副本，无法通过 UI 写回模型。

概览请求使用 `mode:'overview'`，默认最多 96×128 个块。**每个原始元素都参与对应块的均值**，不是取几个采样点冒充完整矩阵；返回原始 min/max 和明确的聚合标签。Canvas 同时显示原始完整 Shape。权重概览在 Worker 有界缓存；前端缓存最多 16 个权重视图，每个视图最多 32 个 32×32 数据块及 8 条乘法列。

主线程请求队列串行关联 Worker 消息，防止矩阵检视和真实生成相互覆盖请求。选中、缩放或切换显示深度不触发 prefill/append，也不会重新下载模型。

## 数学约定与精度

- 行向量：`X[T,n] × Wᵀ[n,p] = C[T,p]`。原始权重以 `W[p,n]` 行主序存储，`B[k,j]` 对应 `W[j,k]`。非方阵 K/V 和 Down 同样遵守此映射。
- 显示的有效权重为 `Float32(INT8 × rowScale)`。右侧可分别看到存储整数、scale、存储坐标和反量化值。
- 局部乘法展示完整 n 项，前缀累加使用 Float64。推理内核采用四路整数权重乘加后再缩放，并写回 Float32，因此可有微小求和次序差。始终单列真实输出与差值，不将解释结果冒充推理输出。
- Attention 使用已记录的 Q/K/V 和运行时权重；缩放分数按 Float32 存储，Softmax 分母使用整条有效行，指数存储和最终概率按原运行时规则写入 Float32。未来权重为 0。
- GQA 映射为 `floor(queryHead / (heads / kvHeads))`，Q/K/V 的头宽均来自元数据。
- 残差和门控结果读取原始激活。SiLU 的中间值明确标为从真实 Gate 只读派生，不属于另一次模型推理。

## 验证与边界

### 本轮修改文件清单

- 新增：`tensor-data.js`、`tensor-inspection.js`、`matrix-view.js`、`matrix-workbench.js`、`MATRIX_ENGINE.md`、`tests/matrix-engine.mjs`、`tests/browser-matrix-engine.mjs`。
- 接入与样式：`app.js`、`qwen2-worker.js`、`style.css`、构建产物 `index.html`。
- 部署与说明：`.github/workflows/pages.yml`、`README.md`、`tests/README.md`。
- 扩展回归：`tests/computation-lessons.mjs`、`tests/worker-protocol.mjs`、`tests/browser-workbench.mjs`。
- `qwen2-runtime.js`、`engine.js`、Tokenizer 和模型缓存实现未修改。

### 执行结果

2026-12-05：矩阵基础测试、Worker 协议、数学实验、采样/Attention、缓存、工作台结构/部署检查及 6 项 Python 服务测试通过。真实权重回归通过 116 组矩阵核对与原有 832 个计算场景，Wq 全矩阵概览的本次 Node 实测约 11ms（仅此硬件和矩阵规模，不是通用性能承诺）。

Chrome 真实模型验收通过 Q/K/V、Attention、Aggregation、SwiGLU 四个场景，以及 Canvas 点选、矩形框选、区域缩放、完整表达式、k 切换、转置、残差、RMSNorm/RoPE、完整 Embedding 和 LM Head。1440/1024/390/360px 无页面横向溢出，检查器和主要控制可操作。该次测试审计了 94 条有界张量回复；纯检视未触发 prefill/append，之后真实生成仍可用，下一轮矩阵正确增长为 34×34，无浏览器脚本错误。

### 复现方法

`node tests/matrix-engine.mjs` 覆盖布局、切片、转置、加法、逐元素乘法、缩放、前缀累加、Mask/Softmax、GQA、完整概览和有界 DOM/远程读取。

`node tests/computation-lessons.mjs` 在原有 832 场景回归外核对 116 组真实矩阵来源和结果，包括第 1/24 层、GQA 分界头、Q/K/V、Attention、A×V、FFN、残差与 LM Head，并确认权重、激活和 KV 缓存未改变。

`node tests/browser-matrix-engine.mjs` 必须针对已启动的本地服务运行，可通过 `LAB_URL`、`CHROME_PATH`、`PLAYWRIGHT_MODULE` 和 `SCREENSHOT_DIR` 配置。实际操作四个验收场景、Canvas 选择/框选、缩放、Head/深度切换、向量、Embedding 和真实生成；审计每条权重回复的大小和是否错误触发推理。

本轮实现真实局部计算探索，没有实现对整张大型矩阵逐项动画播放。大矩阵的完整概览使用明确标注的块均值；任意原始元素通过索引和局部切片读取。GPU/WebGL 后端和复杂动画不属于本轮范围。
