# Prefill 推理流程整合验收

此目录保存上一轮五步外壳的交付记录。Prompt/Embedding 已进一步接入完整共享课程，KV Cache 已扩展为四页，完成交接为两页；最新实现、截图和实际测试见 [完整 Prefill 教学](../prefill-complete/README.md)。下列结果属于上一轮记录。

本轮沿用原有浅色主题与横向层内计算路径，将已有模块放入同一次完整 Prompt 的学习流程。参考图只用于理解流程和关联关系，页面沿用项目现有组件与样式。

## 页面行为

- 五个可切换的步骤：接收 Prompt → Embedding → Transformer Layer → 构建 KV Cache → 完成 Prefill。底部前后按钮也沿这五步推进；顶部、底部仍保留完整推理主线。
- 完整 Prompt 包含聊天模板与全部位置，点击 Token 或选择 Position 后，Embedding、Layer、Cache 共用该位置；当前位置与当前 Layer 是查看上下文，不表示正在实时执行。
- Layer 保留 24 层自由选择、真实 Record / Render 适配器和两次残差。四个模块在层内展示作用、形状和数值，摘要可选择，完整教学仍调用原组件。
- 左侧标记当前查看、本层前序、本层后续、下一阶段和 Decode 复用。Prefill 中点击四个 Layer 模块会原位展开；展开页另有独立学习入口。独立课程仍保留自己的状态。
- KV Cache 可按位置回放前缀、按层查看 K/V、切换 Query Head 对应的 KV Head。数值取自真实记录中的 RoPE 后 K 与投影 V；K/V 的形状使用 KV 头数，而非 Query 头数。
- Cache 写入发生在每层 Attention 内。第 4 步是对该过程的学习视图，不表示等所有 Layer 算完才统一写缓存。回放不会截断或重建 Worker 缓存。
- 完成页固定交接最后位置的末层输出，并保留任意选中 Token 的查看状态。后续“第一个回答 Token / Decode / 停止”仍明确标注教学待接入，不伪造采样结果。
- 内容较多时在中央学习区域滚动；流程导航、上下文选择器和底部操作保持可见。窄桌面使用分行层内路径。

## 修改范围

| 文件 | 职责 |
| --- | --- |
| `prefill-flow.js` | 五步流程、完整 Prompt、Embedding 交接、真实 K/V 查看与回放、完成交接、页面样式 |
| `prefill-layer.js` | 在原有 Layer 视图加入模块作用、摘要选择、Attention 的 K/V 关联 |
| `app.js` | 流程状态与导航联动、模块展开来源和返回位置、左侧关联状态、复用原教学组件 |
| `stage-navigation.js` | 推理阶段对应的模块说明 |
| `tests/browser-prefill-flow.mjs` | 浏览器验收与真实数值核对、截图 |

未修改模型运行时、Worker、Tokenizer 或任何既有 RMSNorm / Attention / FFN / SwiGLU 教学组件。

## 验证

```text
node tests/prefill-layer.mjs
node tests/inference-journey.mjs
node tests/stage-navigation.mjs
node tests/browser-prefill-flow.mjs
```

Layer 真实数据回归：24 层、144 组上下文、518,688 项数值核对、138 组全向量层间连接通过。模型和既有教学组件与既定基线保持一致。

浏览器检查覆盖五步切换、完整 Prompt、24 层、四模块全部分页及展开来源、返回/重开进度、Cache 首尾位置、各层切换、GQA 头映射、从 Cache 展开后的返回、最后位置交接、独立课程与主线状态隔离。屏幕尺寸包括 1366×900、1366×768、1024×768、1440×900。详细数值与布局记录见 `browser-checks.json`。

当前执行环境的 localhost 浏览器连接受限，浏览器验收使用本地文件传输。仅测试启动包装器移除文件 URL 不规范的 Range 请求，完整权重仍由原 Worker、原加载器执行 SHA-256 校验并完成真实 Prefill。产品代码未加入传输替代或模拟数据。设置 `PREFILL_FLOW_URL=http://127.0.0.1:8765/` 可用正常 HTTP 服务运行同一验收。

## 截图索引

| 验收项 | 文件 |
| --- | --- |
| Prefill 流程总览 | `01-prefill-overview.png` |
| 接收完整 Prompt | `02-prompt-flow.png` |
| 左侧模块与流程联动 | `03-modules-in-flow.png` |
| Transformer Layer 12 | `04-transformer-layer-12.png` |
| 四模块原位展开 | `05-rms-expanded.png`、`05-attention-expanded.png`、`05-ffnRms-expanded.png`、`05-swiglu-expanded.png` |
| 返回后的 Prefill | `06-returned-prefill.png` |
| KV Cache 位置回放 | `07-kv-cache.png` |
| Prefill 完成交接 | `08-prefill-complete.png` |
| 常见桌面与窄窗口 | `09-prefill-1366x768.png`、`10-cache-1366x768.png`、`11-prefill-1024x768.png`、`12-prefill-1440x900.png` |
