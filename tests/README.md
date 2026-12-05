# 验证方法

在仓库根目录运行：

```text
python -m unittest discover -s tests -p test_serve.py -v
node tests/learning-math.mjs
node tests/inference-explorer.mjs
node tests/model-cache.mjs
node tests/worker-protocol.mjs
node tests/workbench-shell.mjs
node tests/computation-lessons.mjs
node build.mjs
```

只有 `computation-lessons.mjs` 需要先准备 `qwen2.5/q8-v1/`。它使用项目真实权重核对计算画面、GQA 聚合、SwiGLU、残差、采样、回放和下一轮位置衔接；其他测试不需要权重。

数学测试不需要权重，覆盖 Softmax 平移及雅可比、缩放方差、RoPE 相对旋转、RMSNorm 尺度条件、残差、SiLU 导数与温度熵导数。真实权重测试还覆盖完整投影行、候选词向量、36 种学习视图、深度切换、实验重置、只读边界及生成回放。

新增验收覆盖：

- `inference-explorer.mjs`：Temperature、Top-k、Top-p、组合顺序、跨阈值候选、填充词表排除、候选概率和；张量统计、遮罩差异、FP32 注意力复算、GQA 分界头与 A×V 来源。该文件的合成输入只用于单元测试，不进入产品界面。
- `model-cache.mjs`：JSON 缓存命中、损坏恢复、分片哈希版本地址、缓存完整性、存储不可用时的降级。
- `worker-protocol.mjs`：请求关联、加载与 Prefill 进度、Decode 元数据、只读检视、重置与非法请求。使用测试替身验证消息协议；真实 Worker 另以浏览器验收。
- `workbench-shell.mjs`：唯一主工作区和检查器、统一底部控制栏、无重复采样控件、DOM 引用完整性、36 个冷启动视图及 180 个检查器视图、窄屏布局约定、页面构建和部署模块完整性。
- `computation-lessons.mjs`：832 个真实权重计算场景与 36 种学习视图；完整 FFN 权重行、缓存副本、真实注意力概率复算、局部来源、跨深度选择、矩阵延迟渲染、张量比较、教学采样隔离、计时播放/暂停/重置、从末轮重新播放历史、实际回答保存、生成期间暂停与极端分数 Softmax 溢出回归。20 次缓存注意力检视设有 5 秒的粗粒度性能回归上限，输出实际耗时；这不是长上下文性能基准。

浏览器人工验收应覆盖：首次模型读取与再次缓存恢复；Q8→KV2 的投影读取；未来遮罩单元格；播放与暂停；真实单 token 生成；连续生成暂停；Prefill 33→Decode 34 的长度变化；读取 Worker K/V 并与激活核对；重复教学采样不追加回答；390px 与桌面布局。系统减少动态效果设置与静态演示开关均应保留可用的数字和操作。
