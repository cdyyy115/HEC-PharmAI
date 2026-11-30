# HEC-PharmAI

HEC-PharmAI 是面向药物制剂知识问答的平台，结合领域微调的 GTE 模型、混合检索和大语言模型，生成带来源引用的回答。

本仓库提供 HEC-PharmAI 的核心后端代码，用于论文方法展示与技术参考。实际问答使用请通过 **HEC-PharmAI 平台**进行。

## 核心方法

问题处理 → GTE 向量检索与 BM25 关键词检索 → 加权 RRF 融合 → 重排序 → 基于证据的回答生成与引用。

## 代码结构

|文件或目录|说明|
|---|---|
|`hec_pharmai/pipeline.py`|问答主流程|
|`hec_pharmai/encoder.py`|微调 GTE 编码|
|`hec_pharmai/retrieval.py`、`lazy_bm25.py`|混合检索与重排序|
|`hec_pharmai/platform.py`、`patch.py`|问题处理、提示词及引用生成|
|`hec_pharmai/index_runtime.py`、`model_helpers.py`、`runtime.py`|模型、索引与请求运行支持|
|`configs/`|配置示例|
|`run.py`、`examples/`|本地调用入口与问题示例|

## 说明

本仓库仅包含核心推理代码，不包含平台界面、模型权重、知识库、索引文件及评测代码。完整问答服务由 HEC-PharmAI 平台提供。

## 许可证

Copyright (c) 2026 Sunshine Lake Pharma Co. Ltd.

本项目代码采用 [PolyForm Noncommercial License 1.0.0](LICENSE)，仅授予条款规定的非商业用途许可。第三方依赖仍适用各自的许可证。
