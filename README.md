# 微观经济理论RAG系统

基于检索增强生成（RAG）技术的微观经济理论智能问答系统，专门针对安德鲁·马斯-克莱尔的《微观经济理论》教材进行优化。系统集成了先进的向量检索、大语言模型和智能文档处理技术。

## 🌟 系统特性

- **智能检索**: 使用BGE-M3嵌入模型进行高精度语义相似度检索
- **智能生成**: 集成Qwen2.5-14B大语言模型生成专业、准确的回答
- **专业领域**: 专注于微观经济理论、博弈论、一般均衡理论等学术内容
- **本地部署**: 完全本地化部署，保护数据隐私，无需网络连接
- **文档处理**: 支持PDF文档的智能解析、OCR识别和结构化分块
- **多模态支持**: 支持文本、公式、图表等多种内容类型

## 📁 项目结构

```
rag/
├── README.md                      # 项目说明文档
├── requirements.txt               # Python依赖包列表
├── core_components.py             # 核心组件（数据库、模型、RAG流程）
├── enhanced_pdf_processor.py      # 增强版PDF处理器（支持OCR和图表识别）
├── economics_chunker.py           # 经济学文档智能分块器
├── final_test.py                  # 完整系统测试脚本
├── model_download.py              # 模型下载工具
├── example.png                    # 系统运行结果示例图片
├── models/                        # 模型文件目录
│   ├── BAAI_bge-m3/              # BGE-M3嵌入模型（向量化）
│   ├── BAAI_bge-reranker-large/  # BGE重排序模型
│   └── Qwen_Qwen2.5-14B-Instruct/ # Qwen2.5-14B大语言模型
├── chroma_db/                     # ChromaDB向量数据库
├── extracted_data/                # 提取的文档数据
│   ├── processing_report.json     # 处理报告
│   ├── 微观经济理论 上册_*.txt    # 上册文本数据
│   ├── 微观经济理论 下册_*.txt    # 下册文本数据
│   └── *_metadata.json           # 元数据文件
└── knowledge_data/                # 原始知识库数据
    ├── 微观经济理论 上册.pdf      # 原始PDF文档
    └── 微观经济理论 下册.pdf      # 原始PDF文档
```

## 🛠️ 安装与配置

### 1. 环境准备

```bash
# 克隆项目
git clone <repository-url>
cd rag

# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或
.venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据下载

**方式一：使用数据包（推荐）**
1. 前往 [Releases页面](https://github.com/cloud666666666/rag_microencomic/releases)
2. 下载最新版本的 `microeconomics_rag_data_*.zip` 数据包
3. 解压到项目根目录

**方式二：自行准备数据**
1. 将PDF文件放入 `knowledge_data/` 目录
2. 运行文档处理脚本提取文本

### 3. 模型下载

```bash
# 下载所需模型（约30GB）
python model_download.py
```

**所需模型：**
- `BAAI/bge-m3`: 多语言嵌入模型，用于文档向量化
- `BAAI/bge-reranker-large`: 重排序模型，提升检索精度
- `Qwen/Qwen2.5-14B-Instruct`: 大语言模型，用于回答生成

### 4. 系统要求

- **GPU**: 推荐16GB+显存（支持CUDA）
- **内存**: 推荐32GB+ RAM
- **存储**: 至少50GB可用空间
- **Python**: 3.8+

## 🚀 使用方法

### 快速测试

```bash
# 运行完整测试
python final_test.py
```

运行后你将看到类似 `example.png` 中展示的效果，包括：
- 数据库连接状态
- 模型加载进度
- 问题检索过程
- 智能回答生成
- 参考文献显示

### 核心功能使用

```python
from core_components import setup_chromadb, QwenLLM, rag_qa_pipeline

# 初始化系统
client, collection = setup_chromadb()
llm = QwenLLM()

# 智能问答
result = rag_qa_pipeline(collection, llm, "什么是微观经济学？")
print(result['answer'])

# 查看参考文献
for i, (doc, sim) in enumerate(zip(result['retrieved_docs'], result['similarities']), 1):
    print(f"文献{i} (相似度: {sim:.1%})")
```

### 文档处理

```python
from enhanced_pdf_processor import EnhancedPDFProcessor
from economics_chunker import EconomicsChunker

# PDF处理
processor = EnhancedPDFProcessor()
processor.process_pdf("document.pdf")

# 文档分块
chunker = EconomicsChunker()
chunks = chunker.chunk_document(text_content)
```

## 🔧 技术架构

### 核心组件

1. **向量数据库**: ChromaDB
   - 持久化存储
   - 余弦相似度检索
   - 元数据过滤

2. **嵌入模型**: BGE-M3
   - 多语言支持
   - 高维向量表示
   - 语义相似度计算

3. **大语言模型**: Qwen2.5-14B-Instruct
   - 中文优化
   - 指令跟随
   - 专业领域理解

4. **文档处理**: 智能分块
   - 章节识别
   - 公式提取
   - 图表描述

### 工作流程

```
PDF文档 → 文本提取 → 智能分块 → 向量化 → 存储到数据库
用户问题 → 向量化 → 相似度检索 → 上下文构建 → LLM生成 → 回答输出
```

## 📊 系统性能

### 数据统计
- **文档数量**: 2个PDF文件（上下册）
- **文本字符**: 997,697字符
- **分块数量**: 1,236个文档片段
- **存储文档**: 1,147个向量化文档

### 分块类型分布
- **文本块**: 1,169个（94.6%）
- **公式块**: 21个（1.7%）
- **定义块**: 20个（1.6%）
- **示例块**: 20个（1.6%）
- **其他**: 6个（0.5%）

### 检索性能
- **检索精度**: 70%+ 相似度匹配
- **响应时间**: 本地部署，毫秒级检索
- **回答质量**: 专业、准确、有引用来源

## 🎓 应用场景

- **学术研究**: 微观经济理论文献检索和分析
- **教学辅助**: 经济学概念解释和案例说明
- **知识问答**: 专业领域智能问答系统
- **文档分析**: 大规模学术文档处理和索引
- **研究支持**: 理论推导和实证分析辅助

## 🔍 功能特性

### 智能检索
- 语义相似度匹配
- 多维度元数据过滤
- 重排序优化
- 上下文感知检索

### 智能生成
- 基于检索内容的准确回答
- 专业术语解释
- 数学公式处理
- 经济学直觉说明

### 文档处理
- PDF文本提取
- OCR图像识别
- 图表描述生成
- 结构化分块

## 📝 使用示例

### 系统运行效果

![系统运行示例](example.png)

*上图展示了RAG系统的实际运行效果，包括问题检索、文献匹配和智能回答生成过程。*

### 问题类型
- "什么是微观经济学？"
- "解释消费者行为理论"
- "博弈论在经济学中的应用"
- "一般均衡理论的基本假设"

### 回答特点
- 基于权威教材内容
- 包含数学推导和证明
- 提供具体应用案例
- 显示参考文献来源

## ⚠️ 注意事项

1. **硬件要求**: 确保有足够的GPU显存和系统内存
2. **模型下载**: 首次运行需要下载大型模型文件
3. **虚拟环境**: 建议在隔离的Python环境中运行
4. **数据隐私**: 所有处理都在本地进行，保护数据安全
5. **更新维护**: 定期更新模型和依赖包

## 🤝 贡献指南

欢迎提交Issue和Pull Request来改进系统：

1. Fork项目
2. 创建功能分支
3. 提交更改
4. 发起Pull Request

## 📄 许可证

本项目仅供学术研究使用，请遵守相关法律法规。

## 📞 联系方式

如有问题或建议，请通过Issue联系。

---

**版本**: 1.0.0  
**最后更新**: 2024年12月  
**维护者**: RAG系统开发团队