# 多源矿物问答知识检索系统

基于知识图谱和RAG技术的矿物学智能问答系统，整合了两个现有项目的优势，提供多源知识检索和问答服务。

## 系统架构

系统由以下主要组件组成：

1. **意图分类服务** - 分析用户问题，决定调用哪个API
2. **知识图谱API** - 基于Neo4j的知识图谱问答服务
3. **RAG API** - 基于Elasticsearch的检索增强生成服务
4. **统一问答服务** - 整合多个API的结果，提供统一接口
5. **Web前端** - 用户交互界面

## 快速开始

### 1. 环境准备

```bash
# 复制环境变量文件
cp .env.example .env

# 编辑环境变量
nano .env
```

### 2. 安装依赖

```bash
# 运行安装脚本
python scripts/setup.py
```

### 3. 启动系统

```bash
# 启动所有服务
python scripts/start_services.py
```

### 4. 访问系统

- 前端界面: http://localhost:8080
- API端点:
  - 意图分类: http://localhost:5001/api/intent-classify
  - 知识图谱: http://localhost:5002/api/knowledge-graph
  - RAG: http://localhost:5003/api/rag
  - 统一问答: http://localhost:5004/api/qa

## 使用说明

### Web界面使用

1. 打开浏览器访问 http://localhost:8080
2. 点击"系统设置"按钮，配置API密钥和数据库连接
3. 点击"初始化系统"按钮初始化各个服务
4. 在输入框中输入问题，选择查询模式，点击"提问"按钮
5. 查看回答结果和来源信息

### API使用

#### 意图分类API

```bash
curl -X POST http://localhost:5001/api/intent-classify \
  -H "Content-Type: application/json" \
  -d '{"query": "石英的硬度是多少？"}'
```

#### 知识图谱API

```bash
curl -X POST http://localhost:5002/api/knowledge-graph \
  -H "Content-Type: application/json" \
  -d '{"query": "石英的硬度是多少？"}'
```

#### RAG API

```bash
curl -X POST http://localhost:5003/api/rag \
  -H "Content-Type: application/json" \
  -d '{"query": "请描述石英的特征"}'
```

#### 统一问答API

```bash
curl -X POST http://localhost:5004/api/qa \
  -H "Content-Type: application/json" \
  -d '{"query": "石英和长石有什么区别？", "mode": "auto"}'
```

## 查询模式

系统支持四种查询模式：

1. **auto** - 自动模式：根据问题类型自动选择最佳API
2. **kg_only** - 仅知识图谱：只使用知识图谱API回答问题
3. **rag_only** - 仅RAG：只使用RAG API回答问题
4. **hybrid** - 混合模式：同时调用两个API并整合结果

## 项目结构
