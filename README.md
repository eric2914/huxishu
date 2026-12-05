# 胡希恕经方六经八纲方证 Neo4j 辅助辨证系统

基于胡希恕六经八纲方证理论与 Neo4j 知识图谱构建的经方临床辅助辨证工作台，支持症状归一化与否定词拦截、专属性 × 覆盖度排序、贝叶斯双轨后验与信息熵减追问、Layer B 禁忌红线与合方顺序决策，以及高阶图谱知识挖掘。

## 目录结构

```text
huxishu/
├── app.py                              # Streamlit 本地交互工作台入口
├── README.md                           # 项目说明、环境打包与连接配置文档
├── tests/
│   └── test_diagnosis_regression.py    # 辨证引擎回归测试集
└── huxishu_app/
    ├── config.py                       # 配置层：Neo4j / LLM 环境变量与阈值配置
    ├── db.py                           # 连接层：Neo4j Driver 连接池与查询封装
    ├── data/
    │   └── symptom_vocab.json          # 图谱标准症状词表资产
    ├── queries/                        # 查询层：纯 Cypher 查询模板
    │   ├── clause_queries.py
    │   ├── symptom_queries.py
    │   ├── herb_queries.py
    │   └── safety_queries.py
    ├── domain/                         # 领域层：清洗、算分、贝叶斯推理与安全校验
    │   ├── normalizer.py
    │   ├── scorer.py
    │   └── safety_checker.py
    ├── services/                       # 服务层：辨证闭环、图谱挖掘与 LLM 病历拆词
    │   ├── diagnosis_service.py
    │   ├── analytics_service.py
    │   └── llm_service.py
    └── interfaces/                     # 接口层：命令行测试入口
        └── cli.py
```

---

## 一、uv 环境与打包 / 解包说明

本项目在本地开发中使用 `uv` 管理 `.venv` 虚拟环境与依赖。

### 1. 环境初始化与依赖安装
在项目根目录（`huxishu/`）下执行：

```bash
# 创建并激活虚拟环境（若已有 .venv 可跳过创建）
uv venv
source .venv/bin/activate

# 安装核心依赖
uv pip install neo4j streamlit openai pytest
```

### 2. 项目打包（构建分发包）
* **源码归档打包（适合离线拷贝或归档备份）**：
  ```bash
  # 在 huxishu 父目录打包整个项目（排除 .venv、缓存与 Git 元数据）
  cd ..
  tar --exclude='.venv' --exclude='.git' --exclude='__pycache__' --exclude='.pytest_cache' \
      -czvf huxishu-bundle.tar.gz huxishu/
  ```
* **Python 包构建（需项目包含 `pyproject.toml`）**：
  ```bash
  uv build
  ```
  构建产物会输出到 `dist/` 目录（包含 `.whl` 与 `.tar.gz`）。

### 3. 解包与在目标环境运行
* **解压源码归档包**：
  ```bash
  tar -xzvf huxishu-bundle.tar.gz
  cd huxishu
  uv venv
  source .venv/bin/activate
  uv pip install neo4j streamlit openai pytest
  ```
* **安装 Wheel 包（若使用 `uv build` 生成了 `.whl`）**：
  ```bash
  uv pip install dist/*.whl
  ```

---

## 二、Neo4j 数据库连接方法

连接配置由 `huxishu_app/config.py` 读取，连接池与会话由 `huxishu_app/db.py` 的 `Neo4jClient` 管理。

### 1. 环境变量说明
| 环境变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j 服务连接地址 |
| `NEO4J_USER` | `neo4j` | 数据库用户名 |
| `NEO4J_PASSWORD` | `""`（空字符串） | 数据库密码（建议显式配置） |
| `NEO4J_DATABASE` | `neo4j` | 目标数据库名称 |

### 2. 配置与启动示例
```bash
export NEO4J_URI="bolt://localhost:7687"
export NEO4J_USER="neo4j"
export NEO4J_PASSWORD="你的Neo4j密码"
export NEO4J_DATABASE="neo4j"
```

验证数据库连接与辨证引擎：
```bash
pytest -v
python -m huxishu_app.interfaces.cli
streamlit run app.py
```

---

## 三、大模型（LLM）连接方法

大模型仅用于 **Tab 1「AI 自然语言病历拆词」**（`huxishu_app/services/llm_service.py`），负责将口语主诉或病历抽取为结构化阳性/阴性症状词，**不参与辨证推理与开方**。当前采用 OpenAI 兼容接口（默认对接 DeepSeek）。

### 1. 环境变量说明
`huxishu_app/config.py` 按以下优先级读取 API Key：

| 环境变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `LLM_API_KEY` | — | 主 API Key（未设置时会依次回退读取 `DEEPSEEK_API_KEY`、`OPENAI_API_KEY`） |
| `DEEPSEEK_API_KEY` | — | 备选 DeepSeek API Key |
| `OPENAI_API_KEY` | — | 备选 OpenAI 兼容 API Key |
| `LLM_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容接口 Base URL |
| `LLM_MODEL` | `deepseek-chat` | 使用的模型名称 |

### 2. 配置示例
```bash
export LLM_API_KEY="你的API_KEY"
export LLM_BASE_URL="https://api.deepseek.com"
export LLM_MODEL="deepseek-chat"
```

启动 `streamlit run app.py` 后，在 **方证辨证闭环工作台** 展开 **「AI 自然语言病历拆词」** 粘贴病历文本并点击提取即可测试连通性。