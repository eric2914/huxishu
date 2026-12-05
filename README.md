# 胡希恕经方六经八纲方证 Neo4j 辅助辨证系统

基于胡希恕六经八纲方证理论与 Neo4j 知识图谱构建的经方临床辅助辨证工作台，支持症状归一化与否定词拦截、专属性 × 覆盖度排序、贝叶斯双轨后验与信息熵减追问、Layer B 禁忌红线与合方顺序决策，以及高阶图谱知识挖掘。

## 目录结构

```text
huxishu/
├── app.py                              # Streamlit 本地交互工作台入口
├── tests/
│   └── test_diagnosis_regression.py    # 辨证引擎回归测试集
└── huxishu_app/
    ├── config.py                       # 配置层：Neo4j / LLM 环境变量与阈值配置
    ├── db.py                           # 连接层：Neo4j Driver 连接池与查询封装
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