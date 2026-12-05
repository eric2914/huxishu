"""
胡希恕六经八纲方证 Neo4j 图谱分析与辨证检索封装模块。

依赖：
    uv pip install neo4j
    pip install neo4j

环境变量（可选）：
    export NEO4J_URI="bolt://localhost:7687"
    export NEO4J_USER="neo4j"
    export NEO4J_PASSWORD="Ab123456."
    export NEO4J_DATABASE="neo4j"

运行示例：
    python huxishu_graph_service.py
"""

from __future__ import annotations

import os
import re
from typing import Any
from neo4j import GraphDatabase


# 太阳表证高频铁三角，用于证候共现网络中按需剥离表证群、透视少阳/里实/水饮等模块
SOLAR_TRIAD_SYMPTOMS: tuple[str, ...] = ("头项强痛", "恶寒", "脉浮")

# 单味药指征（r.indication）近义归并字典，可按实际抽取词表持续扩充
INDICATION_NORMALIZATION_MAP: dict[str, str] = {
    "利尿": "利水/利小便",
    "利尿祛水": "利水/利小便",
    "利小便以逐留饮": "利水/利小便",
    "辛温祛水": "温阳/辛温化饮",
    "温中祛水": "温阳/辛温化饮",
    "祛水饮": "温阳/辛温化饮",
    "解热": "清热/解烦/除热",
    "解热、解烦": "清热/解烦/除热",
    "除热解烦": "清热/解烦/除热",
    "解烦止利": "清热/解烦/除热",
    "解烦祛热": "清热/解烦/除热",
}


def split_and_clean_formulas(raw_items: list[str | None]) -> list[str]:
    """拆分分号拼接的方名（如 '五苓散；茯苓甘草汤'），去除空白与重复项。"""
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if not item:
            continue
        for part in re.split(r"[；;]", str(item)):
            name = part.strip()
            if name and name not in seen:
                seen.add(name)
                cleaned.append(name)
    return cleaned


def clean_indication_label(raw_indication: str | None, normalize: bool = True) -> str:
    """清洗单药指征文本（去首尾空白与句号），并可选做近义归并。"""
    if not raw_indication:
        return "未标注"
    text = str(raw_indication).strip().rstrip("。.")
    if normalize:
        return INDICATION_NORMALIZATION_MAP.get(text, text)
    return text


class HuXishuGraphService:
    """封装针对 huxishu 知识图谱的各维度分析与辨证查询接口。"""

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str | None = None,
    ) -> None:
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "")
        # Neo4j Desktop 左侧 Instance 名为 huxishu，当前库名默认读取 NEO4J_DATABASE（未设置时回退为 neo4j）
        self.database = database or os.getenv("NEO4J_DATABASE", "neo4j")
        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> "HuXishuGraphService":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _query(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        with self._driver.session(database=self.database) as session:
            result = session.run(cypher, parameters=params or {})
            return [record.data() for record in result]

    # ------------------------------------------------------------------
    # 0. Schema 自检探针
    # ------------------------------------------------------------------
    def inspect_schema(self) -> dict[str, Any]:
        """检查节点标签计数、Clause 属性键以及 Herb 相关关系类型与方向。"""
        labels = self._query(
            """
            MATCH (n)
            WITH labels(n) AS node_labels, count(*) AS cnt
            RETURN node_labels, cnt
            ORDER BY cnt DESC
            """
        )
        clause_props = self._query(
            """
            MATCH (c:Clause)
            RETURN keys(c) AS clause_keys,
                   collect(DISTINCT c.clause_id)[0..8] AS sample_clause_ids
            LIMIT 1
            """
        )
        herb_rels = self._query(
            """
            MATCH (h:Herb)-[r]-(nbr)
            RETURN labels(nbr) AS neighbor_labels,
                   type(r) AS rel_type,
                   CASE WHEN startNode(r) = h THEN 'Herb->Neighbor' ELSE 'Neighbor->Herb' END AS direction,
                   count(*) AS cnt
            ORDER BY cnt DESC
            """
        )
        return {
            "node_labels": labels,
            "clause_schema": clause_props[0] if clause_props else {},
            "herb_relationships": herb_rels,
        }

    # ------------------------------------------------------------------
    # 维度 1：八纲属性分布 & 单方跨条文漂移 & 多条文归同方
    # ------------------------------------------------------------------
    def get_formula_eight_principles(self, formula_name: str) -> list[dict[str, Any]]:
        """查看某方剂在不同条文中的八纲分布（兼容 null 与复合标签如 '寒热错杂'/'虚实夹杂'）。"""
        cypher = """
        MATCH (f:Formula {name: $formula_name})<-[:RECOMMENDS_FORMULA]-(c:Clause)
        OPTIONAL MATCH (c)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s:Symptom)
        RETURN f.name AS formula,
               c.book AS book,
               c.clause_id AS clause_id,
               c.ep_position AS ep_position,
               c.ep_nature AS ep_nature,
               c.ep_cold_heat AS ep_cold_heat,
               c.ep_deficiency_excess AS ep_deficiency_excess,
               collect(DISTINCT s.name) AS core_symptoms
        ORDER BY c.clause_id
        """
        return self._query(cypher, {"formula_name": formula_name})

    def get_multi_clause_formulas(self, min_clauses: int = 3, limit: int = 20) -> list[dict[str, Any]]:
        """统计挂接条文数最多的方剂（多条文归同方 / 异病同治），并拆分分号方名。"""
        cypher = """
        MATCH (f:Formula)<-[:RECOMMENDS_FORMULA]-(c:Clause)
        WHERE f.name IS NOT NULL
        OPTIONAL MATCH (c)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s:Symptom)
        WITH f,
             count(DISTINCT c) AS clause_count,
             collect(DISTINCT c.clause_id)[0..8] AS sample_clauses,
             collect(DISTINCT c.ep_position) AS positions,
             collect(DISTINCT c.ep_cold_heat) AS cold_heat_set,
             collect(DISTINCT s.name)[0..10] AS sample_symptoms
        WHERE clause_count >= $min_clauses
        RETURN f.name AS raw_formula,
               clause_count,
               sample_clauses,
               positions,
               cold_heat_set,
               sample_symptoms
        ORDER BY clause_count DESC, f.name
        LIMIT $limit
        """
        rows = self._query(cypher, {"min_clauses": min_clauses, "limit": limit})
        for r in rows:
            r["formulas"] = split_and_clean_formulas([r.pop("raw_formula", None)])
        return rows

    # ------------------------------------------------------------------
    # 维度 2：症状专属性（稀有度）与“抓独证”排序
    # ------------------------------------------------------------------
    def get_symptom_specificity(self, ascending: bool = False, limit: int = 25) -> list[dict[str, Any]]:
        """
        ascending=False：看最“大众脸”的高频症状（如 '发热'、'小便不利'、'下利'、'脉浮'）
        ascending=True ：看关联方剂最少、专属性最高（接近 1.0）的症状
        """
        order_dir = "ASC" if ascending else "DESC"
        cypher = f"""
        MATCH (f:Formula)<-[:RECOMMENDS_FORMULA]-(c:Clause)-[:HAS_SYMPTOM {{necessity: 'CORE'}}]->(s:Symptom)
        WHERE f.name IS NOT NULL AND NOT f.name CONTAINS '；'
        WITH s,
             count(DISTINCT c) AS clause_count,
             count(DISTINCT f) AS formula_count,
             collect(DISTINCT f.name)[0..6] AS sample_formulas
        WHERE formula_count >= 1
        WITH s, clause_count, formula_count, sample_formulas,
             round(1.0 / formula_count, 2) AS specificity_score
        RETURN s.name AS symptom,
               formula_count,
               clause_count,
               specificity_score,
               sample_formulas
        ORDER BY formula_count {order_dir}, clause_count DESC, s.name
        LIMIT $limit
        """
        return self._query(cypher, {"limit": limit})

    # ------------------------------------------------------------------
    # 维度 3：核心症状共现网络（证候抱团模块）
    # ------------------------------------------------------------------
    def get_symptom_cooccurrence(
        self,
        min_co_clauses: int = 4,
        exclude_symptoms: list[str] | None = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """
        统计 CORE 症状两两共现。
        传 exclude_symptoms=list(SOLAR_TRIAD_SYMPTOMS) 可跳过太阳表证铁三角，查看少阳/里实/水饮等群组。
        """
        excluded = exclude_symptoms or []
        cypher = """
        MATCH (s1:Symptom)<-[:HAS_SYMPTOM {necessity: 'CORE'}]-(c:Clause)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s2:Symptom)
        WHERE s1.name < s2.name
          AND NOT s1.name IN $excluded
          AND NOT s2.name IN $excluded
        OPTIONAL MATCH (c)-[:RECOMMENDS_FORMULA]->(f:Formula)
        WHERE f.name IS NOT NULL
        WITH s1.name AS symptom_a,
             s2.name AS symptom_b,
             count(DISTINCT c) AS co_clause_count,
             collect(DISTINCT f.name) AS raw_formulas
        WHERE co_clause_count >= $min_co_clauses
        RETURN symptom_a,
               symptom_b,
               co_clause_count,
               raw_formulas
        ORDER BY co_clause_count DESC, symptom_a, symptom_b
        LIMIT $limit
        """
        rows = self._query(
            cypher,
            {
                "excluded": excluded,
                "min_co_clauses": min_co_clauses,
                "limit": limit,
            },
        )
        for r in rows:
            r["sample_formulas"] = split_and_clean_formulas(r.pop("raw_formulas", []))[:5]
        return rows

    # ------------------------------------------------------------------
    # 维度 4：禁忌红线（RuleBranch）与误治链条（Mistreatment）交叉对照
    # ------------------------------------------------------------------
    def get_contraindication_and_mistreatment(self, limit: int = 20) -> list[dict[str, Any]]:
        """将同一条文上的明文禁忌红线与误治动作、变证、救逆方并排对照（支持同条文多误治路径）。"""
        cypher = """
        MATCH (c:Clause)-[:HAS_MISTREATMENT]->(m:Mistreatment)
        OPTIONAL MATCH (c)-[*1..2]->(rb:RuleBranch)
        WHERE rb.forbidden_action IS NOT NULL AND rb.forbidden_action <> ''
        OPTIONAL MATCH (m)-[]->(s:Symptom)
        RETURN c.book AS book,
               c.clause_id AS clause_id,
               collect(DISTINCT rb.forbidden_action)[0..4] AS forbidden_actions,
               m.mis_action AS mis_action,
               collect(DISTINCT s.name) AS post_mistreatment_symptoms,
               m.to_state_formula AS raw_rescue_formula,
               m.clinical_warning AS clinical_warning
        ORDER BY c.clause_id
        LIMIT $limit
        """
        rows = self._query(cypher, {"limit": limit})
        for r in rows:
            r["rescue_formulas"] = split_and_clean_formulas([r.pop("raw_rescue_formula", None)])
        return rows

    def search_mistreatment_by_symptoms(
        self, keywords: list[str], limit: int = 25
    ) -> list[dict[str, Any]]:
        """按误治后变证关键词反查误治动作、完整变证、救逆方与临床警示。"""
        if not keywords:
            return []
        cypher = """
        MATCH (c:Clause)-[:HAS_MISTREATMENT]->(m:Mistreatment)-[]->(s:Symptom)
        WITH c, m, collect(DISTINCT s.name) AS all_res_syms
        WITH c, m, all_res_syms,
             [kw IN $keywords WHERE any(sym IN all_res_syms WHERE sym CONTAINS kw)] AS hit_kws
        WHERE size(hit_kws) > 0
        RETURN c.clause_id AS clause_id,
               hit_kws,
               m.from_state AS from_state,
               m.mis_action AS mis_action,
               all_res_syms AS post_mistreatment_symptoms,
               m.to_state_formula AS raw_rescue_formula,
               m.clinical_warning AS clinical_warning
        ORDER BY size(hit_kws) DESC, c.clause_id
        LIMIT $limit
        """
        rows = self._query(cypher, {"keywords": keywords, "limit": limit})
        for r in rows:
            r["rescue_formulas"] = split_and_clean_formulas([r.pop("raw_rescue_formula", None)])
        return rows

    # ------------------------------------------------------------------
    # 维度 5：《伤寒论》与《金匮要略》跨书方剂对照
    # ------------------------------------------------------------------
    def compare_cross_book_formulas(self, limit: int = 20) -> list[dict[str, Any]]:
        """
        基于 c.book（及 c.clause_id 兜底）划分《伤寒论》与《金匮要略》，对比两书条文数、病位与核心症。
        在 WITH 中提前生成别名 total_count 排序，避免 Cypher 25 的 01N01 警告。
        """
        cypher = """
        MATCH (f:Formula)<-[:RECOMMENDS_FORMULA]-(c:Clause)
        WHERE f.name IS NOT NULL AND NOT f.name CONTAINS '；'
        WITH f, c,
             CASE
               WHEN c.book CONTAINS '金匮' OR c.clause_id CONTAINS '金匮' THEN '金匮要略'
               WHEN c.book CONTAINS '伤寒' THEN '伤寒论'
               ELSE coalesce(c.book, '未知')
             END AS source_book
        OPTIONAL MATCH (c)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s:Symptom)
        WITH f,
             collect(DISTINCT CASE WHEN source_book = '伤寒论' THEN c.clause_id END) AS shanghan_clauses,
             collect(DISTINCT CASE WHEN source_book = '金匮要略' THEN c.clause_id END) AS jinkui_clauses,
             collect(DISTINCT CASE WHEN source_book = '伤寒论' THEN c.ep_position END) AS shanghan_positions,
             collect(DISTINCT CASE WHEN source_book = '金匮要略' THEN c.ep_position END) AS jinkui_positions,
             collect(DISTINCT CASE WHEN source_book = '伤寒论' THEN s.name END)[0..8] AS shanghan_symptoms,
             collect(DISTINCT CASE WHEN source_book = '金匮要略' THEN s.name END)[0..8] AS jinkui_symptoms
        WITH f, shanghan_clauses, jinkui_clauses, shanghan_positions, jinkui_positions,
             shanghan_symptoms, jinkui_symptoms,
             size(shanghan_clauses) AS shanghan_count,
             size(jinkui_clauses) AS jinkui_count
        WITH f, shanghan_clauses, jinkui_clauses, shanghan_positions, jinkui_positions,
             shanghan_symptoms, jinkui_symptoms, shanghan_count, jinkui_count,
             (shanghan_count + jinkui_count) AS total_count
        WHERE shanghan_count > 0 AND jinkui_count > 0
        RETURN f.name AS formula,
               shanghan_count,
               jinkui_count,
               total_count,
               shanghan_positions,
               jinkui_positions,
               shanghan_symptoms,
               jinkui_symptoms
        ORDER BY total_count DESC, f.name
        LIMIT $limit
        """
        return self._query(cypher, {"limit": limit})

    # ------------------------------------------------------------------
    # 维度 6：单味药药证共现、显式指征（HAS_HERB_INDICATION）与加减演化
    # ------------------------------------------------------------------
    def get_herb_symptom_concentration(
        self,
        herbs: list[str] | None = None,
        max_symptom_clauses: int = 20,
        min_co_clauses: int = 2,
    ) -> list[dict[str, Any]]:
        """
        沿着 (Clause)-[:USES_HERB]->(Herb) 统计单味药与专属性 CORE 症状共现，
        计算 药症集中度 = 共现条文数 / 全库覆盖条文数。
        """
        target_herbs = herbs or []
        cypher = """
        MATCH (c0:Clause)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s0:Symptom)
        WITH s0, count(DISTINCT c0) AS total_symptom_clauses
        WHERE total_symptom_clauses <= $max_symptom_clauses

        MATCH (h:Herb)<-[:USES_HERB]-(c:Clause)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s0)
        WHERE size($target_herbs) = 0 OR h.name IN $target_herbs
        OPTIONAL MATCH (c)-[:RECOMMENDS_FORMULA]->(f:Formula)
        WHERE f.name IS NOT NULL

        WITH h.name AS herb,
             s0.name AS symptom,
             total_symptom_clauses,
             count(DISTINCT c) AS co_clause_count,
             collect(DISTINCT f.name) AS raw_formulas
        WHERE co_clause_count >= $min_co_clauses
        WITH herb, symptom, total_symptom_clauses, co_clause_count, raw_formulas,
             round(toFloat(co_clause_count) / total_symptom_clauses, 2) AS concentration
        RETURN herb,
               symptom,
               co_clause_count,
               total_symptom_clauses,
               concentration,
               raw_formulas
        ORDER BY herb, concentration DESC, co_clause_count DESC, symptom
        """
        rows = self._query(
            cypher,
            {
                "target_herbs": target_herbs,
                "max_symptom_clauses": max_symptom_clauses,
                "min_co_clauses": min_co_clauses,
            },
        )
        for r in rows:
            r["formulas"] = split_and_clean_formulas(r.pop("raw_formulas", []))
        return rows

    def get_herb_indications_summary(
        self,
        herbs: list[str],
        normalize_indications: bool = True,
    ) -> list[dict[str, Any]]:
        """汇总 (Clause)-[:HAS_HERB_INDICATION]->(Herb) 的指征定性、核心症与代表方剂。"""
        cypher = """
        MATCH (c:Clause)-[r:HAS_HERB_INDICATION]->(h:Herb)
        WHERE h.name IN $herbs
        OPTIONAL MATCH (c)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s:Symptom)
        OPTIONAL MATCH (c)-[:RECOMMENDS_FORMULA]->(f:Formula)
        WHERE f.name IS NOT NULL
        RETURN h.name AS herb,
               r.indication AS raw_indication,
               count(DISTINCT c) AS clause_count,
               collect(DISTINCT s.name)[0..8] AS core_symptoms,
               collect(DISTINCT f.name) AS raw_formulas,
               collect(DISTINCT c.clause_id)[0..5] AS sample_clauses
        ORDER BY h.name, clause_count DESC, raw_indication
        """
        rows = self._query(cypher, {"herbs": herbs})
        for r in rows:
            raw_ind = r.pop("raw_indication", None)
            r["raw_indication"] = raw_ind
            r["indication"] = clean_indication_label(raw_ind, normalize=normalize_indications)
            r["formulas"] = split_and_clean_formulas(r.pop("raw_formulas", []))
        return rows

    def get_herb_indication_details(
        self, herbs: list[str], limit: int = 25
    ) -> list[dict[str, Any]]:
        """查询单味药显式指征明细，保留条文号、指征属性与胡老原文依据。"""
        cypher = """
        MATCH (c:Clause)-[r:HAS_HERB_INDICATION]->(h:Herb)
        WHERE h.name IN $herbs
        RETURN h.name AS herb,
               c.clause_id AS clause_id,
               properties(r) AS indication_props,
               c.evidence_quote AS evidence_quote
        ORDER BY h.name, c.clause_id
        LIMIT $limit
        """
        return self._query(cypher, {"herbs": herbs, "limit": limit})

    def get_herb_modifications(self, herbs: list[str], limit: int = 50) -> list[dict[str, Any]]:
        """查询单味药在方剂演化中的加药（ADDED_HERB）与减药（REMOVED_HERB）记录。"""
        cypher = """
        MATCH (f:Formula)-[r:ADDED_HERB|REMOVED_HERB]->(h:Herb)
        WHERE h.name IN $herbs
        RETURN h.name AS herb,
               type(r) AS change_type,
               f.name AS raw_formula,
               properties(r) AS rel_props
        ORDER BY h.name, change_type, f.name
        LIMIT $limit
        """
        rows = self._query(cypher, {"herbs": herbs, "limit": limit})
        for r in rows:
            r["formulas"] = split_and_clean_formulas([r.pop("raw_formula", None)])
        return rows

    # ------------------------------------------------------------------
    # 综合辨证检索：专属性加权打分 + 八纲 + 禁忌/误治预警
    # ------------------------------------------------------------------
    def diagnose_by_symptoms(self, symptoms: list[str], top_k: int = 10) -> list[dict[str, Any]]:
        """
        输入症状列表，按 (1 / 关联方剂数) 专属性权重打分返回候选条文与方剂，
        并附带八纲属性、禁忌红线与误治救逆方提示。
        """
        if not symptoms:
            return []
        cypher = """
        MATCH (fAll:Formula)<-[:RECOMMENDS_FORMULA]-(:Clause)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(sAll:Symptom)
        WHERE fAll.name IS NOT NULL AND NOT fAll.name CONTAINS '；'
        WITH sAll.name AS sym_name, count(DISTINCT fAll) AS total_formulas

        MATCH (c:Clause)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s:Symptom)
        WHERE s.name IN $symptoms
        MATCH (sAll2:Symptom {name: s.name})
        WITH c, s, total_formulas,
             round(1.0 / CASE WHEN total_formulas > 0 THEN total_formulas ELSE 1 END, 4) AS weight

        OPTIONAL MATCH (c)-[:RECOMMENDS_FORMULA]->(f:Formula)
        WHERE f.name IS NOT NULL
        OPTIONAL MATCH (c)-[*1..2]->(rb:RuleBranch)
        WHERE rb.forbidden_action IS NOT NULL AND rb.forbidden_action <> ''
        OPTIONAL MATCH (c)-[:HAS_MISTREATMENT]->(m:Mistreatment)

        WITH c,
             sum(weight) AS raw_score,
             collect(DISTINCT s.name) AS matched_symptoms,
             collect(DISTINCT f.name) AS raw_formulas,
             collect(DISTINCT rb.forbidden_action)[0..3] AS forbidden_actions,
             collect(DISTINCT m.to_state_formula)[0..3] AS raw_rescue_formulas

        RETURN c.book AS book,
               c.clause_id AS clause_id,
               c.ep_position AS ep_position,
               c.ep_nature AS ep_nature,
               c.ep_cold_heat AS ep_cold_heat,
               c.ep_deficiency_excess AS ep_deficiency_excess,
               round(raw_score, 4) AS weighted_score,
               matched_symptoms,
               raw_formulas,
               forbidden_actions,
               raw_rescue_formulas,
               c.evidence_quote AS evidence_quote
        ORDER BY weighted_score DESC, size(matched_symptoms) DESC, c.clause_id
        LIMIT $top_k
        """
        rows = self._query(cypher, {"symptoms": symptoms, "top_k": top_k})
        for r in rows:
            r["formulas"] = split_and_clean_formulas(r.pop("raw_formulas", []))
            r["rescue_formulas"] = split_and_clean_formulas(r.pop("raw_rescue_formulas", []))
        return rows


if __name__ == "__main__":
    with HuXishuGraphService() as svc:
        print("--- 1. 八纲漂移（小柴胡汤）---")
        for row in svc.get_formula_eight_principles("小柴胡汤")[:3]:
            print(row["clause_id"], row["ep_position"], row["ep_cold_heat"], row["ep_deficiency_excess"])

        print("\n--- 2. 非太阳证高频症状共现 ---")
        for row in svc.get_symptom_cooccurrence(
            min_co_clauses=3,
            exclude_symptoms=list(SOLAR_TRIAD_SYMPTOMS),
            limit=5,
        ):
            print(row["symptom_a"], "+", row["symptom_b"], "->", row["co_clause_count"], row["sample_formulas"])

        print("\n--- 3. 跨书方剂对照 ---")
        for row in svc.compare_cross_book_formulas(limit=3):
            print(row["formula"], "伤寒:", row["shanghan_count"], "金匮:", row["jinkui_count"])

        print("\n--- 4. 单药指征汇总（附子、黄芩、茯苓）---")
        for row in svc.get_herb_indications_summary(["附子", "黄芩", "茯苓"])[:6]:
            print(row["herb"], "|", row["indication"], "|", row["clause_count"], "|", row["formulas"])

        print("\n--- 5. 变证关键词反查误治链 ---")
        for row in svc.search_mistreatment_by_symptoms(["下利"], limit=3):
            print(row["clause_id"], row["hit_kws"], row["mis_action"], row["rescue_formulas"])

        print("\n--- 6. 单药指征原文明细（干姜）---")
        for row in svc.get_herb_indication_details(["干姜"], limit=3):
            print(row["herb"], row["clause_id"], row["indication_props"])