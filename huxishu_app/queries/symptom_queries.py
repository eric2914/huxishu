"""
2. 图谱查询层（纯 Cypher）：症状专属性、共现网络、贝叶斯背景统计与模糊召回。
"""

from __future__ import annotations

SYMPTOM_FORMULA_COUNTS = """
MATCH (f:Formula)<-[:RECOMMENDS_FORMULA]-(:Clause)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s:Symptom)
WHERE f.name IS NOT NULL AND NOT f.name CONTAINS '；'
RETURN s.name AS sym_name, count(DISTINCT f) AS formula_count
"""

TOTAL_PRESCRIPTION_CLAUSES = """
MATCH (c:Clause)-[:RECOMMENDS_FORMULA]->(f:Formula)
WHERE f.name IS NOT NULL
RETURN count(DISTINCT c) AS total_clauses
"""

SYMPTOM_CLAUSE_COUNTS = """
MATCH (c:Clause)-[:HAS_SYMPTOM]->(s:Symptom)
RETURN s.name AS sym_name, count(DISTINCT c) AS clause_cnt
"""

RECALL_CLAUSES_BY_SYMPTOMS = """
MATCH (s:Symptom)<-[hs:HAS_SYMPTOM]-(c:Clause)
WHERE any(inp IN $exact_list WHERE s.name = inp OR s.name CONTAINS inp OR inp CONTAINS s.name)
   OR any(n_inp IN $norm_list WHERE n_inp <> '' AND s.name CONTAINS n_inp)
WITH c,
     collect(DISTINCT {
         symptom: s.name,
         necessity: hs.necessity
     }) AS matched_sym_items

OPTIONAL MATCH (c)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(all_core:Symptom)
WITH c, matched_sym_items,
     count(DISTINCT all_core) AS total_core_count,
     collect(DISTINCT all_core.name) AS all_core_symptoms

OPTIONAL MATCH (c)-[:RECOMMENDS_FORMULA]->(f:Formula)
WHERE f.name IS NOT NULL
RETURN c.book AS book,
       c.clause_id AS clause_id,
       c.ep_position AS ep_position,
       c.ep_nature AS ep_nature,
       c.ep_cold_heat AS ep_cold_heat,
       c.ep_deficiency_excess AS ep_deficiency_excess,
       c.evidence_quote AS evidence_quote,
       matched_sym_items,
       total_core_count,
       all_core_symptoms,
       collect(DISTINCT f.name) AS raw_formulas
"""

SYMPTOM_COOCCURRENCE = """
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


def build_symptom_specificity_query(ascending: bool = False) -> str:
    order_dir = "ASC" if ascending else "DESC"
    return f"""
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