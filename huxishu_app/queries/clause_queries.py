"""
2. 图谱查询层（纯 Cypher）：八纲漂移、跨书对照、条文与校勘检索。
"""

from __future__ import annotations

SCHEMA_NODE_LABELS = """
MATCH (n)
WITH labels(n) AS node_labels, count(*) AS cnt
RETURN node_labels, cnt
ORDER BY cnt DESC
"""

SCHEMA_CLAUSE_PROPS = """
MATCH (c:Clause)
RETURN keys(c) AS clause_keys,
       collect(DISTINCT c.clause_id)[0..8] AS sample_clause_ids
LIMIT 1
"""

SCHEMA_HERB_RELS = """
MATCH (h:Herb)-[r]-(nbr)
RETURN labels(nbr) AS neighbor_labels,
       type(r) AS rel_type,
       CASE WHEN startNode(r) = h THEN 'Herb->Neighbor' ELSE 'Neighbor->Herb' END AS direction,
       count(*) AS cnt
ORDER BY cnt DESC
"""

FORMULA_EIGHT_PRINCIPLES = """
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

MULTI_CLAUSE_FORMULAS = """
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

CROSS_BOOK_FORMULAS = """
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

CLAUSE_ACADEMIC_NOTES = """
MATCH (c:Clause)
WHERE c.clause_id IN $cids
OPTIONAL MATCH (c)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s:Symptom)
RETURN c.clause_id AS clause_id,
       c.evidence_quote AS evidence_quote,
       c.inherited_context AS inherited_context,
       c.textual_criticism AS textual_criticism,
       collect(DISTINCT s.name) AS all_core_symptoms
"""