"""
2. 图谱查询层（纯 Cypher）：单药共现集中度、HAS_HERB_INDICATION 与加减演化。
"""

from __future__ import annotations

HERB_SYMPTOM_CONCENTRATION = """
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

HERB_INDICATIONS_SUMMARY = """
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

HERB_INDICATION_DETAILS = """
MATCH (c:Clause)-[r:HAS_HERB_INDICATION]->(h:Herb)
WHERE h.name IN $herbs
RETURN h.name AS herb,
       c.clause_id AS clause_id,
       properties(r) AS indication_props,
       c.evidence_quote AS evidence_quote
ORDER BY h.name, c.clause_id
LIMIT $limit
"""

HERB_MODIFICATIONS = """
MATCH (f:Formula)-[r:ADDED_HERB|REMOVED_HERB]->(h:Herb)
WHERE h.name IN $herbs
RETURN h.name AS herb,
       type(r) AS change_type,
       f.name AS raw_formula,
       properties(r) AS rel_props
ORDER BY h.name, change_type, f.name
LIMIT $limit
"""