"""
2. 图谱查询层（纯 Cypher）：RuleBranch 禁忌红线与 Mistreatment 误治链。
"""

from __future__ import annotations

LAYER_B_WARNINGS_BY_CLAUSES = """
MATCH (c:Clause)
WHERE c.clause_id IN $clause_ids
OPTIONAL MATCH (c)-[*1..2]->(rb:RuleBranch)
WHERE rb.forbidden_action IS NOT NULL AND rb.forbidden_action <> ''
WITH c, collect(DISTINCT rb.forbidden_action) AS forbidden_actions

OPTIONAL MATCH (c)-[:HAS_MISTREATMENT]->(m:Mistreatment)
OPTIONAL MATCH (m)-[]->(s:Symptom)
WITH c, forbidden_actions, m, collect(DISTINCT s.name) AS post_symptoms
WITH c, forbidden_actions,
     collect(DISTINCT CASE
       WHEN m IS NOT NULL THEN {
         from_state: m.from_state,
         mis_action: m.mis_action,
         to_state_formula: m.to_state_formula,
         clinical_warning: m.clinical_warning,
         post_symptoms: post_symptoms
       }
     END) AS mistreatments

RETURN c.book AS book,
       c.clause_id AS clause_id,
       forbidden_actions,
       mistreatments
ORDER BY c.clause_id
"""

CONTRAINDICATION_AND_MISTREATMENT = """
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

SEARCH_MISTREATMENT_BY_SYMPTOMS = """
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