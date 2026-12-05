"""
3. 业务编排层：高阶图谱知识发现与临床分析服务（单药差分、撞脸方、高信息增益词、误治黑洞、枢纽方）。
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from huxishu_app.db import Neo4jClient
from huxishu_app.domain.normalizer import clean_indication_label, split_and_clean_formulas
from huxishu_app.domain.safety_checker import PURE_COLD_TAGS, PURE_HEAT_TAGS

MISTREATMENT_CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("误用攻下法（误下/巴豆/承气）", ("下", "攻", "巴豆", "承气", "丸药")),
    ("误用发汗法（误汗/麻黄/重发汗）", ("汗", "麻黄", "发表", "解表")),
    ("误用火攻/烧针/温针/灸", ("火", "烧针", "温针", "灸", "熨")),
    ("误用吐法", ("吐",)),
    ("误用温补/固涩/热药", ("温", "热药", "附子", "干姜", "固涩", "收敛", "桃花汤", "四逆", "理中")),
    ("误用寒凉/清热/利水", ("寒凉", "清热", "利小便", "利水", "水噀", "冷水")),
]

CHAIN_MISTREATMENT_KEYWORDS: tuple[str, ...] = ("复", "再", "又", "先", "后", "更", "反", "重")


def classify_mistreatment_action(raw_action: str) -> list[str]:
    matched = [cat for cat, kws in MISTREATMENT_CATEGORY_RULES if any(kw in raw_action for kw in kws)]
    return matched or ["其他误治"]


class AnalyticsService:
    """基于 huxishu Neo4j 图谱的高阶数据分析服务。"""

    def __init__(self, db: Neo4jClient | None = None) -> None:
        self.db = db or Neo4jClient()

    def analyze_single_herb_diff(
        self, min_base_herbs: int = 2, limit: int = 15
    ) -> list[dict[str, Any]]:
        cypher = """
        MATCH (f:Formula)<-[:RECOMMENDS_FORMULA]-(c:Clause)
        WHERE f.name IS NOT NULL AND NOT f.name CONTAINS '；'
        OPTIONAL MATCH (c)-[:USES_HERB]->(h:Herb)
        WITH f, collect(DISTINCT c) AS clauses, collect(DISTINCT h.name) AS herbs
        UNWIND clauses AS c
        OPTIONAL MATCH (c)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s:Symptom)
        WITH f.name AS formula,
             herbs,
             collect(DISTINCT s.name) AS core_symptoms
        WHERE size(herbs) >= $min_base_herbs AND size(core_symptoms) > 0
        RETURN formula, herbs, core_symptoms
        """
        formula_rows = self.db.query(cypher, {"min_base_herbs": min_base_herbs})

        ind_rows = self.db.query(
            """
            MATCH (:Clause)-[r:HAS_HERB_INDICATION]->(h:Herb)
            WHERE r.indication IS NOT NULL AND r.indication <> ''
            RETURN h.name AS herb, collect(DISTINCT r.indication) AS raw_indications
            """
        )
        herb_ind_map: dict[str, list[str]] = {
            r["herb"]: list(
                dict.fromkeys(clean_indication_label(x, normalize=True) for x in r["raw_indications"])
            )[:5]
            for r in ind_rows
        }

        formulas = [
            {"name": r["formula"], "herbs": set(r["herbs"]), "symptoms": set(r["core_symptoms"])}
            for r in formula_rows
        ]

        diff_results: list[dict[str, Any]] = []
        n = len(formulas)
        for i in range(n):
            f_base = formulas[i]
            for j in range(n):
                if i == j:
                    continue
                f_ext = formulas[j]
                if len(f_ext["herbs"]) - len(f_base["herbs"]) != 1:
                    continue
                if not f_base["herbs"].issubset(f_ext["herbs"]):
                    continue

                added_herb = next(iter(f_ext["herbs"] - f_base["herbs"]))
                added_symptoms = sorted(f_ext["symptoms"] - f_base["symptoms"])
                if not added_symptoms:
                    continue

                diff_results.append(
                    {
                        "base_formula": f_base["name"],
                        "extended_formula": f_ext["name"],
                        "added_herb": added_herb,
                        "herb_count_change": f"{len(f_base['herbs'])} -> {len(f_ext['herbs'])}",
                        "shared_symptoms": sorted(f_base["symptoms"] & f_ext["symptoms"])[:6],
                        "added_symptoms": added_symptoms[:8],
                        "removed_symptoms": sorted(f_base["symptoms"] - f_ext["symptoms"])[:5],
                        "hu_explicit_indications": herb_ind_map.get(added_herb, ["图谱暂未标注显式指征"]),
                    }
                )

        diff_results.sort(
            key=lambda x: (len(x["shared_symptoms"]), len(x["added_symptoms"]), x["added_herb"]),
            reverse=True,
        )
        return diff_results[:limit]

    def find_lookalike_conflicting_formulas(
        self, min_shared_symptoms: int = 2, limit: int = 15
    ) -> list[dict[str, Any]]:
        cypher = """
        MATCH (f:Formula)<-[:RECOMMENDS_FORMULA]-(c:Clause)
        WHERE f.name IS NOT NULL AND NOT f.name CONTAINS '；'
        WITH f,
             collect(DISTINCT c) AS clauses,
             collect(DISTINCT c.ep_position) AS positions,
             collect(DISTINCT c.ep_cold_heat) AS cold_heats
        UNWIND clauses AS c
        OPTIONAL MATCH (c)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s:Symptom)
        WITH f, clauses, positions, cold_heats, collect(DISTINCT s.name) AS core_symptoms
        UNWIND clauses AS c
        OPTIONAL MATCH (c)-[*1..2]->(rb:RuleBranch)
        WHERE rb.forbidden_action IS NOT NULL AND rb.forbidden_action <> ''
        WITH f.name AS formula,
             positions,
             cold_heats,
             core_symptoms,
             collect(DISTINCT rb.forbidden_action) AS forbidden_actions
        WHERE size(core_symptoms) >= $min_shared
        RETURN formula, positions, cold_heats, core_symptoms, forbidden_actions
        """
        rows = self.db.query(cypher, {"min_shared": min_shared_symptoms})

        profiles = []
        for r in rows:
            ch_set = {x for x in (r["cold_heats"] or []) if x}
            pos_set = {x for x in (r["positions"] or []) if x}
            profiles.append(
                {
                    "name": r["formula"],
                    "positions": pos_set,
                    "is_pure_cold": bool(ch_set & PURE_COLD_TAGS) and not bool(ch_set & PURE_HEAT_TAGS),
                    "is_pure_heat": bool(ch_set & PURE_HEAT_TAGS) and not bool(ch_set & PURE_COLD_TAGS),
                    "symptoms": set(r["core_symptoms"]),
                    "forbids": [x for x in (r["forbidden_actions"] or []) if x],
                }
            )

        pairs: list[dict[str, Any]] = []
        n = len(profiles)
        for i in range(n):
            p1 = profiles[i]
            for j in range(i + 1, n):
                p2 = profiles[j]
                shared = p1["symptoms"] & p2["symptoms"]
                if len(shared) < min_shared_symptoms:
                    continue

                direct_forbid_notes = [
                    f"{p1['name']}条文禁【{p2['name']}】: {fb}" for fb in p1["forbids"] if p2["name"] in fb
                ] + [
                    f"{p2['name']}条文禁【{p1['name']}】: {fb}" for fb in p2["forbids"] if p1["name"] in fb
                ]
                opposite_cold_heat = (p1["is_pure_cold"] and p2["is_pure_heat"]) or (
                    p1["is_pure_heat"] and p2["is_pure_cold"]
                )
                same_pos = bool(p1["positions"] & p2["positions"])

                if not direct_forbid_notes and not (opposite_cold_heat and same_pos):
                    continue

                union_size = len(p1["symptoms"] | p2["symptoms"])
                conflict_type = []
                if direct_forbid_notes:
                    conflict_type.append("明文红线点名互斥")
                if opposite_cold_heat and same_pos:
                    conflict_type.append(f"同病位({sorted(p1['positions'] & p2['positions'])})寒热相反")

                pairs.append(
                    {
                        "formula_a": p1["name"],
                        "formula_b": p2["name"],
                        "conflict_type": " + ".join(conflict_type),
                        "shared_count": len(shared),
                        "jaccard": round(len(shared) / union_size, 3) if union_size else 0.0,
                        "shared_symptoms": sorted(shared)[:6],
                        "a_only_clues": sorted(p1["symptoms"] - p2["symptoms"])[:5],
                        "b_only_clues": sorted(p2["symptoms"] - p1["symptoms"])[:5],
                        "direct_forbid_notes": direct_forbid_notes[:2],
                    }
                )

        pairs.sort(
            key=lambda x: (bool(x["direct_forbid_notes"]), x["shared_count"], x["jaccard"]),
            reverse=True,
        )
        return pairs[:limit]

    def rank_high_info_gain_symptoms(self, limit: int = 20) -> list[dict[str, Any]]:
        cypher = """
        MATCH (c:Clause)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s:Symptom)
        OPTIONAL MATCH (c)-[*1..2]->(rb:RuleBranch)
        WHERE rb.forbidden_action IS NOT NULL AND rb.forbidden_action <> ''
        WITH s, c, count(DISTINCT rb) AS rb_cnt
        OPTIONAL MATCH (c)-[:HAS_MISTREATMENT]->(m:Mistreatment)
        WITH s, c, rb_cnt, count(DISTINCT m) AS mis_cnt
        RETURN s.name AS symptom,
               count(DISTINCT c) AS total_clauses,
               sum(CASE WHEN rb_cnt > 0 THEN 1 ELSE 0 END) AS forbid_clauses,
               sum(CASE WHEN mis_cnt > 0 THEN 1 ELSE 0 END) AS mistreat_clauses,
               collect(DISTINCT c.ep_cold_heat) AS cold_heats,
               collect(DISTINCT c.ep_position) AS positions
        """
        rows = self.db.query(cypher)
        ranked: list[dict[str, Any]] = []
        for r in rows:
            total_c = int(r["total_clauses"] or 0)
            if total_c < 3:
                continue
            forbid_c = int(r["forbid_clauses"] or 0)
            mis_c = int(r["mistreat_clauses"] or 0)
            ch_list = sorted({x for x in (r["cold_heats"] or []) if x})
            pos_list = sorted({x for x in (r["positions"] or []) if x})
            ranked.append(
                {
                    "symptom": r["symptom"],
                    "info_gain_score": round(
                        forbid_c * 2.0 + mis_c * 1.5 + len(ch_list) * 3.0 + len(pos_list) * 2.0, 2
                    ),
                    "total_clauses": total_c,
                    "forbid_clauses": forbid_c,
                    "mistreat_clauses": mis_c,
                    "cold_heat_span": ch_list,
                    "position_span": pos_list,
                }
            )
        ranked.sort(key=lambda x: (x["info_gain_score"], x["total_clauses"]), reverse=True)
        return ranked[:limit]

    def analyze_mistreatment_network(self, top_k: int = 10) -> dict[str, Any]:
        cypher = """
        MATCH (c:Clause)-[:HAS_MISTREATMENT]->(m:Mistreatment)
        RETURN c.book AS book,
               c.clause_id AS clause_id,
               m.from_state AS from_state,
               m.mis_action AS mis_action,
               m.to_state_formula AS raw_rescue_formula,
               m.clinical_warning AS clinical_warning
        """
        rows = self.db.query(cypher)

        category_counter: Counter[str] = Counter()
        rescue_counter: Counter[str] = Counter()
        clause_mis_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        chained_cases: list[dict[str, Any]] = []

        for r in rows:
            action = (r.get("mis_action") or "").strip()
            if action:
                for cat in classify_mistreatment_action(action):
                    category_counter[cat] += 1

            rescues = split_and_clean_formulas([r.get("raw_rescue_formula")])
            for fm in rescues:
                if len(fm) <= 12:
                    rescue_counter[fm] += 1

            cid = r.get("clause_id") or "未知条文"
            clause_mis_map[cid].append(r)

            cats = classify_mistreatment_action(action) if action else []
            if action and (
                len(cats) >= 2
                or (any(kw in action for kw in CHAIN_MISTREATMENT_KEYWORDS) and len(action) >= 6)
            ):
                chained_cases.append(
                    {
                        "clause_id": cid,
                        "book": r.get("book"),
                        "mis_action": action,
                        "categories": cats,
                        "rescue_formulas": rescues,
                    }
                )

        multi_branch_clauses = sorted(
            [
                {"clause_id": cid, "mistreatment_branches": len(items)}
                for cid, items in clause_mis_map.items()
                if len(items) >= 3
            ],
            key=lambda x: x["mistreatment_branches"],
            reverse=True,
        )

        return {
            "total_mistreatment_nodes": len(rows),
            "mis_action_black_holes": category_counter.most_common(top_k),
            "top_rescue_formulas": rescue_counter.most_common(top_k),
            "multi_branch_clauses": multi_branch_clauses[:top_k],
            "chained_mistreatments": chained_cases[:top_k],
        }

    def find_super_hub_formulas(self, limit: int = 12) -> list[dict[str, Any]]:
        cypher = """
        MATCH (f:Formula)<-[:RECOMMENDS_FORMULA]-(c:Clause)
        WHERE f.name IS NOT NULL AND NOT f.name CONTAINS '；'
        RETURN f.name AS formula,
               collect(DISTINCT c.clause_id) AS clause_ids,
               collect(DISTINCT c.book) AS books,
               collect(DISTINCT c.ep_position) AS positions,
               collect(DISTINCT c.ep_cold_heat) AS cold_heats
        """
        rows = self.db.query(cypher)
        hubs: list[dict[str, Any]] = []
        for r in rows:
            cids = [x for x in (r["clause_ids"] or []) if x]
            books = sorted({x for x in (r["books"] or []) if x})
            positions = sorted({x for x in (r["positions"] or []) if x})
            cold_heats = sorted({x for x in (r["cold_heats"] or []) if x})
            jinkui_chapters = sorted(
                {f"金匮第{m.group(1)}篇" for cid in cids if (m := re.search(r"金匮-(\d+)-", cid))}
            )
            cross_book = any("伤寒" in b for b in books) and any("金匮" in b for b in books)
            hub_score = round(
                len(cids) + (8.0 if cross_book else 0.0) + len(positions) * 2.5 + len(jinkui_chapters) * 3.0,
                1,
            )
            hubs.append(
                {
                    "formula": r["formula"],
                    "hub_score": hub_score,
                    "clause_count": len(cids),
                    "cross_book": cross_book,
                    "positions": positions,
                    "cold_heats": cold_heats,
                    "jinkui_chapter_count": len(jinkui_chapters),
                    "jinkui_chapters": jinkui_chapters[:6],
                }
            )
        hubs.sort(key=lambda x: (x["hub_score"], x["clause_count"]), reverse=True)
        return hubs[:limit]