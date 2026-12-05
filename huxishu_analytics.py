"""
胡希恕六经八纲方证图谱 —— 第二阶段：高阶知识发现与临床分析模块

包含 5 大分析能力：
  1. 差 1 味药的父子方剂症状差分（数学化提纯单味“药证” + 印证胡老显式指征）
  2. 高危“撞脸方”排查（症状高度重叠，但寒热互斥或存在直接禁忌红线）
  3. 量化“高信息增益”临床问诊权重（鉴别诊断与避坑必问症状榜）
  4. 误治多米诺骨牌网络（高危误治黑洞、万能救逆方、多步连环误治）
  5. 跨书/跨病位“超级枢纽方” & 省文继承/校勘排雷子图探针

运行方式：
    python huxishu_analytics.py
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from huxishu_graph_service import (
    HuXishuGraphService,
    clean_indication_label,
    split_and_clean_formulas,
)


PURE_COLD_TAGS: set[str] = {"寒", "虚寒", "里寒", "表寒"}
PURE_HEAT_TAGS: set[str] = {"热", "实热", "里热", "阳明热", "潮热"}

# 常见误治动作归类关键词（用于把零散的误治描述归并成“误治黑洞”大类）
MISTREATMENT_CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("误用攻下法（误下/巴豆/承气）", ("下", "攻", "巴豆", "承气", "丸药")),
    ("误用发汗法（误汗/麻黄/重发汗）", ("汗", "麻黄", "发表", "解表")),
    ("误用火攻/烧针/温针/灸", ("火", "烧针", "温针", "灸", "熨")),
    ("误用吐法", ("吐",)),
    ("误用温补/固涩/热药", ("温", "热药", "附子", "干姜", "固涩", "收敛", "桃花汤", "四逆", "理中")),
    ("误用寒凉/清热/利水", ("寒凉", "清热", "利小便", "利水", "水噀", "冷水")),
]

# 连环误治（多步恶化）文本特征词
CHAIN_MISTREATMENT_KEYWORDS: tuple[str, ...] = ("复", "再", "又", "先", "后", "更", "反", "重")


def classify_mistreatment_action(raw_action: str) -> list[str]:
    """将单条误治动作描述映射到标准误治大类（一条连环误治可能同时命中多个大类）。"""
    matched: list[str] = []
    for cat_name, kws in MISTREATMENT_CATEGORY_RULES:
        if any(kw in raw_action for kw in kws):
            matched.append(cat_name)
    return matched or ["其他误治"]


class HuXishuAnalytics:
    """基于 huxishu Neo4j 图谱的高阶数据分析引擎。"""

    def __init__(self, service: HuXishuGraphService) -> None:
        self.svc = service

    # ==========================================================================
    # 分析 1：差 1 味药的父子方剂症状差分（数学化提纯单味“药证”）
    # ==========================================================================
    def analyze_single_herb_diff(
        self, min_base_herbs: int = 2, limit: int = 15
    ) -> list[dict[str, Any]]:
        """
        核心思想：
          1. 从图谱拉取每首独立方剂的【药味集合】和【CORE 核心症状集合】。
          2. 在 Python 中做集合运算：找出满足 base_herbs ⊂ ext_herbs 且相差正好 1 味药的父子方剂对。
          3. 对两者的核心症状做差集（ext_syms - base_syms），数学化推导出“多出这 1 味药对应的增量症状”。
          4. 同时拉出胡老在 HAS_HERB_INDICATION 里对该药的显式定性，方便人工交叉校验。
        """
        # 分两次 OPTIONAL MATCH + WITH，防止 Herb 与 Symptom 产生笛卡尔积爆炸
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
        formula_rows = self.svc._query(cypher, {"min_base_herbs": min_base_herbs})

        # 拉取胡老的显式单药指征，做成字典 herb -> [清洗后的指征标签]
        ind_rows = self.svc._query(
            """
            MATCH (:Clause)-[r:HAS_HERB_INDICATION]->(h:Herb)
            WHERE r.indication IS NOT NULL AND r.indication <> ''
            RETURN h.name AS herb, collect(DISTINCT r.indication) AS raw_indications
            """
        )
        herb_ind_map: dict[str, list[str]] = {}
        for r in ind_rows:
            cleaned = list(
                dict.fromkeys(
                    clean_indication_label(x, normalize=True) for x in r["raw_indications"]
                )
            )
            herb_ind_map[r["herb"]] = cleaned[:5]

        # 预处理成集合结构，方便高效做子集与差集运算
        formulas = [
            {
                "name": r["formula"],
                "herbs": set(r["herbs"]),
                "symptoms": set(r["core_symptoms"]),
            }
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
                # 严格要求：子方药味数比父方正好少 1，且是真子集
                if len(f_ext["herbs"]) - len(f_base["herbs"]) != 1:
                    continue
                if not f_base["herbs"].issubset(f_ext["herbs"]):
                    continue

                added_herb = next(iter(f_ext["herbs"] - f_base["herbs"]))
                added_symptoms = sorted(f_ext["symptoms"] - f_base["symptoms"])
                removed_symptoms = sorted(f_base["symptoms"] - f_ext["symptoms"])
                shared_symptoms = sorted(f_base["symptoms"] & f_ext["symptoms"])

                # 只保留确实产生了“增量症状”的差分对，更有药证分析价值
                if not added_symptoms:
                    continue

                diff_results.append(
                    {
                        "base_formula": f_base["name"],
                        "extended_formula": f_ext["name"],
                        "added_herb": added_herb,
                        "herb_count_change": f"{len(f_base['herbs'])} -> {len(f_ext['herbs'])}",
                        "shared_symptoms": shared_symptoms[:6],
                        "added_symptoms": added_symptoms[:8],
                        "removed_symptoms": removed_symptoms[:5],
                        "hu_explicit_indications": herb_ind_map.get(added_herb, ["图谱暂未标注显式指征"]),
                    }
                )

        # 排序逻辑：优先展示“共享症多（说明确实是同源父子方）”且“增量症状明确”的组合
        diff_results.sort(
            key=lambda x: (len(x["shared_symptoms"]), len(x["added_symptoms"]), x["added_herb"]),
            reverse=True,
        )
        return diff_results[:limit]

    # ==========================================================================
    # 分析 2：高危“撞脸方”排查（共享症状多，但寒热或禁忌互斥）
    # ==========================================================================
    def find_lookalike_conflicting_formulas(
        self, min_shared_symptoms: int = 2, limit: int = 15
    ) -> list[dict[str, Any]]:
        """
        核心思想：
          找出共享至少 min_shared_symptoms 个核心症状，但满足以下任一高危条件的方剂对：
            条件 A（直接红线互斥）：一方所属条文的 RuleBranch.forbidden_action 中直接点名禁用另一方；
            条件 B（同位寒热互斥）：两方病位有交集，且一方偏纯寒、另一方偏纯热（临床极易用反）。
        """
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
        rows = self.svc._query(cypher, {"min_shared": min_shared_symptoms})

        profiles = []
        for r in rows:
            ch_set = {x for x in (r["cold_heats"] or []) if x}
            pos_set = {x for x in (r["positions"] or []) if x}
            profiles.append(
                {
                    "name": r["formula"],
                    "positions": pos_set,
                    "cold_heats": ch_set,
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

                # 检查条件 A：直接点名禁用
                direct_forbid_notes: list[str] = []
                for fb in p1["forbids"]:
                    if p2["name"] in fb:
                        direct_forbid_notes.append(f"{p1['name']}条文禁【{p2['name']}】: {fb}")
                for fb in p2["forbids"]:
                    if p1["name"] in fb:
                        direct_forbid_notes.append(f"{p2['name']}条文禁【{p1['name']}】: {fb}")

                # 检查条件 B：寒热完全相反（且病位有交集或同属里/表）
                opposite_cold_heat = (p1["is_pure_cold"] and p2["is_pure_heat"]) or (
                    p1["is_pure_heat"] and p2["is_pure_cold"]
                )
                same_pos = bool(p1["positions"] & p2["positions"])

                if not direct_forbid_notes and not (opposite_cold_heat and same_pos):
                    continue

                union_size = len(p1["symptoms"] | p2["symptoms"])
                jaccard = round(len(shared) / union_size, 3) if union_size else 0.0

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
                        "jaccard": jaccard,
                        "shared_symptoms": sorted(shared)[:6],
                        "a_only_clues": sorted(p1["symptoms"] - p2["symptoms"])[:5],
                        "b_only_clues": sorted(p2["symptoms"] - p1["symptoms"])[:5],
                        "direct_forbid_notes": direct_forbid_notes[:2],
                    }
                )

        # 优先排“直接点名禁用”，再按共享症状数和相似度降序
        pairs.sort(
            key=lambda x: (bool(x["direct_forbid_notes"]), x["shared_count"], x["jaccard"]),
            reverse=True,
        )
        return pairs[:limit]

    # ==========================================================================
    # 分析 3：量化“临床问诊权重”（高信息增益必问症状榜）
    # ==========================================================================
    def rank_high_info_gain_symptoms(self, limit: int = 20) -> list[dict[str, Any]]:
        """
        核心思想：
          什么样的症状在临床问诊时最值得先问？
          1. 频频出现在带“禁忌红线 (RuleBranch)”的条文里（问错就会踩坑）；
          2. 频频出现在带“误治链条 (Mistreatment)”的条文里（临床最易误治的节点）；
          3. 同时横跨多种寒热属性（如寒、热、寒热错杂）和多个病位（一问就能帮系统切分八纲大类）。
        """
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
        rows = self.svc._query(cypher)

        ranked: list[dict[str, Any]] = []
        for r in rows:
            total_c = int(r["total_clauses"] or 0)
            if total_c < 3:
                continue  # 过滤只出现 1~2 次的极僻词，聚焦高频鉴别问诊节点

            forbid_c = int(r["forbid_clauses"] or 0)
            mis_c = int(r["mistreat_clauses"] or 0)
            ch_list = sorted({x for x in (r["cold_heats"] or []) if x})
            pos_list = sorted({x for x in (r["positions"] or []) if x})

            # 信息增益综合分：禁忌高发权重(2.0) + 误治高发权重(1.5) + 八纲分叉广度奖励
            info_gain = round(
                forbid_c * 2.0 + mis_c * 1.5 + len(ch_list) * 3.0 + len(pos_list) * 2.0,
                2,
            )

            ranked.append(
                {
                    "symptom": r["symptom"],
                    "info_gain_score": info_gain,
                    "total_clauses": total_c,
                    "forbid_clauses": forbid_c,
                    "mistreat_clauses": mis_c,
                    "cold_heat_span": ch_list,
                    "position_span": pos_list,
                }
            )

        ranked.sort(key=lambda x: (x["info_gain_score"], x["total_clauses"]), reverse=True)
        return ranked[:limit]

    # ==========================================================================
    # 分析 4：误治多米诺骨牌网络（高危误治黑洞 / 万能救逆方 / 连环误治）
    # ==========================================================================
    def analyze_mistreatment_network(self, top_k: int = 10) -> dict[str, Any]:
        """
        统计全库 Mistreatment 节点，输出：
          - mis_action_categories: 按大类汇总的“高危误治黑洞”（如误下、误汗、火攻各占多少条）
          - top_rescue_formulas:   出场频率最高的“万能救逆方”
          - chained_mistreatments: 存在多步连环误治（如“先发汗，复下之”）的高危条文
        """
        cypher = """
        MATCH (c:Clause)-[:HAS_MISTREATMENT]->(m:Mistreatment)
        RETURN c.book AS book,
               c.clause_id AS clause_id,
               m.from_state AS from_state,
               m.mis_action AS mis_action,
               m.to_state_formula AS raw_rescue_formula,
               m.clinical_warning AS clinical_warning
        """
        rows = self.svc._query(cypher)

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
                # 过滤掉极长的非方名句子描述，聚焦真正的成方名
                if len(fm) <= 12:
                    rescue_counter[fm] += 1

            cid = r.get("clause_id") or "未知条文"
            clause_mis_map[cid].append(r)

            # 检测文本层面明确的“连环误治”（如同时命中 >=2 个误治大类，或带“复/再/先/后”等连环词）
            cats = classify_mistreatment_action(action) if action else []
            has_chain_kw = any(kw in action for kw in CHAIN_MISTREATMENT_KEYWORDS)
            if action and (len(cats) >= 2 or (has_chain_kw and len(action) >= 6)):
                chained_cases.append(
                    {
                        "clause_id": cid,
                        "book": r.get("book"),
                        "mis_action": action,
                        "categories": cats,
                        "rescue_formulas": rescues,
                    }
                )

        # 同时找出挂载了 >= 3 条独立 Mistreatment 分支的“多路径踩坑条文”
        multi_branch_clauses = [
            {"clause_id": cid, "mistreatment_branches": len(items)}
            for cid, items in clause_mis_map.items()
            if len(items) >= 3
        ]
        multi_branch_clauses.sort(key=lambda x: x["mistreatment_branches"], reverse=True)

        return {
            "total_mistreatment_nodes": len(rows),
            "mis_action_black_holes": category_counter.most_common(top_k),
            "top_rescue_formulas": rescue_counter.most_common(top_k),
            "multi_branch_clauses": multi_branch_clauses[:top_k],
            "chained_mistreatments": chained_cases[:top_k],
        }

    # ==========================================================================
    # 分析 5：跨书/跨病位“超级枢纽方” & 省文/校勘排雷子图探针
    # ==========================================================================
    def find_super_hub_formulas(self, limit: int = 12) -> list[dict[str, Any]]:
        """
        挖掘打破《伤寒》《金匮》病名壁垒的“超级枢纽方”：
        综合条文总数、是否跨两书、横跨的病位数量与金匮篇目数（用金匮-XX-YY 篇号估算病种跨度）。
        """
        cypher = """
        MATCH (f:Formula)<-[:RECOMMENDS_FORMULA]-(c:Clause)
        WHERE f.name IS NOT NULL AND NOT f.name CONTAINS '；'
        RETURN f.name AS formula,
               collect(DISTINCT c.clause_id) AS clause_ids,
               collect(DISTINCT c.book) AS books,
               collect(DISTINCT c.ep_position) AS positions,
               collect(DISTINCT c.ep_cold_heat) AS cold_heats
        """
        rows = self.svc._query(cypher)

        hubs: list[dict[str, Any]] = []
        for r in rows:
            cids = [x for x in (r["clause_ids"] or []) if x]
            books = sorted({x for x in (r["books"] or []) if x})
            positions = sorted({x for x in (r["positions"] or []) if x})
            cold_heats = sorted({x for x in (r["cold_heats"] or []) if x})

            # 从 clause_id 提取金匮篇号（如 '金匮-17-15' -> '金匮第17篇'）估算杂病病种跨度
            jinkui_chapters = sorted(
                {
                    f"金匮第{m.group(1)}篇"
                    for cid in cids
                    if (m := re.search(r"金匮-(\d+)-", cid))
                }
            )
            cross_book = any("伤寒" in b for b in books) and any("金匮" in b for b in books)

            # 枢纽得分：条文数 + 跨书奖励(8) + 病位跨度(2.5) + 金匮篇目跨度(3.0)
            hub_score = round(
                len(cids)
                + (8.0 if cross_book else 0.0)
                + len(positions) * 2.5
                + len(jinkui_chapters) * 3.0,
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

    def inspect_textual_and_inheritance_subgraph(self, limit: int = 8) -> dict[str, Any]:
        """
        安全探针：检查图谱中是否已导入“省文继承链 (inherited_context)”和“校勘排雷 (textual_criticism / TEXTUAL_DEFECT)”。
        如果库里存在对应属性或关系就拉出样本；如果尚未导入则给出清晰提示，绝不报错中断。
        """
        prop_rows = self.svc._query(
            """
            MATCH (c:Clause)
            UNWIND keys(c) AS k
            RETURN collect(DISTINCT k) AS all_clause_keys
            """
        )
        all_keys = prop_rows[0]["all_clause_keys"] if prop_rows else []

        target_keywords = ("inherit", "textual", "critic", "defect", "context")
        matched_keys = [
            k for k in all_keys if any(tk in k.lower() for tk in target_keywords)
        ]

        samples: dict[str, list[dict[str, Any]]] = {}
        for k in matched_keys:
            rows = self.svc._query(
                f"""
                MATCH (c:Clause)
                WHERE c.`{k}` IS NOT NULL AND toString(c.`{k}`) <> ''
                RETURN c.clause_id AS clause_id, c.`{k}` AS value
                ORDER BY c.clause_id
                LIMIT $limit
                """,
                {"limit": limit},
            )
            if rows:
                samples[k] = rows

        return {
            "all_clause_keys": sorted(all_keys),
            "matched_academic_keys": matched_keys,
            "samples": samples,
        }


# ==============================================================================
# 一键运行全套高阶分析并打印清晰报告
# ==============================================================================
if __name__ == "__main__":
    with HuXishuGraphService() as svc:
        analytics = HuXishuAnalytics(svc)

        print("=" * 78)
        print("【分析 1】差 1 味药的父子方剂症状差分（数学化提纯单味药证）")
        print("=" * 78)
        diffs = analytics.analyze_single_herb_diff(min_base_herbs=2, limit=8)
        if not diffs:
            print("  (当前未发现严格差 1 味药且均有核心症的父子方对，可检查 USES_HERB 覆盖度)")
        for d in diffs:
            print(
                f"  * {d['base_formula']} + 【{d['added_herb']}】 -> {d['extended_formula']} "
                f"(药味 {d['herb_count_change']})"
            )
            print(f"    共享症: {d['shared_symptoms']}")
            print(f"    增量症(+): {d['added_symptoms']}")
            print(f"    胡老显式指征印证: {d['hu_explicit_indications']}")

        print("\n" + "=" * 78)
        print("【分析 2】高危“撞脸方”排查（症状重叠但寒热相反 / 明文红线互斥）")
        print("=" * 78)
        for p in analytics.find_lookalike_conflicting_formulas(min_shared_symptoms=2, limit=8):
            print(
                f"  * {p['formula_a']}  <VS>  {p['formula_b']} | 类型: {p['conflict_type']} "
                f"| 共享症({p['shared_count']}): {p['shared_symptoms']}"
            )
            print(f"    鉴别线索 -> {p['formula_a']}独有: {p['a_only_clues']} | {p['formula_b']}独有: {p['b_only_clues']}")
            if p["direct_forbid_notes"]:
                print(f"    [!] 红线依据: {p['direct_forbid_notes']}")

        print("\n" + "=" * 78)
        print("【分析 3】高信息增益临床问诊清单（辅助辨证最应先问的症状）")
        print("=" * 78)
        for s in analytics.rank_high_info_gain_symptoms(limit=12):
            print(
                f"  - {s['symptom']:<8} | 信息增益分: {s['info_gain_score']:<6} "
                f"| 条文数: {s['total_clauses']:<3} | 涉禁忌: {s['forbid_clauses']:<3} "
                f"| 涉误治: {s['mistreat_clauses']:<3} | 跨寒热: {s['cold_heat_span']}"
            )

        print("\n" + "=" * 78)
        print("【分析 4】误治多米诺骨牌网络（高危误治黑洞 & 万能救逆方 & 连环误治）")
        print("=" * 78)
        mis_report = analytics.analyze_mistreatment_network(top_k=8)
        print(f"  全库误治记录总数: {mis_report['total_mistreatment_nodes']}")
        print(f"  高危误治黑洞 Top: {mis_report['mis_action_black_holes']}")
        print(f"  万能救逆方 Top  : {mis_report['top_rescue_formulas']}")
        print(f"  多路径踩坑条文  : {mis_report['multi_branch_clauses'][:5]}")
        print("  典型连环误治样本:")
        for c in mis_report["chained_mistreatments"][:5]:
            print(
                f"    - {c['clause_id']} ({c['book']}) | 误治: {c['mis_action']} "
                f"| 救逆参考: {c['rescue_formulas']}"
            )

        print("\n" + "=" * 78)
        print("【分析 5】跨书/跨病位“超级枢纽方” & 校勘/省文子图探针")
        print("=" * 78)
        for h in analytics.find_super_hub_formulas(limit=8):
            print(
                f"  - {h['formula']:<10} | 枢纽分: {h['hub_score']:<5} | 条文数: {h['clause_count']:<3} "
                f"| 跨两书: {str(h['cross_book']):<5} | 病位: {h['positions']} | 金匮篇目: {h['jinkui_chapters']}"
            )

        probe = analytics.inspect_textual_and_inheritance_subgraph(limit=5)
        print(f"\n  [学术排雷探针] Clause 现有属性键: {probe['all_clause_keys']}")
        print(f"  [学术排雷探针] 命中的省文/校勘键: {probe['matched_academic_keys']}")
        if not probe["matched_academic_keys"]:
            print("  -> 提示：当前 Clause 节点尚未导入 inherited_context / textual_criticism 属性，后续可从原始 JSONL 增量补录。")
        else:
            for k, items in probe["samples"].items():
                print(f"  -> 属性 `{k}` 样本: {items[:3]}")