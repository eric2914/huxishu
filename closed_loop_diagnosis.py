"""
胡希恕六经八纲方证诊断闭环引擎（v2.9.2 贝叶斯双轨并行 + 场景适配 + 方剂级聚合后验版）
完整流水线：
  Step 1: 症状归一化 & 同义词扩展（对齐 symptom_vocab.json 真实节点词）
  Step 2: 跨书模糊召回 -> 否定词反转拦截 -> 专属性封顶 × 方证覆盖度打分
  Step 3: 按病位保底召回 + 提前提取 Layer B 禁忌/误治
  Step 4: 落地胡老合方 3 条铁律：
          - 同病位防互斥
          - Layer B 区分【硬否决】与【同条文条件性红线】（并收紧跨条文误伤）
          - 跨病位按主次权重区分【可以合方】与【必须分先后】
  Step 5: 双轨并行调用 BayesianScorer，输出条文级与方剂级贝叶斯后验概率、
          白盒证据账单（含阴性排除与场景适配折损）及期望熵减动态追问

运行方式：
    python closed_loop_diagnosis.py
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from bayesian_scorer import BayesianScorer
from huxishu_graph_service import HuXishuGraphService, split_and_clean_formulas


# ==============================================================================
# 1. 领域规则字典
# ==============================================================================

SYMPTOM_SYNONYM_MAP: dict[str, list[str]] = {
    "胸胁满": ["胸胁苦满", "胁下硬满", "胁下满"],
    "胁下胀闷": ["胸胁苦满", "胸胁满", "胁下满", "胁下硬满"],
    "心下痞": ["心下痞硬", "心下痞硬而满"],
    "拉肚子": ["下利", "自下利"],
    "大便干": ["大便难", "大便硬", "大便坚", "大便秘结", "燥屎内结"],
    "怕冷": ["恶寒", "恶风"],
    "发烧": ["发热", "潮热"],
    "无发热": ["不发热", "无热", "身无热"],
    "不口渴": ["不渴", "口不渴"],
    "口苦咽干": ["口苦", "咽干"],
    "纳差": ["不欲饮食", "嘿嘿不欲饮食", "不能食", "不欲食"],
    "手足不温": ["四逆", "手足厥冷", "手足厥逆", "四肢厥冷"],
    "手脚凉": ["四逆", "手足厥冷", "手足厥逆", "手足寒"],
    "肚子疼": ["腹痛", "腹中痛", "腹中绞痛"],
    "腹中绞痛": ["腹中痛", "腹中㽲痛", "腹痛"],
    "腹中痛": ["腹中绞痛", "腹中㽲痛"],
    "头晕": ["头冒眩", "头眩", "目眩", "眩冒"],
    "心悸": ["悸", "心下悸", "心动悸"],
    # 针对水饮/外感鼻涕痰咳的真词表对齐
    "流清涕": ["清涕出", "鼻塞流清涕"],
    "流清鼻涕": ["清涕出", "鼻塞流清涕"],
    "有痰": ["吐涎沫", "咳唾涎沫", "咳吐涎沫", "痰饮咳嗽", "心下有水气"],
    "白痰": ["吐涎沫", "咳唾涎沫", "咳吐涎沫", "心下有水气"],
}

NEGATION_PREFIXES: tuple[str, ...] = ("不", "无", "非", "未", "莫", "绝无", "并无", "反不")

PURE_COLD_TAGS: set[str] = {"寒", "虚寒", "里寒", "表寒"}
PURE_HEAT_TAGS: set[str] = {"热", "实热", "里热", "阳明热", "潮热"}

CORE_POSITIONS: tuple[str, ...] = ("表", "半表半里", "里")

# 真表证校验字典：区分“真正的解表发汗证”与“太阳篇水饮/心悸杂病方”
EXTERIOR_RELEASE_FORMULA_KWS: tuple[str, ...] = (
    "桂枝汤",
    "麻黄汤",
    "葛根汤",
    "大青龙汤",
    "小青龙汤",
    "桂枝加葛根汤",
    "桂枝加厚朴杏子汤",
    "桂枝加附子汤",
    "桂枝麻黄各半汤",
    "桂枝二麻黄一汤",
    "桂枝二越婢一汤",
    "越婢汤",
)
EXTERIOR_CORE_SYMPTOMS: tuple[str, ...] = (
    "恶寒",
    "恶风",
    "发热",
    "发热恶寒",
    "头痛",
    "头项强痛",
    "身疼痛",
    "身体疼痛",
    "脉浮",
    "项背强几几",
    "怕冷",
    "发烧",
)

# 拆细发汗法：区分“峻汗法（麻黄类）”与“解肌法（桂枝类）”
THERAPY_VETO_RULES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "攻下法": (
        ("不可下", "不可用下法", "严禁再次攻下", "禁下", "不可攻下"),
        ("承气汤", "大柴胡汤", "抵当汤", "十枣汤", "大陷胸汤"),
    ),
    "峻汗法(麻黄类)": (
        ("不可发汗", "禁用发汗", "禁止发汗", "禁汗", "忌用麻黄", "不可用麻黄", "不可发汗解表"),
        ("麻黄汤", "大青龙汤", "小青龙汤", "葛根汤"),
    ),
    "解表法(桂枝类)": (
        ("禁与桂枝", "禁用桂枝", "不可发汗解表", "任何发汗法", "桂枝汤等发汗"),
        ("桂枝汤", "桂枝加葛根汤", "桂枝加厚朴杏子汤"),
    ),
    "温补/固涩法": (
        ("不可再用温阳", "禁用温中", "禁温补", "禁用桃花汤", "忌用理中", "四逆辈"),
        ("四逆汤", "理中丸", "附子汤", "真武汤", "桃花汤", "白通汤"),
    ),
    "利小便法": (
        ("禁用利小便", "不可再用利小便"),
        ("五苓散", "猪苓汤", "茯苓甘草汤"),
    ),
}


def normalize_symptom_text(text: str) -> str:
    """去除括号及内部补充说明、多余空白，便于做变体对齐。"""
    no_paren = re.sub(r"[（(][^）)]*[）)]", "", text)
    return re.sub(r"\s+", "", no_paren).strip()


def expand_input_symptoms(raw_symptoms: list[str]) -> tuple[list[str], list[str]]:
    """清洗并扩展输入症状，返回 (精确/同义词表, 归一化模糊词表)。"""
    exact_terms: list[str] = []
    seen: set[str] = set()

    for raw in raw_symptoms:
        s = raw.strip()
        if not s:
            continue
        if s not in seen:
            seen.add(s)
            exact_terms.append(s)
        for syn in SYMPTOM_SYNONYM_MAP.get(s, []):
            if syn not in seen:
                seen.add(syn)
                exact_terms.append(syn)

    norm_terms = [normalize_symptom_text(t) for t in exact_terms if normalize_symptom_text(t)]
    return exact_terms, norm_terms


def _has_negation_before(text: str, sub: str) -> bool:
    """检查子串 sub 在 text 中是否全部紧跟在否定词后（如 '不恶寒'）。"""
    start = 0
    found_positive = False
    while True:
        idx = text.find(sub, start)
        if idx == -1:
            break
        prefix_window = text[max(0, idx - 2) : idx]
        is_neg = any(prefix_window.endswith(neg) for neg in NEGATION_PREFIXES)
        if not is_neg:
            found_positive = True
            break
        start = idx + len(sub)
    return not found_positive


def find_valid_matching_terms(
    symptom_name: str, exact_terms: list[str], norm_terms: list[str]
) -> tuple[bool, list[str]]:
    """否定词反转拦截：校验图谱症状与输入词表是否语义一致。"""
    if symptom_name in exact_terms:
        return True, [symptom_name]

    valid_terms: list[str] = []
    all_candidates = list(dict.fromkeys(exact_terms + norm_terms))

    for term in all_candidates:
        if not term:
            continue
        term_is_negated = term.startswith(NEGATION_PREFIXES)
        sym_is_negated = symptom_name.startswith(NEGATION_PREFIXES)

        if term in symptom_name:
            if not term_is_negated and _has_negation_before(symptom_name, term):
                continue
            valid_terms.append(term)
        elif symptom_name in term:
            if term_is_negated != sym_is_negated:
                continue
            valid_terms.append(term)

    return False, valid_terms


class ClosedLoopDiagnosisEngine:
    """胡希恕经方闭环辨证引擎（v2.9.2 贝叶斯双轨并行 + 场景适配 + 方剂级聚合后验版）。"""

    def __init__(self, service: HuXishuGraphService) -> None:
        self.svc = service
        self._symptom_formula_count_cache: dict[str, int] | None = None
        self._bayesian_bg_stats_cache: dict[str, Any] | None = None
        self.bayesian_scorer = BayesianScorer()

    def _get_symptom_formula_counts(self) -> dict[str, int]:
        """统计全库每个 CORE 症状关联了多少首方剂，作为专属性权重的分母。"""
        if self._symptom_formula_count_cache is None:
            rows = self.svc._query(
                """
                MATCH (f:Formula)<-[:RECOMMENDS_FORMULA]-(:Clause)-[:HAS_SYMPTOM {necessity: 'CORE'}]->(s:Symptom)
                WHERE f.name IS NOT NULL AND NOT f.name CONTAINS '；'
                RETURN s.name AS sym_name, count(DISTINCT f) AS formula_count
                """
            )
            self._symptom_formula_count_cache = {
                r["sym_name"]: max(int(r["formula_count"] or 1), 1) for r in rows
            }
        return self._symptom_formula_count_cache

    def _get_bayesian_bg_stats(self) -> dict[str, Any]:
        """统计全库有方条文总数与各症状出现的条文频次，供贝叶斯背景概率使用。"""
        if self._bayesian_bg_stats_cache is None:
            total_rows = self.svc._query(
                """
                MATCH (c:Clause)-[:RECOMMENDS_FORMULA]->(f:Formula)
                WHERE f.name IS NOT NULL
                RETURN count(DISTINCT c) AS total_clauses
                """
            )
            total_clauses = int(total_rows[0]["total_clauses"]) if total_rows else 100

            sym_rows = self.svc._query(
                """
                MATCH (c:Clause)-[:HAS_SYMPTOM]->(s:Symptom)
                RETURN s.name AS sym_name, count(DISTINCT c) AS clause_cnt
                """
            )
            self._bayesian_bg_stats_cache = {
                "total_clauses": max(total_clauses, 1),
                "symptom_clause_counts": {
                    r["sym_name"]: int(r["clause_cnt"] or 0) for r in sym_rows
                },
            }
        return self._bayesian_bg_stats_cache

    # ==========================================================================
    # Step 2: 跨书模糊召回 -> 否定词拦截 -> 专属性封顶 × 覆盖度打分
    # ==========================================================================
    def recall_and_score_clauses(self, raw_symptoms: list[str]) -> dict[str, list[dict[str, Any]]]:
        exact_terms, norm_terms = expand_input_symptoms(raw_symptoms)
        if not exact_terms:
            return {"prescription_clauses": [], "warning_only_clauses": []}

        formula_cnt_map = self._get_symptom_formula_counts()

        cypher = """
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
        rows = self.svc._query(
            cypher,
            {"exact_list": exact_terms, "norm_list": norm_terms},
        )

        prescription_clauses: list[dict[str, Any]] = []
        warning_only_clauses: list[dict[str, Any]] = []

        for r in rows:
            formulas = split_and_clean_formulas(r.pop("raw_formulas", []))
            sym_items = r.pop("matched_sym_items", [])
            total_core = int(r.get("total_core_count") or 0)

            matched_names: list[str] = []
            matched_sym_details: list[dict[str, Any]] = []
            hit_core_count = 0
            specificity_score = 0.0

            for item in sym_items:
                sname = item.get("symptom")
                if not sname or sname in matched_names:
                    continue

                is_exact, valid_input_terms = find_valid_matching_terms(
                    sname, exact_terms, norm_terms
                )
                if not valid_input_terms:
                    continue

                matched_names.append(sname)
                matched_sym_details.append(
                    {"symptom": sname, "necessity": item.get("necessity")}
                )
                is_core = item.get("necessity") == "CORE"
                if is_core:
                    hit_core_count += 1

                node_weight = 1.0 / formula_cnt_map.get(sname, 1)

                if is_exact:
                    base_weight = node_weight
                    match_mult = 1.2
                else:
                    known_input_weights = [
                        1.0 / formula_cnt_map[t]
                        for t in valid_input_terms
                        if t in formula_cnt_map
                    ]
                    base_weight = (
                        min(node_weight, max(known_input_weights))
                        if known_input_weights
                        else node_weight
                    )
                    match_mult = 0.5

                necessity_mult = 1.2 if is_core else 0.6
                specificity_score += base_weight * necessity_mult * match_mult

            if not matched_names:
                continue

            if total_core > 0:
                coverage_ratio = min(hit_core_count / total_core, 1.0)
            else:
                coverage_ratio = min(len(matched_names) / max(len(matched_names), 3), 1.0)

            final_score = specificity_score * (0.4 + 0.6 * coverage_ratio)

            r["formulas"] = formulas
            r["matched_symptoms"] = matched_names
            r["matched_sym_details"] = matched_sym_details
            r["hit_core_count"] = hit_core_count
            r["total_core_count"] = total_core
            r["coverage_ratio"] = round(coverage_ratio, 2)
            r["specificity_score"] = round(specificity_score, 4)
            r["final_score"] = round(final_score, 4)

            if formulas:
                prescription_clauses.append(r)
            else:
                warning_only_clauses.append(r)

        sort_key = lambda x: (x["final_score"], x["coverage_ratio"], len(x["matched_symptoms"]))
        prescription_clauses.sort(key=sort_key, reverse=True)
        warning_only_clauses.sort(key=sort_key, reverse=True)

        return {
            "prescription_clauses": prescription_clauses,
            "warning_only_clauses": warning_only_clauses,
        }

    # ==========================================================================
    # Step 3A: 按病位保底召回
    # ==========================================================================
    def select_clauses_for_combination(
        self,
        presc_clauses: list[dict[str, Any]],
        top_clauses: int = 6,
        per_position_k: int = 3,
        min_pos_score: float = 0.05,
    ) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for c in presc_clauses[:top_clauses]:
            cid = c.get("clause_id")
            if cid and cid not in seen_ids:
                seen_ids.add(cid)
                selected.append(c)

        pos_counts: dict[str, int] = defaultdict(int)
        for c in selected:
            pos = (c.get("ep_position") or "").strip()
            if pos in CORE_POSITIONS:
                pos_counts[pos] += 1

        for c in presc_clauses[top_clauses:]:
            pos = (c.get("ep_position") or "").strip()
            if pos not in CORE_POSITIONS:
                continue
            if pos_counts[pos] >= per_position_k:
                continue
            if c["final_score"] < min_pos_score:
                continue
            cid = c.get("clause_id")
            if cid and cid not in seen_ids:
                seen_ids.add(cid)
                selected.append(c)
                pos_counts[pos] += 1

        return selected

    # ==========================================================================
    # Step 3B: Layer B 禁忌红线与误治变证提取
    # ==========================================================================
    def fetch_layer_b_warnings(self, clause_ids: list[str]) -> list[dict[str, Any]]:
        if not clause_ids:
            return []

        cypher = """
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
        rows = self.svc._query(cypher, {"clause_ids": clause_ids})
        alerts: list[dict[str, Any]] = []

        for r in rows:
            raw_mis = [
                item
                for item in (r.get("mistreatments") or [])
                if item
                and (
                    item.get("mis_action")
                    or item.get("clinical_warning")
                    or item.get("to_state_formula")
                )
            ]
            cleaned_mis: list[dict[str, Any]] = []
            for item in raw_mis:
                cleaned_mis.append(
                    {
                        "from_state": item.get("from_state"),
                        "mis_action": item.get("mis_action"),
                        "post_symptoms": [x for x in (item.get("post_symptoms") or []) if x],
                        "rescue_formulas": split_and_clean_formulas([item.get("to_state_formula")]),
                        "clinical_warning": item.get("clinical_warning"),
                    }
                )

            forbidden = [x for x in (r.get("forbidden_actions") or []) if x]
            if forbidden or cleaned_mis:
                alerts.append(
                    {
                        "book": r.get("book"),
                        "clause_id": r.get("clause_id"),
                        "level": "HIGH" if forbidden else "MEDIUM",
                        "forbidden_actions": forbidden,
                        "mistreatment_chains": cleaned_mis,
                    }
                )

        return alerts

    # ==========================================================================
    # Step 4: 落地胡老合方 3 条铁律（真表证校验收紧 + 精准红线校验）
    # ==========================================================================
    def _check_layer_b_veto(
        self,
        candidate_formulas: list[str],
        formula_source_clauses: dict[str, set[str]],
        warnings: list[dict[str, Any]],
        has_true_exterior: bool,
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """
        精准校验 Layer B 红线：
        - 若禁忌词直接出现在该方剂命中的条文（cid in src_clauses），记为【条件性红线】，不直接硬否决。
        - 当存在明确表证主症且召回了解表方向（has_true_exterior）时，跳过跨条文对解表发汗类的误伤否决，
          避免无关条文中的“不可用麻黄发汗/不可发汗解表”误伤表实证候选方。
        """
        hard_vetoed: list[dict[str, str]] = []
        conditional_warnings: list[dict[str, str]] = []
        seen_hard: set[tuple[str, str]] = set()
        seen_cond: set[tuple[str, str]] = set()

        for formula in candidate_formulas:
            src_clauses = formula_source_clauses.get(formula, set())
            for therapy_name, (forbid_kws, formula_kws) in THERAPY_VETO_RULES.items():
                if not any(fk in formula for fk in formula_kws):
                    continue

                for w in warnings:
                    cid = w.get("clause_id", "")
                    for forbid_text in w.get("forbidden_actions", []):
                        if not any(bk in forbid_text for bk in forbid_kws):
                            continue

                        record = {
                            "formula": formula,
                            "therapy": therapy_name,
                            "triggered_by_clause": cid,
                            "forbidden_text": forbid_text,
                        }
                        pair = (formula, therapy_name)

                        if cid in src_clauses:
                            if pair not in seen_cond:
                                seen_cond.add(pair)
                                conditional_warnings.append(record)
                        else:
                            is_sweat_therapy = "汗" in therapy_name or "解表" in therapy_name
                            if is_sweat_therapy and has_true_exterior:
                                continue

                            if pair not in seen_hard:
                                seen_hard.add(pair)
                                hard_vetoed.append(record)

        return hard_vetoed, conditional_warnings

    def evaluate_combination_strategy(
        self,
        combination_pool: list[dict[str, Any]],
        warnings: list[dict[str, Any]],
        input_symptoms: list[str] | None = None,
        secondary_pos_ratio: float = 0.25,
    ) -> dict[str, Any]:
        buckets: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "position": "未标病位",
                "total_score": 0.0,
                "formulas": [],
                "formula_sources": defaultdict(set),
                "cold_heat_tags": set(),
                "deficiency_excess_tags": set(),
                "clauses": [],
            }
        )

        for c in combination_pool:
            pos = (c.get("ep_position") or "未标病位").strip()
            ch = (c.get("ep_cold_heat") or "").strip()
            de = (c.get("ep_deficiency_excess") or "").strip()
            cid = c.get("clause_id", "")
            b = buckets[pos]
            b["position"] = pos
            b["total_score"] = round(b["total_score"] + c["final_score"], 4)
            b["clauses"].append(cid)
            if ch:
                b["cold_heat_tags"].add(ch)
            if de:
                b["deficiency_excess_tags"].add(de)
            for fm in c["formulas"]:
                if fm not in b["formulas"]:
                    b["formulas"].append(fm)
                if cid:
                    b["formula_sources"][fm].add(cid)

        sorted_buckets = sorted(buckets.values(), key=lambda x: x["total_score"], reverse=True)
        top_pos_score = sorted_buckets[0]["total_score"] if sorted_buckets else 0.0
        primary_position = sorted_buckets[0]["position"] if sorted_buckets else "未标病位"

        biao_bucket = buckets.get("表")
        biao_has_release_formula = bool(
            biao_bucket
            and any(
                any(kw in fm for kw in EXTERIOR_RELEASE_FORMULA_KWS)
                for fm in biao_bucket["formulas"]
            )
        )
        input_has_exterior_symptom = any(
            any(ext_kw in sym for ext_kw in EXTERIOR_CORE_SYMPTOMS)
            and not sym.strip().startswith(NEGATION_PREFIXES)
            for sym in (input_symptoms or [])
        )
        has_true_exterior = bool(biao_bucket) and (
            input_has_exterior_symptom and biao_has_release_formula
        )

        position_plans: list[dict[str, Any]] = []
        significant_positions: set[str] = set()
        has_significant_unlabeled = False

        for b in sorted_buckets:
            tags = b["cold_heat_tags"]
            has_pure_cold = any(t in PURE_COLD_TAGS for t in tags)
            has_pure_heat = any(t in PURE_HEAT_TAGS for t in tags)
            same_pos_conflict = has_pure_cold and has_pure_heat

            meets_threshold = top_pos_score > 0 and (b["total_score"] / top_pos_score) >= secondary_pos_ratio
            is_significant = meets_threshold and not same_pos_conflict

            if is_significant:
                if b["position"] == "未标病位":
                    has_significant_unlabeled = True
                else:
                    significant_positions.add(b["position"])

            hard_vetoed, cond_warnings = self._check_layer_b_veto(
                b["formulas"][:8],
                b["formula_sources"],
                warnings,
                has_true_exterior=has_true_exterior,
            )
            hard_vetoed_names = {v["formula"] for v in hard_vetoed}
            safe_formulas = [f for f in b["formulas"][:8] if f not in hard_vetoed_names]

            if same_pos_conflict:
                pos_advice = (
                    f"【同病位冲突】{b['position']}位同时召回纯寒与纯热方证，"
                    "不可直接合方，请先辨清本病位寒热真假，或核对是否为寒热错杂专方"
                )
            elif not is_significant:
                pos_advice = f"{b['position']}位得分占比低于 {int(secondary_pos_ratio*100)}%，属于弱关联病位，仅供参考"
            elif b["position"] == "未标病位":
                pos_advice = "高分《金匮》杂病专方（未标六经病位），内部八纲相容，可与主病位方剂评估合方"
            else:
                pos_advice = f"{b['position']}位内部八纲相容，可从安全候选方中择主方或随证加减"

            position_plans.append(
                {
                    "position": b["position"],
                    "position_score": b["total_score"],
                    "is_significant": is_significant,
                    "cold_heat_tags": sorted(tags),
                    "deficiency_excess_tags": sorted(b["deficiency_excess_tags"]),
                    "safe_formulas": safe_formulas,
                    "hard_vetoed_formulas": hard_vetoed,
                    "conditional_warnings": cond_warnings,
                    "clauses": b["clauses"][:8],
                    "same_position_conflict": same_pos_conflict,
                    "advice": pos_advice,
                }
            )

        cross_position_decision = "单一病位为主，优先按主病位择方加减，无需跨病位合方。"

        li_bucket = buckets.get("里")
        li_is_cold_def = bool(
            li_bucket
            and (
                any(t in PURE_COLD_TAGS for t in li_bucket["cold_heat_tags"])
                or "虚" in li_bucket["deficiency_excess_tags"]
            )
        )
        li_is_excess_heat = bool(
            li_bucket
            and (
                any(t in PURE_HEAT_TAGS for t in li_bucket["cold_heat_tags"])
                or "实" in li_bucket["deficiency_excess_tags"]
            )
        )

        if primary_position == "里" and li_is_cold_def and has_true_exterior:
            cross_position_decision = (
                "【必须分先后：先温里，后解表】里虚寒为主且兼见表证，"
                "按仲景法急当救里（如四逆汤辈），不可先发汗致亡阳。"
            )
        elif "表" in significant_positions and "里" in significant_positions and has_true_exterior:
            if li_is_cold_def:
                cross_position_decision = (
                    "【必须分先后：先温里，后解表】同时涉及表证与里虚寒，"
                    "按仲景法急当救里（如四逆汤辈），不可先发汗致亡阳。"
                )
            elif li_is_excess_heat:
                cross_position_decision = (
                    "【必须分先后：先解表，后攻里】同时涉及表证与里实热，"
                    "表证未解不可先攻下，以免引邪内陷成痞/结胸；除非确属表里同病专方（如葛根芩连汤/大柴胡汤）。"
                )
            else:
                cross_position_decision = (
                    "【可考虑表里合方】表里同病且无峻下/虚寒冲突，可评估表里双解合方。"
                )
        elif "半表半里" in significant_positions and (
            "表" in significant_positions or "里" in significant_positions
        ):
            cross_position_decision = (
                "【通常可以合方】涉及半表半里（少阳）兼表或兼里，"
                "符合胡老常用合方思路（如柴胡桂枝汤、大柴胡汤、小柴胡合方），结合下方 Layer B 红线确认即可。"
            )
        elif has_significant_unlabeled and significant_positions:
            pos_str = "、".join(sorted(significant_positions))
            cross_position_decision = (
                f"【通常可以合方（主病位 + 杂病专方）】当前以【{pos_str}】位为主，"
                "同时高分召回《金匮》杂病专方，在寒热相容、无 Layer B 红线冲突的前提下，可采用胡老“六经主方合杂病专方”思路。"
            )

        return {
            "cross_position_decision": cross_position_decision,
            "by_position": position_plans,
        }

    # ==========================================================================
    # 完整闭环入口（双轨输出 + 方剂级聚合后验 + 贝叶斯期望熵减动态追问）
    # ==========================================================================
    def run_closed_loop(
        self, symptoms: list[str], top_clauses: int = 6
    ) -> dict[str, Any]:
        recall_result = self.recall_and_score_clauses(symptoms)
        presc_clauses = recall_result["prescription_clauses"]
        warn_only_clauses = recall_result["warning_only_clauses"]

        bayes_pool_size = max(top_clauses * 3, 20)
        bg_stats = self._get_bayesian_bg_stats()
        bayes_scored = self.bayesian_scorer.score_clauses(
            presc_clauses[:bayes_pool_size],
            raw_symptoms=symptoms,
            bg_stats=bg_stats,
        )

        top_prescriptions = bayes_scored[:top_clauses]
        bayesian_top_prescriptions = sorted(
            bayes_scored,
            key=lambda x: (x["posterior_prob"], x["bayesian_log_odds"]),
            reverse=True,
        )[:top_clauses]

        eig_result = self.bayesian_scorer.suggest_next_questions(
            bayes_scored,
            raw_symptoms=symptoms,
            bg_stats=bg_stats,
            top_k=6,
        )
        formula_posteriors = self.bayesian_scorer.aggregate_formula_posteriors(
            bayes_scored, top_k=6
        )

        combination_pool = self.select_clauses_for_combination(
            presc_clauses, top_clauses=top_clauses, per_position_k=3, min_pos_score=0.05
        )

        ids_for_warning = [c["clause_id"] for c in combination_pool if c.get("clause_id")] + [
            c["clause_id"] for c in warn_only_clauses[:4] if c.get("clause_id")
        ]
        ids_for_warning = list(dict.fromkeys(ids_for_warning))

        warnings = self.fetch_layer_b_warnings(ids_for_warning)
        strategy = self.evaluate_combination_strategy(
            combination_pool, warnings, input_symptoms=symptoms
        )

        return {
            "input_symptoms": symptoms,
            "recalled_prescription_total": len(presc_clauses),
            "recalled_warning_only_total": len(warn_only_clauses),
            "top_prescriptions": top_prescriptions,
            "bayesian_top_prescriptions": bayesian_top_prescriptions,
            "formula_posteriors": formula_posteriors,
            "bayesian_entropy": eig_result["current_entropy"],
            "bayesian_questions": eig_result["questions"],
            "cross_position_decision": strategy["cross_position_decision"],
            "by_position_plan": strategy["by_position"],
            "layer_b_warnings": warnings,
        }


def print_diagnosis_report(title: str, result: dict[str, Any]) -> None:
    print("=" * 76)
    print(f"【{title}】输入症状: {result['input_symptoms']}")
    print(
        f"召回统计: 有方条文 {result['recalled_prescription_total']} 条 | "
        f"纯警示条文 {result['recalled_warning_only_total']} 条 | "
        f"当前候选熵: {result.get('bayesian_entropy', 0.0):.2f} bit"
    )

    if result.get("formula_posteriors"):
        fp_str = " | ".join(
            f"{fp['formula']}({fp['posterior_prob']:.1%}, {fp['clause_count']}条)"
            for fp in result["formula_posteriors"][:5]
        )
        print(f"方剂级聚合后验: {fp_str}")

    print("\n[1] 全局处方条文 Top 排序（原 v2.7 综合分 + 贝叶斯后验）:")
    for c in result["top_prescriptions"]:
        print(
            f"  - {c['clause_id']} | 综合分: {c['final_score']} | 后验: {c.get('posterior_prob', 0.0):.1%} "
            f"(覆盖率: {c['hit_core_count']}/{c['total_core_count']}={c['coverage_ratio']}) "
            f"| 病位: {c['ep_position']} | 寒热: {c['ep_cold_heat']} "
            f"| 方剂: {c['formulas']} | 命中: {c['matched_symptoms']}"
        )

    print("\n[1B] 纯贝叶斯后验 Top 排序:")
    for c in result.get("bayesian_top_prescriptions", []):
        print(
            f"  - {c['clause_id']} | 后验: {c['posterior_prob']:.1%} (LogOdds: {c['bayesian_log_odds']}) "
            f"| 方剂: {c['formulas']} | 命中: {c['matched_symptoms']}"
        )

    if result.get("bayesian_questions"):
        qs_str = ", ".join(f"{q['symptom']}(-{q['eig']:.2f}bit)" for q in result["bayesian_questions"])
        print(f"\n[1C] 贝叶斯熵减推荐追问: {qs_str}")

    print(f"\n[2] 跨病位治法顺序决策:\n  -> {result['cross_position_decision']}")

    print("\n[3] 分病位合方与 Layer B 否决校验:")
    for p in result["by_position_plan"]:
        tag = "有效病位" if p["is_significant"] else "弱关联"
        print(
            f"  * 病位【{p['position']}】({tag}, 总分 {p['position_score']}) "
            f"| 寒热: {p['cold_heat_tags']} | 同病位冲突: {p['same_position_conflict']}"
        )
        print(f"    安全候选方: {p['safe_formulas']}")
        if p["hard_vetoed_formulas"]:
            print(f"    [X] Layer B 硬否决: {p['hard_vetoed_formulas']}")
        if p["conditional_warnings"]:
            print(f"    [!] 同条文条件性红线: {p['conditional_warnings']}")
        print(f"    建议: {p['advice']}")

    print(f"\n[4] Layer B 禁忌与误治预警（共 {len(result['layer_b_warnings'])} 条，展示前 3 条）:")
    for w in result["layer_b_warnings"][:3]:
        print(f"  - [{w['level']}] {w['clause_id']} ({w['book']}) 禁忌: {w['forbidden_actions'][:3]}")


if __name__ == "__main__":
    stress_test_cases = [
        ("医案 A：太阳 + 少阳", ["头痛", "发热", "恶风", "胸胁苦满"]),
        ("医案 B：少阳 + 阳明", ["往来寒热", "胸胁苦满", "心下急", "大便难"]),
        ("医案 C：表证 + 里虚寒", ["恶寒", "发热", "下利清谷", "四肢厥逆"]),
        ("医案 D：少阳/四逆散 + 当归芍药散（杂病合方测试）", ["胸胁苦满", "腹中绞痛", "小便不利", "往来寒热", "手足不温", "心悸"]),
    ]

    with HuXishuGraphService() as svc:
        engine = ClosedLoopDiagnosisEngine(svc)
        for title, symptoms in stress_test_cases:
            report = engine.run_closed_loop(symptoms, top_clauses=5)
            print_diagnosis_report(title, report)