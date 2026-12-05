"""
胡希恕经方贝叶斯统一打分器（独立模块 · 含阴性排除、场景适配折损、方剂聚合后验与熵减动态追问）
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

NEGATION_PREFIXES: tuple[str, ...] = ("绝无", "并无", "反不", "不", "无", "非", "未", "莫")

NEGATIVE_CONCEPT_EXPAND: dict[str, list[str]] = {
    "口渴": ["口渴", "渴", "大渴", "渴欲饮水", "口燥渴", "烦渴欲饮"],
    "渴": ["渴", "口渴", "大渴", "渴欲饮水"],
    "恶寒": ["恶寒", "微恶寒", "啬啬恶寒", "洒淅恶寒"],
    "发热": ["发热", "身热", "身大热", "潮热", "发热恶寒"],
    "汗出": ["汗出", "自汗出", "大汗出", "汗自出"],
    "呕": ["呕", "呕吐", "干呕", "心烦喜呕"],
    "呕吐": ["呕", "呕吐", "干呕", "心烦喜呕"],
    "下利": ["下利", "自下利", "下利清谷", "下利不止"],
    "大便干": ["大便硬", "大便难", "大便坚", "大便秘结", "燥屎内结"],
}

# 《金匮》痰饮/水气专篇前缀与对应的临床水饮指征关键词
WATER_DRINK_CHAPTER_PREFIXES: tuple[str, ...] = ("金匮-12-", "金匮-14-")
WATER_DRINK_CLUE_KWS: tuple[str, ...] = (
    "水",
    "饮",
    "痰",
    "涕",
    "肿",
    "喘",
    "咳",
    "小便",
    "悸",
    "眩",
    "呕",
    "吐",
    "涎",
)


def is_pulse_symptom(name: str) -> bool:
    return any(k in name for k in ("脉", "趺阳", "寸口", "关上", "尺中"))


def extract_negative_targets(raw_symptoms: list[str]) -> set[str]:
    targets: set[str] = set()
    for raw in raw_symptoms:
        s = raw.strip()
        if not s:
            continue
        for prefix in NEGATION_PREFIXES:
            if s.startswith(prefix) and len(s) > len(prefix):
                base = s[len(prefix) :].strip()
                if base:
                    targets.add(base)
                    for ext in NEGATIVE_CONCEPT_EXPAND.get(base, []):
                        targets.add(ext)
                break
    return targets


def _has_water_drink_clues(raw_symptoms: list[str]) -> bool:
    """判断患者阳性输入症状中是否包含水饮、痰咳、浮肿或小便异常等指征。"""
    for raw in raw_symptoms:
        s = raw.strip()
        if not s or s.startswith(NEGATION_PREFIXES):
            continue
        if any(kw in s for kw in WATER_DRINK_CLUE_KWS):
            return True
    return False


def _shannon_entropy(probs: list[float]) -> float:
    """计算离散概率分布的香农熵（单位：bit）。"""
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log2(p)
    return h


class BayesianScorer:
    """带阴性证据排除、场景适配折损、方剂聚合后验与熵减追问的平滑朴素贝叶斯打分器。"""

    def __init__(
        self,
        p_hit_core: float = 0.85,
        p_hit_other: float = 0.42,
        p_miss_core: float = 0.92,
        p_negated_core: float = 0.15,
        alpha: float = 3.0,
        pulse_weight: float = 1.0,
        temperature: float = 2.5,
        context_mismatch_penalty: float = -3.5,
    ) -> None:
        self.p_hit_core = p_hit_core
        self.p_hit_other = p_hit_other
        self.p_miss_core = p_miss_core
        self.p_negated_core = p_negated_core
        self.alpha = alpha
        self.pulse_weight = pulse_weight
        self.temperature = max(temperature, 0.2)
        self.context_mismatch_penalty = context_mismatch_penalty

    def _bg_prob(self, sym: str, total_clauses: int, sym_counts: dict[str, int]) -> float:
        cnt = sym_counts.get(sym, 0)
        return (cnt + self.alpha) / (max(total_clauses, 1) + 2.0 * self.alpha)

    def score_clauses(
        self,
        clauses: list[dict[str, Any]],
        raw_symptoms: list[str],
        bg_stats: dict[str, Any],
    ) -> list[dict[str, Any]]:
        if not clauses:
            return []

        total_clauses = int(bg_stats.get("total_clauses") or 100)
        sym_counts: dict[str, int] = bg_stats.get("symptom_clause_counts") or {}
        neg_targets = extract_negative_targets(raw_symptoms)
        input_has_water_clue = _has_water_drink_clues(raw_symptoms)

        log_odds_list: list[float] = []
        breakdowns: list[list[dict[str, Any]]] = []

        for c in clauses:
            log_odds = 0.0
            ev_list: list[dict[str, Any]] = []

            cid = str(c.get("clause_id") or "")
            matched_details: list[dict[str, Any]] = c.get("matched_sym_details") or []
            matched_names = {item["symptom"] for item in matched_details if item.get("symptom")}
            all_cores: list[str] = c.get("all_core_symptoms") or []

            for item in matched_details:
                sname = item.get("symptom", "")
                if not sname:
                    continue
                is_core = item.get("necessity") == "CORE"
                p_like = self.p_hit_core if is_core else self.p_hit_other
                p_bg = self._bg_prob(sname, total_clauses, sym_counts)
                w = self.pulse_weight if is_pulse_symptom(sname) else 1.0
                delta = w * math.log(max(p_like / max(p_bg, 1e-4), 1e-4))
                log_odds += delta
                ev_list.append(
                    {
                        "type": "POS_CORE" if is_core else "POS_OTHER",
                        "symptom": sname,
                        "delta": round(delta, 4),
                        "note": f"命中{'核心症' if is_core else '兼症'}（背景频次 {sym_counts.get(sname, 0)}）",
                    }
                )

            for core_sym in all_cores:
                if not core_sym or core_sym in matched_names:
                    continue

                core_is_itself_negated = core_sym.startswith(NEGATION_PREFIXES)
                is_explicitly_negated = (
                    not core_is_itself_negated
                    and any(nt == core_sym or (len(nt) >= 2 and nt in core_sym) for nt in neg_targets)
                )

                if is_explicitly_negated:
                    p_bg = self._bg_prob(core_sym, total_clauses, sym_counts)
                    delta = math.log(max(self.p_negated_core / max(1.0 - p_bg, 0.05), 1e-4))
                    log_odds += delta
                    ev_list.append(
                        {
                            "type": "NEG_EXCLUDE",
                            "symptom": core_sym,
                            "delta": round(delta, 4),
                            "note": f"阴性排除：患者否定相关症状，但本条文要求核心症【{core_sym}】",
                        }
                    )
                else:
                    delta = math.log(self.p_miss_core)
                    log_odds += delta
                    ev_list.append(
                        {
                            "type": "MISS_CORE",
                            "symptom": core_sym,
                            "delta": round(delta, 4),
                            "note": "核心症未提及（轻度折损）",
                        }
                    )

            # 场景适配折损：痰饮/水气专篇条文在无任何水饮指征的输入下适度降权
            if cid.startswith(WATER_DRINK_CHAPTER_PREFIXES) and not input_has_water_clue:
                delta = self.context_mismatch_penalty
                log_odds += delta
                ev_list.append(
                    {
                        "type": "CONTEXT_MISMATCH",
                        "symptom": "痰饮/水气专篇",
                        "delta": round(delta, 4),
                        "note": "场景适配折损：本条属《金匮》痰饮/水气篇，当前输入未见水肿、痰咳或小便异常等水饮指征",
                    }
                )

            log_odds_list.append(log_odds)
            breakdowns.append(ev_list)

        max_lo = max(log_odds_list)
        exp_vals = [math.exp((lo - max_lo) / self.temperature) for lo in log_odds_list]
        denom = sum(exp_vals) or 1.0

        enriched: list[dict[str, Any]] = []
        for c, lo, ev_val, bd in zip(clauses, log_odds_list, exp_vals, breakdowns):
            item = dict(c)
            item["bayesian_log_odds"] = round(lo, 4)
            item["posterior_prob"] = round(ev_val / denom, 4)
            item["evidence_breakdown"] = bd
            enriched.append(item)

        return enriched

    def aggregate_formula_posteriors(
        self,
        scored_clauses: list[dict[str, Any]],
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        """
        将条文级后验概率按方剂名聚合，方便临床直接对比“整首方剂”的总支持度。
        单条条文含多首方剂时均分该条后验，避免重复计数。
        """
        if not scored_clauses:
            return []

        formula_prob: dict[str, float] = defaultdict(float)
        formula_clauses: dict[str, list[str]] = defaultdict(list)

        for c in scored_clauses:
            prob = float(c.get("posterior_prob") or 0.0)
            formulas = [f for f in (c.get("formulas") or []) if f]
            cid = str(c.get("clause_id") or "")
            if not formulas or prob <= 0.0:
                continue
            share = prob / len(formulas)
            for fm in formulas:
                formula_prob[fm] += share
                if cid and cid not in formula_clauses[fm]:
                    formula_clauses[fm].append(cid)

        ranked = [
            {
                "formula": fm,
                "posterior_prob": round(prob, 4),
                "clause_count": len(formula_clauses[fm]),
                "clauses": formula_clauses[fm][:5],
            }
            for fm, prob in formula_prob.items()
        ]
        ranked.sort(key=lambda x: (x["posterior_prob"], x["clause_count"]), reverse=True)
        return ranked[:top_k]

    def suggest_next_questions(
        self,
        scored_clauses: list[dict[str, Any]],
        raw_symptoms: list[str],
        bg_stats: dict[str, Any],
        top_k: int = 6,
        min_eig: float = 0.01,
    ) -> dict[str, Any]:
        """基于期望信息增益（Expected Information Gain / 熵减）推荐下一句最值得追问的症状。"""
        if not scored_clauses:
            return {"current_entropy": 0.0, "questions": []}

        raw_probs = [max(float(c.get("posterior_prob") or 0.0), 0.0) for c in scored_clauses]
        total_p = sum(raw_probs)
        if total_p <= 1e-12:
            probs = [1.0 / len(scored_clauses)] * len(scored_clauses)
        else:
            probs = [p / total_p for p in raw_probs]

        h_now = _shannon_entropy(probs)
        total_clauses = int(bg_stats.get("total_clauses") or 100)
        sym_counts: dict[str, int] = bg_stats.get("symptom_clause_counts") or {}

        already_known = {s.strip() for s in raw_symptoms if s.strip()}
        neg_targets = extract_negative_targets(raw_symptoms)

        candidate_syms: set[str] = set()
        clause_core_sets: list[set[str]] = []
        for c in scored_clauses:
            matched_set = set(c.get("matched_symptoms") or [])
            cores = set(c.get("all_core_symptoms") or [])
            clause_core_sets.append(cores)
            for sym in cores:
                if not sym or sym in already_known or sym in matched_set:
                    continue
                if sym.startswith(NEGATION_PREFIXES):
                    continue
                if any(nt == sym or (len(nt) >= 2 and nt in sym) for nt in neg_targets):
                    continue
                candidate_syms.add(sym)

        ranked_questions: list[dict[str, Any]] = []
        for sym in candidate_syms:
            p_bg = min(max(self._bg_prob(sym, total_clauses, sym_counts), 0.02), 0.5)

            like_yes = [
                self.p_hit_core if sym in core_set else p_bg
                for core_set in clause_core_sets
            ]
            like_no = [1.0 - ly for ly in like_yes]

            p_yes = sum(p * ly for p, ly in zip(probs, like_yes))
            p_no = sum(p * ln for p, ln in zip(probs, like_no))

            if p_yes <= 1e-9 or p_no <= 1e-9:
                continue

            post_yes = [(p * ly) / p_yes for p, ly in zip(probs, like_yes)]
            post_no = [(p * ln) / p_no for p, ln in zip(probs, like_no)]

            expected_h = p_yes * _shannon_entropy(post_yes) + p_no * _shannon_entropy(post_no)
            eig = max(h_now - expected_h, 0.0)

            if eig < min_eig:
                continue

            ranked_questions.append(
                {
                    "symptom": sym,
                    "eig": round(eig, 4),
                    "p_yes": round(p_yes, 3),
                }
            )

        ranked_questions.sort(key=lambda x: x["eig"], reverse=True)
        return {
            "current_entropy": round(h_now, 4),
            "questions": ranked_questions[:top_k],
        }