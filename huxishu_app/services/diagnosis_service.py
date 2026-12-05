"""
3. 业务编排层：串联症状归一化 -> 图谱召回 -> 双轨打分 -> Layer B 禁忌与合方策略。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from huxishu_app.config import DEFAULT_THRESHOLDS
from huxishu_app.db import Neo4jClient
from huxishu_app.domain.normalizer import (
    expand_input_symptoms,
    split_and_clean_formulas,
)
from huxishu_app.domain.safety_checker import (
    CORE_POSITIONS,
    evaluate_combination_strategy,
)
from huxishu_app.domain.scorer import BayesianScorer, score_recalled_clauses
from huxishu_app.queries import (
    clause_queries,
    herb_queries,
    safety_queries,
    symptom_queries,
)


class DiagnosisService:
    """胡希恕经方闭环辨证与基础图谱检索统一服务。"""

    def __init__(self, db: Neo4jClient | None = None) -> None:
        self.db = db or Neo4jClient()
        self.bayesian_scorer = BayesianScorer()
        self._symptom_formula_count_cache: dict[str, int] | None = None
        self._bayesian_bg_stats_cache: dict[str, Any] | None = None

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "DiagnosisService":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _get_symptom_formula_counts(self) -> dict[str, int]:
        if self._symptom_formula_count_cache is None:
            rows = self.db.query(symptom_queries.SYMPTOM_FORMULA_COUNTS)
            self._symptom_formula_count_cache = {
                r["sym_name"]: max(int(r["formula_count"] or 1), 1) for r in rows
            }
        return self._symptom_formula_count_cache

    def _get_bayesian_bg_stats(self) -> dict[str, Any]:
        if self._bayesian_bg_stats_cache is None:
            total_rows = self.db.query(symptom_queries.TOTAL_PRESCRIPTION_CLAUSES)
            total_clauses = int(total_rows[0]["total_clauses"]) if total_rows else 100
            sym_rows = self.db.query(symptom_queries.SYMPTOM_CLAUSE_COUNTS)
            self._bayesian_bg_stats_cache = {
                "total_clauses": max(total_clauses, 1),
                "symptom_clause_counts": {
                    r["sym_name"]: int(r["clause_cnt"] or 0) for r in sym_rows
                },
            }
        return self._bayesian_bg_stats_cache

    def recall_and_score_clauses(self, raw_symptoms: list[str]) -> dict[str, list[dict[str, Any]]]:
        exact_terms, norm_terms = expand_input_symptoms(raw_symptoms)
        if not exact_terms:
            return {"prescription_clauses": [], "warning_only_clauses": []}

        rows = self.db.query(
            symptom_queries.RECALL_CLAUSES_BY_SYMPTOMS,
            {"exact_list": exact_terms, "norm_list": norm_terms},
        )
        return score_recalled_clauses(
            rows=rows,
            exact_terms=exact_terms,
            norm_terms=norm_terms,
            formula_cnt_map=self._get_symptom_formula_counts(),
        )

    def select_clauses_for_combination(
        self,
        presc_clauses: list[dict[str, Any]],
        top_clauses: int = 6,
        per_position_k: int = DEFAULT_THRESHOLDS.per_position_k,
        min_pos_score: float = DEFAULT_THRESHOLDS.min_pos_score,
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
            if pos not in CORE_POSITIONS or pos_counts[pos] >= per_position_k:
                continue
            if c["final_score"] < min_pos_score:
                continue
            cid = c.get("clause_id")
            if cid and cid not in seen_ids:
                seen_ids.add(cid)
                selected.append(c)
                pos_counts[pos] += 1

        return selected

    def fetch_layer_b_warnings(self, clause_ids: list[str]) -> list[dict[str, Any]]:
        if not clause_ids:
            return []

        rows = self.db.query(
            safety_queries.LAYER_B_WARNINGS_BY_CLAUSES,
            {"clause_ids": clause_ids},
        )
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
            cleaned_mis = [
                {
                    "from_state": item.get("from_state"),
                    "mis_action": item.get("mis_action"),
                    "post_symptoms": [x for x in (item.get("post_symptoms") or []) if x],
                    "rescue_formulas": split_and_clean_formulas([item.get("to_state_formula")]),
                    "clinical_warning": item.get("clinical_warning"),
                }
                for item in raw_mis
            ]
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

    def run_closed_loop(self, symptoms: list[str], top_clauses: int = 6) -> dict[str, Any]:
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
            presc_clauses, top_clauses=top_clauses
        )
        ids_for_warning = list(
            dict.fromkeys(
                [c["clause_id"] for c in combination_pool if c.get("clause_id")]
                + [c["clause_id"] for c in warn_only_clauses[:4] if c.get("clause_id")]
            )
        )

        warnings = self.fetch_layer_b_warnings(ids_for_warning)
        strategy = evaluate_combination_strategy(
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

    # --- 前端 Tab 1 & Tab 3 常用检索封装 ---
    def get_clause_academic_notes(self, clause_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not clause_ids:
            return {}
        rows = self.db.query(clause_queries.CLAUSE_ACADEMIC_NOTES, {"cids": clause_ids})
        return {r["clause_id"]: r for r in rows}

    def get_formula_eight_principles(self, formula_name: str) -> list[dict[str, Any]]:
        return self.db.query(
            clause_queries.FORMULA_EIGHT_PRINCIPLES, {"formula_name": formula_name}
        )

    def get_herb_indication_details(self, herbs: list[str], limit: int = 25) -> list[dict[str, Any]]:
        return self.db.query(
            herb_queries.HERB_INDICATION_DETAILS, {"herbs": herbs, "limit": limit}
        )