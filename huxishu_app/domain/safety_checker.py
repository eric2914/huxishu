"""
3. 领域安全校验层：落地胡老合方三铁律与 Layer B 禁忌红线精准拦截。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from huxishu_app.config import DEFAULT_THRESHOLDS
from huxishu_app.domain.normalizer import NEGATION_PREFIXES

PURE_COLD_TAGS: set[str] = {"寒", "虚寒", "里寒", "表寒"}
PURE_HEAT_TAGS: set[str] = {"热", "实热", "里热", "阳明热", "潮热"}
CORE_POSITIONS: tuple[str, ...] = ("表", "半表半里", "里")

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


def check_layer_b_veto(
    candidate_formulas: list[str],
    formula_source_clauses: dict[str, set[str]],
    warnings: list[dict[str, Any]],
    has_true_exterior: bool,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """区分【硬否决】与【同条文条件性红线】，并保护真表证免受跨条文发汗禁忌误伤。"""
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
    combination_pool: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    input_symptoms: list[str] | None = None,
    secondary_pos_ratio: float = DEFAULT_THRESHOLDS.secondary_pos_ratio,
) -> dict[str, Any]:
    """按病位聚合候选方剂，执行同病位冲突检查、Layer B 红线过滤与跨病位先后顺序决策。"""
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

        meets_threshold = (
            top_pos_score > 0 and (b["total_score"] / top_pos_score) >= secondary_pos_ratio
        )
        is_significant = meets_threshold and not same_pos_conflict

        if is_significant:
            if b["position"] == "未标病位":
                has_significant_unlabeled = True
            else:
                significant_positions.add(b["position"])

        hard_vetoed, cond_warnings = check_layer_b_veto(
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