"""
胡希恕经方闭环辨证引擎 · 自动化回归测试集 (Golden Set)

安装与运行：
    pip install pytest
    pytest -v
"""

from __future__ import annotations

import pytest

from closed_loop_diagnosis import (
    ClosedLoopDiagnosisEngine,
    expand_input_symptoms,
    find_valid_matching_terms,
)
from huxishu_graph_service import HuXishuGraphService


# ==============================================================================
# 1. 纯逻辑单元测试（不依赖 Neo4j，毫秒级运行）
# ==============================================================================
def test_negation_interception():
    """验证否定词拦截：输入正向词时，绝不能误命中图谱里的否定症状。"""
    exact, norm = expand_input_symptoms(["恶寒", "口渴"])

    # 正向输入 "恶寒" 不应命中 "不恶寒" 或 "反不恶寒"
    is_exact, matched = find_valid_matching_terms("不恶寒", exact, norm)
    assert not is_exact and matched == []

    is_exact, matched = find_valid_matching_terms("反不恶寒", exact, norm)
    assert not is_exact and matched == []

    # 正向输入 "恶寒" 应正常命中 "恶寒" 及 "微恶寒"
    is_exact, matched = find_valid_matching_terms("恶寒", exact, norm)
    assert is_exact and "恶寒" in matched

    is_exact, matched = find_valid_matching_terms("微恶寒", exact, norm)
    assert not is_exact and "恶寒" in matched


def test_synonym_expansion():
    """验证高频临床口语到经方术语的同义词扩展。"""
    exact, _ = expand_input_symptoms(["手足不温", "腹中绞痛", "怕冷"])
    assert "四逆" in exact
    assert "腹中痛" in exact
    assert "恶寒" in exact


# ==============================================================================
# 2. 端到端医案回归测试（连接本地 Neo4j，锁死 v2.5 核心临床决策）
# ==============================================================================
@pytest.fixture(scope="module")
def engine():
    """整个测试会话复用一个 Neo4j 连接。"""
    svc = HuXishuGraphService()
    yield ClosedLoopDiagnosisEngine(svc)
    svc.close()


def _get_position_plan(result: dict, position: str) -> dict | None:
    for p in result["by_position_plan"]:
        if p["position"] == position:
            return p
    return None


def test_case_pure_shaoyang(engine: ClosedLoopDiagnosisEngine):
    """医案 1：经典少阳证 -> 应稳出小柴胡汤，主病位半表半里。"""
    res = engine.run_closed_loop(["恶寒", "发热", "胸胁苦满", "心烦喜呕"], top_clauses=6)
    plan = _get_position_plan(res, "半表半里")
    assert plan is not None
    assert plan["is_significant"] is True
    assert any("小柴胡汤" in f for f in plan["safe_formulas"])


def test_case_shaoyang_yangming_combination(engine: ClosedLoopDiagnosisEngine):
    """医案 2：少阳 + 阳明合病 -> 应判定可合方，且大承气汤带条件性红线而非被硬否决。"""
    res = engine.run_closed_loop(["往来寒热", "胸胁苦满", "心下急", "大便难"], top_clauses=6)
    assert "通常可以合方" in res["cross_position_decision"]

    li_plan = _get_position_plan(res, "里")
    assert li_plan is not None and li_plan["is_significant"] is True
    assert any("大承气汤" in f for f in li_plan["safe_formulas"])
    # 确认大承气汤没有被误杀进硬否决
    hard_vetoed_names = {v["formula"] for v in li_plan["hard_vetoed_formulas"]}
    assert "大承气汤" not in hard_vetoed_names


def test_case_exterior_and_interior_cold_deficiency(engine: ClosedLoopDiagnosisEngine):
    """医案 3：表证 + 里虚寒 -> 必须触发红框：先温里，后解表。"""
    res = engine.run_closed_loop(["恶寒", "发热", "下利清谷", "四肢厥逆"], top_clauses=6)
    assert "必须分先后：先温里，后解表" in res["cross_position_decision"]


def test_case_danggui_shaoyao_true_exterior_guard(engine: ClosedLoopDiagnosisEngine):
    """医案 4：少阳/杂病合方（含心悸）-> 真表证校验生效，绝不能误报'先温里后解表'，且当归芍药散为有效病位。"""
    res = engine.run_closed_loop(
        ["胸胁苦满", "腹中绞痛", "小便不利", "往来寒热", "手足不温", "心悸"],
        top_clauses=6,
    )
    # 锁死 v2.5 真表证校验：不误触发红框
    assert "先温里，后解表" not in res["cross_position_decision"]
    assert "通常可以合方" in res["cross_position_decision"]

    # 锁死 v2.4 杂病专方放行：未标病位（当归芍药散）为有效病位
    unlabeled = _get_position_plan(res, "未标病位")
    assert unlabeled is not None
    assert unlabeled["is_significant"] is True
    assert "当归芍药散" in unlabeled["safe_formulas"]

    # 锁死 25% 门槛：太阳篇水饮心悸方（表位）应被压成弱关联
    biao = _get_position_plan(res, "表")
    if biao is not None:
        assert biao["is_significant"] is False