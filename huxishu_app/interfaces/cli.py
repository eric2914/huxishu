"""
4. 交互与接口层：本地命令行快速测试辨证。
运行方式：
    python -m huxishu_app.interfaces.cli
"""

from __future__ import annotations

from typing import Any

from huxishu_app.services.diagnosis_service import DiagnosisService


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
    print(f"跨病位治法顺序决策: {result['cross_position_decision']}")
    for p in result["by_position_plan"]:
        tag = "有效病位" if p["is_significant"] else "弱关联"
        print(f"  * 病位【{p['position']}】({tag}, {p['position_score']}) -> 安全方: {p['safe_formulas']}")


if __name__ == "__main__":
    cases = [
        ("医案 A：太阳 + 少阳", ["头痛", "发热", "恶风", "胸胁苦满"]),
        ("医案 B：少阳 + 阳明", ["往来寒热", "胸胁苦满", "心下急", "大便难"]),
        ("医案 C：表证 + 里虚寒", ["恶寒", "发热", "下利清谷", "四肢厥逆"]),
        ("医案 D：少阳 + 当归芍药散", ["胸胁苦满", "腹中绞痛", "小便不利", "往来寒热", "手足不温", "心悸"]),
    ]
    with DiagnosisService() as svc:
        for title, syms in cases:
            print_diagnosis_report(title, svc.run_closed_loop(syms, top_clauses=5))