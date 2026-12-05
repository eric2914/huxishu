"""
胡希恕六经八纲方证临床辅助辨证工作台（Streamlit 本地交互版）
集成：AI 病历拆词 + 望闻快捷选词 + 贝叶斯双轨对照 + 方剂级聚合后验 + 期望熵减“有/无”动态追问

启动方式：
    streamlit run app.py
"""

from __future__ import annotations

import re
from typing import Any

import streamlit as st

from huxishu_app.db import Neo4jClient
from huxishu_app.services.analytics_service import AnalyticsService
from huxishu_app.services.diagnosis_service import DiagnosisService
from huxishu_app.services.llm_service import extract_symptoms_from_text


# ==============================================================================
# 页面基础配置
# ==============================================================================
st.set_page_config(
    page_title="胡希恕经方六经八纲辅助辨证系统",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# 望闻诊快捷词表（全部对齐 symptom_vocab.json 真实节点词）
# ==============================================================================
WANG_WEN_QUICK_GROUPS: dict[str, list[str]] = {
    "👁️ 望 · 舌象与口唇": [
        "舌苔黄",
        "舌上白胎",
        "舌上白胎滑",
        "舌上燥而渴",
        "舌强不能言",
        "唇口干燥",
    ],
    "👁️ 望 · 面色目神与黄疸": [
        "面色赤",
        "面黄",
        "面色无华",
        "目赤",
        "目黄",
        "身黄",
        "但欲寐",
        "卧起不安",
    ],
    "👁️ 望 · 形体水肿与排泄": [
        "浮肿",
        "身肿",
        "肌肤甲错",
        "蜷卧",
        "清涕出",
        "便脓血",
    ],
    "👂 闻 · 呼吸咳喘与气声": [
        "咳逆上气",
        "喘",
        "短气",
        "喉中痰鸣",
        "呃逆",
        "哕",
        "喜太息",
        "腹中雷鸣",
    ],
    "👃 闻 · 言语声与气味": [
        "谵语",
        "郑声",
        "声音不出",
        "干噫食臭",
        "时出浊唾腥臭",
        "大便气味难闻",
    ],
}


# ==============================================================================
# 缓存服务实例与分析结果
# ==============================================================================
@st.cache_resource
def get_diagnosis_service() -> DiagnosisService:
    return DiagnosisService(Neo4jClient())


@st.cache_data(ttl=3600)
def load_cached_analytics() -> dict[str, Any]:
    svc = get_diagnosis_service()
    analytics = AnalyticsService(svc.db)
    return {
        "herb_diffs": analytics.analyze_single_herb_diff(min_base_herbs=2, limit=30),
        "lookalike_pairs": analytics.find_lookalike_conflicting_formulas(min_shared_symptoms=2, limit=25),
        "info_gain_symptoms": analytics.rank_high_info_gain_symptoms(limit=25),
        "mistreatment_net": analytics.analyze_mistreatment_network(top_k=12),
        "super_hubs": analytics.find_super_hub_formulas(limit=20),
    }


@st.cache_data(ttl=3600)
def fetch_clause_academic_notes(clause_ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """补充拉取候选条文的原文、省文继承（inherited_context）与胡老校勘批注（textual_criticism）。"""
    return get_diagnosis_service().get_clause_academic_notes(list(clause_ids))


def parse_symptoms(raw_text: str) -> list[str]:
    """支持中文逗号、英文逗号、顿号、空格分隔症状输入。"""
    parts = re.split(r"[,，、\s;；]+", raw_text.strip())
    return list(dict.fromkeys(p.strip() for p in parts if p.strip()))


def append_symptom_callback(sym_to_add: str) -> None:
    """追问按钮与望闻诊快捷按钮的 on_click 回调函数。"""
    current_list = parse_symptoms(st.session_state.get("symptom_input", ""))
    if sym_to_add not in current_list:
        current_list.append(sym_to_add)
    st.session_state["symptom_input"] = ", ".join(current_list)


def ai_extract_callback() -> None:
    """AI 自然语言病历拆词的 on_click 回调函数（仅提取症状，不参与辨证）。"""
    raw_note = st.session_state.get("raw_clinical_note", "").strip()
    if not raw_note:
        st.session_state["ai_extract_error"] = "请先粘贴一段患者口语主诉或病历文本。"
        return
    try:
        extracted = extract_symptoms_from_text(raw_note)
        syms = extracted.get("all_symptoms") or []
        if syms:
            st.session_state["symptom_input"] = ", ".join(syms)
            st.session_state["ai_extract_error"] = ""
        else:
            st.session_state["ai_extract_error"] = "未从文本中提取到有效症状词。"
    except Exception as exc:
        st.session_state["ai_extract_error"] = f"提取失败：{exc}"


# ==============================================================================
# 侧边栏：系统状态与快捷医案
# ==============================================================================
PRESET_CASES: dict[str, str] = {
    "手动输入": "恶寒, 发热, 胸胁苦满, 心烦喜呕",
    "医案1：经典少阳证（小柴胡汤）": "恶寒, 发热, 胸胁苦满, 心烦喜呕",
    "医案2：太阳+少阳合病（柴胡桂枝汤思路）": "头痛, 发热, 恶风, 胸胁苦满",
    "医案3：少阳+阳明合病（大柴胡/承气评估）": "往来寒热, 胸胁苦满, 心下急, 大便难",
    "医案4：表证+里虚寒（先温里后解表）": "恶寒, 发热, 下利清谷, 四肢厥逆",
    "医案5：心下痞硬兼下利（泻心类 vs 虚寒下利）": "胸胁满, 心下痞硬, 下利",
}


def on_preset_change() -> None:
    """当侧边栏切换预设医案时，在组件渲染前同步更新输入框状态。"""
    chosen = st.session_state.get("preset_selector", "手动输入")
    st.session_state["symptom_input"] = PRESET_CASES[chosen]


with st.sidebar:
    st.title("🌿 胡希恕经方工作台")
    st.caption("六经八纲方证 · Neo4j 知识图谱闭环系统")
    st.divider()

    st.selectbox(
        "快速加载测试医案",
        list(PRESET_CASES.keys()),
        key="preset_selector",
        on_change=on_preset_change,
    )
    top_k = st.slider("主条文召回展示数量 (Top K)", min_value=4, max_value=12, value=6)

    st.divider()
    st.markdown("**内核规则说明**")
    st.markdown(
        "- **专属性 × 覆盖度**：压制发热/恶寒等高频词，突出抓独证与核心症完整度\n"
        "- **贝叶斯双轨对照**：并行计算条文后验、方剂级聚合后验、阴性排除与期望熵减动态追问\n"
        "- **合方三铁律**：同病位防互斥、Layer B 红线一票否决、跨病位区分合方与先后"
    )

# 首次加载初始化 Session State
if "symptom_input" not in st.session_state:
    st.session_state["symptom_input"] = PRESET_CASES["手动输入"]
if "ai_extract_error" not in st.session_state:
    st.session_state["ai_extract_error"] = ""


# ==============================================================================
# 主界面：三大功能标签页
# ==============================================================================
tab_diag, tab_analytics, tab_lookup = st.tabs(
    ["🩺 方证辨证闭环工作台", "🔬 高阶图谱知识挖掘", "📖 单方 / 单药深度检索"]
)

# ------------------------------------------------------------------------------
# TAB 1: 方证辨证闭环工作台
# ------------------------------------------------------------------------------
with tab_diag:
    with st.expander("🤖 AI 自然语言病历拆词（仅提取症状，不参与辨证）", expanded=False):
        st.text_area(
            "粘贴患者口语主诉或完整病历：",
            key="raw_clinical_note",
            height=90,
            placeholder="例如：受凉后咳嗽三天，咳清稀白痰，不怎么想喝水，怕冷没汗，摸着脉沉...",
        )
        st.button("一键提取症状并填入下方辨证", on_click=ai_extract_callback)
        if st.session_state.get("ai_extract_error"):
            st.error(st.session_state["ai_extract_error"])

    with st.expander("👁️👂 望闻诊快捷选词（点选即追加，100% 对齐图谱词表）", expanded=False):
        for g_idx, (group_title, sym_list) in enumerate(WANG_WEN_QUICK_GROUPS.items()):
            st.markdown(f"**{group_title}**")
            btn_cols = st.columns(min(len(sym_list), 8))
            for s_idx, sym in enumerate(sym_list):
                btn_cols[s_idx % len(btn_cols)].button(
                    f"+ {sym}",
                    key=f"ww_btn_{g_idx}_{s_idx}_{sym}",
                    on_click=append_symptom_callback,
                    args=(sym,),
                    use_container_width=True,
                )

    col_in, col_btn = st.columns([5, 1])
    with col_in:
        raw_input = st.text_input(
            "请输入患者主症、兼症或脉象（支持逗号、顿号或空格分隔）：",
            key="symptom_input",
            placeholder="例如：恶寒, 发热, 胸胁苦满, 心烦喜呕",
        )
    with col_btn:
        st.write("")
        st.write("")
        st.button("开始辨证", type="primary", use_container_width=True)

    symptoms = parse_symptoms(raw_input)

    if not symptoms:
        st.info("请在上方输入至少一个症状（或从左侧边栏选择预设医案 / AI 病历拆词 / 望闻诊快捷选词）。")
    else:
        engine = get_diagnosis_service()

        with st.spinner("正在执行跨书模糊召回、贝叶斯后验评估、熵减追问计算与 Layer B 红线校验..."):
            result = engine.run_closed_loop(symptoms, top_clauses=top_k)
            all_display_cids = tuple(
                dict.fromkeys(
                    c["clause_id"]
                    for c in (
                        result["top_prescriptions"] + result.get("bayesian_top_prescriptions", [])
                    )
                    if c.get("clause_id")
                )
            )
            academic_map = fetch_clause_academic_notes(all_display_cids)

        # 1. 贝叶斯熵减动态追问栏（支持“有此症”与“无此症”双键追问）
        bayes_qs = result.get("bayesian_questions") or []
        cur_entropy = result.get("bayesian_entropy", 0.0)
        if bayes_qs:
            st.markdown(
                f"**🎯 贝叶斯熵减鉴别追问**（当前候选不确定性熵 `{cur_entropy:.2f} bit`，"
                "点击 **有 / 无** 快速收敛主方）："
            )
            q_cols = st.columns(len(bayes_qs))
            for idx, q_item in enumerate(bayes_qs):
                q_sym = q_item["symptom"]
                q_eig = q_item["eig"]
                with q_cols[idx]:
                    with st.container(border=True):
                        st.markdown(f"**{q_sym}**")
                        st.caption(f"熵减 `-{q_eig:.2f} bit`")
                        c_yes, c_no = st.columns(2)
                        c_yes.button(
                            "有",
                            key=f"eig_yes_{q_sym}_{idx}",
                            on_click=append_symptom_callback,
                            args=(q_sym,),
                            use_container_width=True,
                        )
                        c_no.button(
                            "无",
                            key=f"eig_no_{q_sym}_{idx}",
                            on_click=append_symptom_callback,
                            args=(f"无{q_sym}",),
                            use_container_width=True,
                        )

        st.divider()

        # 2. 顶部核心决策横幅（跨病位治法顺序）
        decision_text = result["cross_position_decision"]
        if "必须分先后" in decision_text:
            st.error(f"**跨病位治法顺序决策：** {decision_text}")
        elif "通常可以合方" in decision_text or "可考虑表里合方" in decision_text:
            st.success(f"**跨病位治法顺序决策：** {decision_text}")
        else:
            st.info(f"**跨病位治法顺序决策：** {decision_text}")

        # 3. 分病位合方与 Layer B 否决看板
        st.subheader("1. 分病位候选方与 Layer B 红线校验")
        pos_plans = result["by_position_plan"]
        if not pos_plans:
            st.warning("未匹配到带明确方剂的病位桶，请尝试补充更多具体症状。")
        else:
            pos_cols = st.columns(len(pos_plans))
            for idx, p in enumerate(pos_plans):
                with pos_cols[idx]:
                    badge = "✅ 有效病位" if p["is_significant"] else "⚪ 弱关联"
                    with st.container(border=True):
                        st.markdown(f"#### 病位：【{p['position']}】")
                        st.caption(f"{badge} | 累计分: `{p['position_score']}` | 寒热: `{p['cold_heat_tags']}`")

                        if p["same_position_conflict"]:
                            st.error("⚠️ 同病位存在寒热冲突，严禁盲目合方！")

                        st.markdown("**安全候选方：**")
                        if p["safe_formulas"]:
                            st.success(" 、 ".join(p["safe_formulas"]))
                        else:
                            st.warning("当前病位安全方已被红线清空")

                        if p["hard_vetoed_formulas"]:
                            for hv in p["hard_vetoed_formulas"]:
                                st.error(
                                    f"🚫 **硬否决【{hv['formula']}】**（{hv['therapy']}）\n\n"
                                    f"依据 `{hv['triggered_by_clause']}`：{hv['forbidden_text']}"
                                )

                        if p["conditional_warnings"]:
                            for cw in p["conditional_warnings"]:
                                st.warning(
                                    f"⚡ **条件性红线【{cw['formula']}】**（{cw['triggered_by_clause']}）："
                                    f"{cw['forbidden_text']}"
                                )

                        st.caption(p["advice"])

        st.divider()

        # 4. 左右分栏：左侧处方条文排序，右侧 Layer B 预警
        col_left, col_right = st.columns([3, 2])

        with col_left:
            st.subheader(f"2. 匹配条文排序（共召回有方条文 {result['recalled_prescription_total']} 条）")

            formula_posts = result.get("formula_posteriors") or []
            if formula_posts:
                st.markdown("**🧮 方剂级贝叶斯聚合后验（Top 5）：**")
                fp_cols = st.columns(min(len(formula_posts), 5))
                for f_idx, fp in enumerate(formula_posts[:5]):
                    with fp_cols[f_idx]:
                        with st.container(border=True):
                            st.markdown(f"**{fp['formula']}**")
                            st.caption(f"聚合后验 `{fp['posterior_prob']:.1%}`（{fp['clause_count']} 条）")

            rank_mode = st.radio(
                "排序视角切换（双轨对照）：",
                ["📊 v2.7 综合分主排序", "🧮 贝叶斯后验排序（含阴性排除）"],
                horizontal=True,
                key="clause_rank_mode",
            )
            display_clauses = (
                result["top_prescriptions"]
                if rank_mode.startswith("📊")
                else result.get("bayesian_top_prescriptions", result["top_prescriptions"])
            )

            for rank, c in enumerate(display_clauses, start=1):
                cid = c["clause_id"]
                acad = academic_map.get(cid, {})
                formulas_str = " / ".join(c["formulas"])
                post_prob = c.get("posterior_prob")
                post_str = f"｜贝叶斯后验 `{post_prob:.1%}`" if post_prob is not None else ""

                ev_breakdown = c.get("evidence_breakdown") or []
                neg_excludes = [e for e in ev_breakdown if e.get("type") == "NEG_EXCLUDE"]
                neg_badge = " 🔻含阴性排除" if neg_excludes else ""

                header = (
                    f"#{rank}  **{cid}**（{c['book']}）｜推荐：**{formulas_str}** "
                    f"｜综合分 `{c['final_score']}`{post_str}"
                    f"（覆盖率 `{c['hit_core_count']}/{c['total_core_count']}`）{neg_badge}"
                )
                with st.expander(header, expanded=(rank <= 3)):
                    st.markdown(
                        f"- **六经八纲**：病位 `{c['ep_position']}` ｜ 寒热 `{c['ep_cold_heat']}` ｜ 虚实 `{c['ep_deficiency_excess']}`\n"
                        f"- **命中症状**：`{c['matched_symptoms']}`"
                    )

                    if neg_excludes:
                        neg_lines = [
                            f"- `{e['symptom']}`（`{e['delta']:+.2f}`）：{e['note']}"
                            for e in neg_excludes
                        ]
                        st.warning("🔻 **贝叶斯阴性排除触发（反向降权依据）**：\n" + "\n".join(neg_lines))

                    key_evs = [
                        e
                        for e in ev_breakdown
                        if e.get("type") in ("POS_CORE", "POS_OTHER", "NEG_EXCLUDE", "CONTEXT_MISMATCH")
                    ]
                    if key_evs:
                        ev_summary = " ｜ ".join(
                            f"`{e['symptom']}` ({e['delta']:+.2f})" for e in key_evs
                        )
                        st.caption(
                            f"🧮 贝叶斯证据账单（LogOdds `{c.get('bayesian_log_odds', 0.0):+.2f}`）：{ev_summary}"
                        )

                    if acad.get("evidence_quote"):
                        st.markdown(f"> **原文**：{acad['evidence_quote']}")
                    if acad.get("inherited_context"):
                        st.info(f"🔗 **蒙上省文补全**：{acad['inherited_context']}")
                    if acad.get("textual_criticism"):
                        st.warning(f"📌 **胡希恕校勘排雷**：{acad['textual_criticism']}")

        with col_right:
            st.subheader(f"3. Layer B 禁忌与误治链预警（{len(result['layer_b_warnings'])} 条）")
            if not result["layer_b_warnings"]:
                st.success("当前候选条文未触发特殊禁忌红线。")
            for w in result["layer_b_warnings"]:
                level_icon = "🔴" if w["level"] == "HIGH" else "🟠"
                with st.container(border=True):
                    st.markdown(f"**{level_icon} {w['clause_id']}（{w['book']}）**")
                    if w["forbidden_actions"]:
                        st.markdown("**明文禁忌红线：**")
                        for act in w["forbidden_actions"]:
                            st.markdown(f"- `{act}`")
                    if w["mistreatment_chains"]:
                        st.markdown("**误治演变与救逆：**")
                        for mc in w["mistreatment_chains"]:
                            rescue = "、".join(mc["rescue_formulas"]) or "随证救逆"
                            st.markdown(
                                f"- **误治**：{mc['mis_action'] or '未详'} → **救逆参考**：`{rescue}`\n"
                                f"  - *警示*：{mc['clinical_warning'] or '无'}"
                            )

# ------------------------------------------------------------------------------
# TAB 2: 高阶图谱知识挖掘看板
# ------------------------------------------------------------------------------
with tab_analytics:
    data = load_cached_analytics()
    sub_tab1, sub_tab2, sub_tab3, sub_tab4 = st.tabs(
        ["💊 单味药证差分", "🎭 高危撞脸方对照", "❓ 高信息增益问诊榜", "🕸️ 误治黑洞 & 枢纽方"]
    )

    with sub_tab1:
        st.markdown("通过查找药味相差 **1 味**的父子方剂并对其 `CORE` 核心症状做集合减法，数学化提纯单味药证：")
        herb_filter = st.text_input("按加味药名筛选（留空显示全部，如：葛根、麻黄、茯苓、芒硝）", key="herb_diff_filter")
        diffs = data["herb_diffs"]
        if herb_filter.strip():
            diffs = [d for d in diffs if herb_filter.strip() in d["added_herb"]]
        for d in diffs:
            with st.container(border=True):
                st.markdown(
                    f"#### `{d['base_formula']}` + **【{d['added_herb']}】** ➔ `{d['extended_formula']}` "
                    f"（药味 `{d['herb_count_change']}`）"
                )
                st.markdown(f"- **共有基础症**：`{d['shared_symptoms']}`")
                st.markdown(f"- **加药后新增症（药证差分）**：`{d['added_symptoms']}`")
                st.caption(f"胡老显式指征印证：{d['hu_explicit_indications']}")

    with sub_tab2:
        st.markdown("共享多个相同核心症状，但**明文红线互禁**或**同病位寒热相反**的危险方剂对：")
        pair_filter = st.text_input("按方名筛选（如：桂枝汤、四逆汤、五苓散）", key="lookalike_filter")
        pairs = data["lookalike_pairs"]
        if pair_filter.strip():
            pairs = [
                p for p in pairs if pair_filter.strip() in p["formula_a"] or pair_filter.strip() in p["formula_b"]
            ]
        for p in pairs:
            with st.container(border=True):
                st.markdown(f"#### `{p['formula_a']}`  ⚔️  `{p['formula_b']}` ｜ {p['conflict_type']}")
                st.markdown(f"- **共享症状（{p['shared_count']}个）**：`{p['shared_symptoms']}`")
                st.markdown(
                    f"- **鉴别分水岭**：`{p['formula_a']}` 独有 `{p['a_only_clues']}` ｜ "
                    f"`{p['formula_b']}` 独有 `{p['b_only_clues']}`"
                )
                for note in p["direct_forbid_notes"]:
                    st.error(f"红线依据：{note}")

    with sub_tab3:
        st.markdown("最频繁出现在禁忌红线、误治高发区及八纲分叉点上的**高信息增益问诊词**：")
        st.dataframe(data["info_gain_symptoms"], use_container_width=True, hide_index=True)

    with sub_tab4:
        mis = data["mistreatment_net"]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"#### 高危误治黑洞（全库共 `{mis['total_mistreatment_nodes']}` 条误治记录）")
            for cat, cnt in mis["mis_action_black_holes"]:
                st.markdown(f"- **{cat}**：`{cnt}` 次")
            st.markdown("#### 万能救逆方 Top 10")
            for fm, cnt in mis["top_rescue_formulas"]:
                st.markdown(f"- `{fm}`：`{cnt}` 次")
        with c2:
            st.markdown("#### 跨《伤寒》《金匮》超级枢纽方")
            for h in data["super_hubs"][:10]:
                st.markdown(
                    f"- **{h['formula']}**（枢纽分 `{h['hub_score']}`，共 `{h['clause_count']}` 条）"
                    f"｜病位 `{h['positions']}`｜金匮 `{h['jinkui_chapters']}`"
                )

# ------------------------------------------------------------------------------
# TAB 3: 单方 / 单药深度检索
# ------------------------------------------------------------------------------
with tab_lookup:
    svc = get_diagnosis_service()
    col_f, col_h = st.columns(2)

    with col_f:
        st.subheader("方剂跨书八纲分布查询")
        f_query = st.text_input("输入方剂名称", value="小柴胡汤", key="lookup_formula")
        if f_query.strip():
            f_rows = svc.get_formula_eight_principles(f_query.strip())
            if not f_rows:
                st.warning("未查到该方剂的八纲分布记录。")
            else:
                formatted_f_rows = [
                    {
                        "条文": row.get("clause_id") or "-",
                        "出处": row.get("book") or "-",
                        "病位": row.get("ep_position") or "-",
                        "阴阳": row.get("ep_nature") or "-",
                        "寒热": row.get("ep_cold_heat") or "-",
                        "虚实": row.get("ep_deficiency_excess") or "-",
                        "核心症": "、".join(row.get("core_symptoms") or []) or "-",
                    }
                    for row in f_rows
                ]
                st.dataframe(formatted_f_rows, use_container_width=True, hide_index=True)

    with col_h:
        st.subheader("单味药显式药证指征查询")
        h_query = st.text_input("输入中药名称（支持逗号分隔多味药，如：桂枝, 附子）", value="桂枝", key="lookup_herb")
        herb_list = parse_symptoms(h_query)
        if herb_list:
            h_rows = svc.get_herb_indication_details(herb_list, limit=20)
            if not h_rows:
                st.warning("未查到该药的显式指征记录。")
            else:
                formatted_h_rows = []
                for row in h_rows:
                    props = row.get("indication_props") or {}
                    ind_text = props.get("indication") if isinstance(props, dict) else str(props)
                    formatted_h_rows.append(
                        {
                            "药名": row.get("herb") or "-",
                            "条文": row.get("clause_id") or "-",
                            "药证指征": ind_text or "-",
                            "原文依据": row.get("evidence_quote") or "-",
                        }
                    )
                st.dataframe(formatted_h_rows, use_container_width=True, hide_index=True)