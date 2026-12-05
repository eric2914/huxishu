"""
3. 领域清洗层：分号方名拆分、近义指征归并、症状同义词映射与否定词反转拦截。
"""

from __future__ import annotations

import re

SOLAR_TRIAD_SYMPTOMS: tuple[str, ...] = ("头项强痛", "恶寒", "脉浮")

INDICATION_NORMALIZATION_MAP: dict[str, str] = {
    "利尿": "利水/利小便",
    "利尿祛水": "利水/利小便",
    "利小便以逐留饮": "利水/利小便",
    "辛温祛水": "温阳/辛温化饮",
    "温中祛水": "温阳/辛温化饮",
    "祛水饮": "温阳/辛温化饮",
    "解热": "清热/解烦/除热",
    "解热、解烦": "清热/解烦/除热",
    "除热解烦": "清热/解烦/除热",
    "解烦止利": "清热/解烦/除热",
    "解烦祛热": "清热/解烦/除热",
}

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
    "流清涕": ["清涕出", "鼻塞流清涕"],
    "流清鼻涕": ["清涕出", "鼻塞流清涕"],
    "有痰": ["吐涎沫", "咳唾涎沫", "咳吐涎沫", "痰饮咳嗽", "心下有水气"],
    "白痰": ["吐涎沫", "咳唾涎沫", "咳吐涎沫", "心下有水气"],
}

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


def split_and_clean_formulas(raw_items: list[str | None]) -> list[str]:
    """拆分分号拼接的方名（如 '五苓散；茯苓甘草汤'），去除空白与重复项。"""
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if not item:
            continue
        for part in re.split(r"[；;]", str(item)):
            name = part.strip()
            if name and name not in seen:
                seen.add(name)
                cleaned.append(name)
    return cleaned


def clean_indication_label(raw_indication: str | None, normalize: bool = True) -> str:
    """清洗单药指征文本（去首尾空白与句号），并可选做近义归并。"""
    if not raw_indication:
        return "未标注"
    text = str(raw_indication).strip().rstrip("。.")
    if normalize:
        return INDICATION_NORMALIZATION_MAP.get(text, text)
    return text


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