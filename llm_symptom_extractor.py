"""
LLM 自然语言病历提取器（仅负责症状结构化提取，严禁越权辨证/开方）

依赖：
    pip install openai

环境变量配置（以 DeepSeek 为例，也可换为其他 OpenAI 兼容端点）：
    export LLM_API_KEY="AQ.Ab8RN6J6m8q2cXCoIud7aoZ4QfaYFcuqJ8s1_Yk_GgaRafHwDA"
    export LLM_BASE_URL="https://api.deepseek.com"
    export LLM_MODEL="deepseek-chat"
"""

from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

SYSTEM_PROMPT = """你是一个严谨的经方（《伤寒论》《金匮要略》胡希恕体系）临床病历信息提取助手。
你的唯一任务是从用户的自然语言描述中，提取出【阳性症状/脉象/舌象】和【明确的阴性/否定症状】，输出为标准 JSON。

严格遵守以下红线：
1. 绝对不要进行辨证分析、不要推荐方剂、不要解释病机。
2. 尽量将口语转化为简洁、规范的经方常用短词（例如：“怕冷”->“恶寒”、“没汗”->“无汗”、“不想喝水/不渴”->“不口渴”、“肚子绞着痛”->“腹中绞痛”、“拉稀/拉肚子”->“下利”、“手脚冰凉”->“手足不温”、“清稀白痰”->“白痰”、“摸着脉沉”->“脉沉”）。
3. 保留明确的否定症状（如“不恶寒”、“不口渴”、“无汗”、“大便不干”），不要丢失否定前缀。
4. 只提取原文明确提到的内容，严禁脑补或推测未提及的症状。

必须严格返回如下 JSON 格式，不要输出任何额外文字：
{
  "positive_symptoms": ["症状1", "症状2"],
  "negative_symptoms": ["不口渴", "无汗"],
  "all_symptoms": ["症状1", "症状2", "不口渴", "无汗"]
}
"""


def extract_symptoms_from_text(
    clinical_text: str,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """调用 LLM 将自然语言病历提取为结构化症状列表。"""
    text = clinical_text.strip()
    if not text:
        return {"positive_symptoms": [], "negative_symptoms": [], "all_symptoms": []}

    resolved_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not resolved_key:
        raise ValueError("未检测到 LLM_API_KEY 环境变量，请先在终端 export LLM_API_KEY='...'")

    resolved_base = base_url or os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    resolved_model = model or os.getenv("LLM_MODEL", "deepseek-chat")

    client = OpenAI(api_key=resolved_key, base_url=resolved_base)
    response = client.chat.completions.create(
        model=resolved_model,
        temperature=0.0,  # 温度置 0，保证提取结果高度稳定、可复现
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"请提取以下病历中的症状词：\n{text}"},
        ],
    )

    raw_content = response.choices[0].message.content or "{}"
    data = json.loads(raw_content)

    pos = [s.strip() for s in data.get("positive_symptoms", []) if isinstance(s, str) and s.strip()]
    neg = [s.strip() for s in data.get("negative_symptoms", []) if isinstance(s, str) and s.strip()]
    merged = list(dict.fromkeys(pos + neg))

    return {
        "positive_symptoms": pos,
        "negative_symptoms": neg,
        "all_symptoms": merged,
    }


if __name__ == "__main__":
    sample = "患者受凉后咳嗽三天，咳清稀白痰，不怎么想喝水，怕冷没汗，摸着脉沉，没有发烧。"
    print(extract_symptoms_from_text(sample))