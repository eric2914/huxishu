import json
from huxishu_graph_service import HuXishuGraphService

def export_vocab():
    svc = HuXishuGraphService()
    rows = svc._query(
        """
        MATCH (c:Clause)-[:HAS_SYMPTOM]->(s:Symptom)
        WHERE size(s.name) <= 12
        RETURN s.name AS name, count(DISTINCT c) AS freq
        ORDER BY freq DESC, name ASC
        """
    )
    svc.close()
    
    vocab = [r["name"] for r in rows]
    with open("symptom_vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print(f"成功导出 {len(vocab)} 个两书标准症状词到 symptom_vocab.json")

if __name__ == "__main__":
    export_vocab()