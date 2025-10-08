import json, os
vec = json.load(open("qvec.json","r",encoding="utf-8"))
body = {
  "size": 5,
  "query": {
    "script_score": {
      "query": {"bool": {"filter": {"exists": {"field": "embedding"}}}},
      "script": {"source": "cosineSimilarity(params.q, 'embedding') + 1.0",
                 "params": {"q": vec}}
    }
  }
}
os.makedirs("rag", exist_ok=True)
open("rag/es_test_body.json","w",encoding="utf-8").write(json.dumps(body, ensure_ascii=False))
print("ok")