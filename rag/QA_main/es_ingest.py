import os, json, time, requests
from typing import Dict, Any, Iterable, List
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ES = os.getenv("ES_URL", "http://localhost:9200")

# 分批参数（可通过环境变量覆盖）
BULK_SIZE = int(os.getenv("ES_BULK_SIZE", "200"))        # 每次提交的文档数
BULK_TIMEOUT = int(os.getenv("ES_BULK_TIMEOUT", "60"))   # 单次请求超时时间（秒）

# 复用连接 + 重试
SESSION = requests.Session()
adapter = HTTPAdapter(pool_connections=10, pool_maxsize=50,
                      max_retries=Retry(total=3, backoff_factor=0.3, status_forcelist=[429, 500, 502, 503, 504]))
SESSION.mount("http://", adapter)
SESSION.mount("https://", adapter)


def ping_es() -> None:
    try:
        r = SESSION.get(ES, timeout=5)
        print(f"ES ping {ES}: {r.status_code}")
    except Exception as e:
        raise SystemExit(f"无法连接到 ES: {ES}，请确认 ES 已启动。错误: {e}")

def iter_json_records(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read().strip()
    # 尝试 JSON 数组/对象
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            for rec in obj:
                if isinstance(rec, dict):
                    yield rec
            return
        if isinstance(obj, dict):
            yield obj
            return
    except Exception:
        pass
    # 回退 JSON Lines
    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if isinstance(rec, dict):
                yield rec
        except Exception:
            continue

def bulk_index(index: str, docs: List[Dict[str, Any]], timeout: int = BULK_TIMEOUT, chunk_size: int = BULK_SIZE) -> int:
    """将 docs 分块写入 ES _bulk，避免单请求过大或超时。"""
    if not docs:
        return 0
    total = 0
    n = len(docs)
    for i in range(0, n, chunk_size):
        part = docs[i:i + chunk_size]
        lines = []
        for d in part:
            lines.append(json.dumps({"index": {"_index": index}}, ensure_ascii=False))
            lines.append(json.dumps(d, ensure_ascii=False))
        data = "\n".join(lines) + "\n"
        r = SESSION.post(f"{ES}/_bulk",
                         headers={"Content-Type": "application/x-ndjson"},
                         data=data.encode("utf-8"),
                         timeout=timeout)
        try:
            r.raise_for_status()
            resp = r.json()
        except Exception:
            text = (r.text or "")[:300]
            print(f"[ERROR] _bulk HTTP {r.status_code}, body: {text}")
            raise
        if resp.get("errors"):
            failed = sum(1 for it in resp.get("items", []) if (it.get("index", {}).get("status", 200) >= 300))
            print(f"[WARN] _bulk 返回错误 {failed}/{len(part)} 条 -> index={index}")
        total += len(part)
        # 进度日志
        print(f"[BULK] {index}: {min(i + chunk_size, n)}/{n} written")
    return total

def ingest_dir(dir_path: str, index: str, title_key: str, fallbacks: List[str], batch_size: int = BULK_SIZE) -> int:
    total = 0
    buf: List[Dict[str, Any]] = []
    for root, _, files in os.walk(dir_path):
        for fn in files:
            if not fn.lower().endswith((".json", ".txt")):
                continue
            full = os.path.join(root, fn)
            for rec in iter_json_records(full):
                title = rec.get(title_key) or next((rec.get(k) for k in fallbacks if rec.get(k)), "")
                doc = {title_key: title or "", "content": json.dumps(rec, ensure_ascii=False)}
                buf.append(doc)
                if len(buf) >= batch_size:
                    total += bulk_index(index, buf, timeout=BULK_TIMEOUT, chunk_size=batch_size)
                    buf.clear()
    if buf:
        total += bulk_index(index, buf, timeout=BULK_TIMEOUT, chunk_size=batch_size)
    print(f"Ingested {total} docs -> {index}")
    return total

def main():
    ping_es()
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Data"))
    total = 0
    total += ingest_dir(os.path.join(base, "wiki百科"),  "wiki",  "中文名", ["title", "name"], batch_size=BULK_SIZE)
    total += ingest_dir(os.path.join(base, "baidu百科"), "baidu", "title", ["中文名", "name"], batch_size=BULK_SIZE)
    total += ingest_dir(os.path.join(base, "岩矿平台矿物数据"), "nimrf", "name", ["title", "中文名"], batch_size=BULK_SIZE)
    print(f"全部完成，共写入 {total} 条")
    
if __name__ == "__main__":
    main()