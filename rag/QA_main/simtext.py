# -*- coding: utf-8 -*-
from collections import Counter, OrderedDict
import difflib

class similarity:
    def __init__(self):
        pass

    def _tokens(self, s: str):
        # 字符级 token，避免额外依赖，适配中英文
        if not s:
            return []
        return [ch for ch in s if not ch.isspace()]

    def _cosine(self, a: str, b: str) -> float:
        ta, tb = self._tokens(a), self._tokens(b)
        if not ta and not tb:
            return 1.0
        if not ta or not tb:
            return 0.0
        ca, cb = Counter(ta), Counter(tb)
        # dot
        dot = sum(ca[k] * cb.get(k, 0) for k in ca.keys())
        # norms
        na = sum(v * v for v in ca.values()) ** 0.5
        nb = sum(v * v for v in cb.values()) ** 0.5
        if na == 0 or nb == 0:
            return 0.0
        return float(dot) / float(na * nb)

    def _jaccard(self, a: str, b: str) -> float:
        sa, sb = set(self._tokens(a)), set(self._tokens(b))
        if not sa and not sb:
            return 1.0
        if not sa or not sb:
            return 0.0
        inter = len(sa & sb)
        union = len(sa | sb)
        return inter / union if union else 0.0

    def _levenshtein_sim(self, a: str, b: str) -> float:
        # 归一化相似度：1 - dist/max_len
        if a == b:
            return 1.0
        la, lb = len(a), len(b)
        if la == 0 or lb == 0:
            return 0.0
        dp = list(range(lb + 1))
        for i in range(1, la + 1):
            prev = i
            for j in range(1, lb + 1):
                cur = dp[j - 1] if a[i - 1] == b[j - 1] else min(dp[j - 1], dp[j], prev) + 1
                dp[j - 1] = prev
                prev = cur
            dp[lb] = prev
        dist = dp[lb]
        return max(0.0, 1.0 - dist / max(la, lb))

    def _simple_ratio(self, a: str, b: str) -> float:
        return difflib.SequenceMatcher(None, a or "", b or "").ratio()

    def compute(self, a: str, b: str):
        # 返回有序字典，保证下游取值顺序稳定
        return OrderedDict([
            ("Sim_Cosine", round(self._cosine(a, b), 6)),
            ("Sim_Jaccard", round(self._jaccard(a, b), 6)),
            ("Sim_MinEdit", round(self._levenshtein_sim(a, b), 6)),
            ("Sim_Simple", round(self._simple_ratio(a, b), 6)),
        ])