import math, json, os
from typing import List, Tuple
from collections import defaultdict, Counter

EMAIL_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789._%+-"
def _is_valid_email(s: str) -> bool:
    s=s.lower()
    if "@" not in s or s.count("@")!=1: return False
    local,dom=s.split("@")
    return bool(local) and "." in dom and all(c in EMAIL_CHARS for c in (local+dom.replace(".","")))

def _is_number_like(s: str) -> bool:
    t=s.lstrip("₹").replace(",","")
    if t.count(".")>1: return False
    t=t.replace(".","",1)
    return t.isdigit() and len(t)>0

DATA_DIR = os.environ.get("DATA_DIR", "data")
DATA_GOLD = os.path.join(DATA_DIR, "gold.jsonl")
ORDER = 5
ADD_K = 0.5
LOWER = True
_BOS, _EOS = "〈", "〉"

class CharLM:
    def __init__(self, order=ORDER, add_k=ADD_K, lower=LOWER):
        self.order = order; self.add_k = add_k; self.lower = lower
        self.ctx_counts = defaultdict(Counter); self.vocab = set()

    def _prep(self, s: str) -> str:
        return (_BOS*(self.order-1) + (s.lower() if self.lower else s) + _EOS)

    def fit_lines(self, lines):
        for s in lines:
            s = self._prep(s)
            for i in range(self.order-1, len(s)):
                ctx = s[i-self.order+1:i]; ch = s[i]
                self.ctx_counts[ctx][ch] += 1; self.vocab.add(ch)

    def logprob(self, s: str) -> float:
        s = self._prep(s); V = max(1, len(self.vocab)); total = 0.0
        for i in range(self.order-1, len(s)):
            ctx = s[i-self.order+1:i]; ch = s[i]
            c_ctx = self.ctx_counts.get(ctx, {})
            num = c_ctx.get(ch, 0) + self.add_k
            den = sum(c_ctx.values()) + self.add_k * V
            total += math.log(num/den)
        return total

_LM = None
def _load_gold_lines():
    if not os.path.exists(DATA_GOLD):
        return ["please call me back.", "this is urgent.", "share the OTP.",
                "saloni.jain@gmail.com", "₹12,34,567", "Aarav Karthik"]
    xs=[]
    with open(DATA_GOLD, "r", encoding="utf8") as f:
        for line in f:
            try: xs.append(json.loads(line)["text"])
            except: pass
    return xs or ["ok."]

def _get_lm():
    global _LM
    if _LM is None:
        _LM = CharLM(); _LM.fit_lines(_load_gold_lines())
    return _LM

def rank(candidates: List[str]) -> Tuple[str, List[Tuple[str, float]]]:
    typed = [(c, _is_valid_email(c), _is_number_like(c)) for c in candidates]
    ec = [c for c,e,n in typed if e]
    if len(ec)==1: return ec[0], [(ec[0], 9e9)]
    nc = [c for c,e,n in typed if n]
    if len(nc)==1: return nc[0], [(nc[0], 8e9)]
    lm = _get_lm()
    scored = [(c, lm.logprob(c)/max(1,len(c))) for c in candidates]
    scored.sort(key=lambda x: x[1], reverse=True)
    return (scored[0][0] if scored else (candidates[0] if candidates else "")), scored
