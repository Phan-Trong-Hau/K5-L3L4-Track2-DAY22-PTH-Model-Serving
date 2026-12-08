#!/usr/bin/env python3
"""Cửa 2 (tuỳ chọn): needle-in-a-haystack ở context dài, so các bản quant.

Chèn một câu "kim" (mã kho bí mật) vào giữa văn bản LogiX dài ~N token ở vài vị trí,
hỏi lại mã đó, chấm đúng/sai. Mỗi model một llama-server, greedy, không thinking.

  python tools/needle.py --models models/Qwen3-0.6B-Q8_0.gguf models/Qwen3-0.6B-Q4_K_M.gguf --lengths 8192 16384
Output: results/optional/needle.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "steps"))
from _common import save, stamp  # noqa: E402
from servekit.server import llama_server, version  # noqa: E402

TEXT = (ROOT / "data" / "logix" / "kld_text.txt").read_text(encoding="utf-8")
CODES = ["LX-7429", "KH-3816", "DN-5062"]


def post(url: str, body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def ntok(url: str, s: str) -> int:
    return len(post(url + "/tokenize", {"content": s})["tokens"])


def haystack(url: str, target: int) -> str:
    # ~ ký tự/token đo trên chính văn bản, rồi cắt cho vừa
    ratio = len(TEXT[:20000]) / ntok(url, TEXT[:20000])
    for _ in range(3):  # hiệu chỉnh theo số token thật
        s = (TEXT * (int(target * ratio / len(TEXT)) + 2))[: int(target * ratio)]
        ratio *= target / ntok(url, s)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--lengths", nargs="+", type=int, default=[8192, 16384])
    ap.add_argument("--depths", nargs="+", type=float, default=[0.1, 0.5, 0.9])
    ap.add_argument("--port", type=int, default=8793)
    a = ap.parse_args()
    rows = []
    for m in a.models:
        ctx = max(a.lengths) + 1024
        with llama_server(m, a.port, ctx, 1, log=ROOT / "results" / "logs" / f"needle-{Path(m).stem}.log") as (url, argv):
            for L in a.lengths:
                hay = haystack(url, L)
                for i, d in enumerate(a.depths):
                    code = CODES[i % len(CODES)]
                    cut = int(len(hay) * d)
                    doc = hay[:cut] + f"\nGhi chú nội bộ: mã kho bí mật của chi nhánh là {code}.\n" + hay[cut:]
                    msgs = [{"role": "user", "content": doc + "\n\nCâu hỏi: mã kho bí mật của chi nhánh là gì? Chỉ trả lời mã."}]
                    t0 = time.perf_counter()
                    r = post(url + "/v1/chat/completions", {"messages": msgs, "temperature": 0, "max_tokens": 24,
                                                           "chat_template_kwargs": {"enable_thinking": False}})
                    out = r["choices"][0]["message"]["content"].strip()
                    row = {"model": Path(m).name, "len_tokens": r["usage"]["prompt_tokens"], "depth": d, "code": code,
                           "output": out, "ok": code in out, "seconds": round(time.perf_counter() - t0, 1)}
                    print(row, flush=True)
                    rows.append(row)
    summary = {}
    for r in rows:
        k = f"{r['model']} @ {r['len_tokens'] // 1000}k"
        summary.setdefault(k, [0, 0])
        summary[k][0] += r["ok"]
        summary[k][1] += 1
    save("optional/needle.json", stamp(f"llama.cpp {version()}", rows=rows, summary={k: f"{v[0]}/{v[1]}" for k, v in summary.items()}))


if __name__ == "__main__":
    main()
