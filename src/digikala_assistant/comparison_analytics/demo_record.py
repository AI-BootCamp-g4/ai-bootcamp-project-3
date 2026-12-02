"""Run the live-demo example questions once and save the full responses.

    python -m digikala_assistant.comparison_analytics.demo_record

Two uses:
* the dashboard's Live Demo tab replays these responses, clearly labelled
  "recorded", when the demo server is not running;
* the run fills the LLM cache and the Yalda vector cache (cache/), so during
  the presentation the same questions answer at once, even without a GPU.
"""

from __future__ import annotations

import json
import time

from . import demo_server, llm_client, stats
from .config import ROOT

OUT = ROOT / "reports" / "demo_recorded.json"

MANAGER = [
    "پرتکرارترین شکایت کاربران در دسته‌ی مراقبت پوست چیست؟",
    "برندای شامپو و مراقبت مو رو از نظر رضایت مشتری مقایسه کن",
    "کدام محصولات اسباب بازی نظر زیادی دارند اما درصد پیشنهاد خرید آن‌ها پایین است؟",
    "رضایت مشتریای لباس زنانه طی این چند سال بهتر شده یا بدتر؟",
    "مشتری‌ها از محصولات نوشت افزار بیشتر از چی راضی‌اند؟",
]

COMPARE = [  # (label, product ids, question)
    ("دو ضدآفتاب سینره · کدوم برای پوست چرب بهتره؟", [1644810, 5536401], "کدوم برای پوست چرب بهتره؟"),
    ("دو محصول تقریباً هم‌سطح · برنده‌ی قطعی نباید اعلام بشه", [2184204, 522690], ""),
    ("سایز و جنس کدوم بهتره؟", [2571442, 2497638], "سایز و جنس کدوم بهتره؟"),
]


def main() -> None:
    llm_client.enable_cache(True)
    demo_server._warm_up()
    if demo_server._state["error"]:
        raise SystemExit(demo_server._state["error"])
    titles = stats.products()["title_fa"]
    data = {"recorded_at": time.strftime("%Y-%m-%d"), "manager_presets": MANAGER,
            "compare_presets": [{"label": label, "question": q,
                                 "products": [{"id": i, "title": titles.get(i, f"#{i}")} for i in ids]}
                                for label, ids, q in COMPARE],
            "manager": {}, "compare": {}}
    for q in MANAGER:
        r = demo_server.run_manager(q)
        data["manager"][q] = r
        print(f"manager  {r['usage']['latency_s']:>5}s  {r['routing'].get('intent')}  {q[:40]}")
    for label, ids, q in COMPARE:
        r = demo_server.run_compare(ids, q)
        data["compare"][",".join(map(str, ids)) + "|" + q] = r
        c = r["checks"]["citations"]
        print(f"compare  {r['usage']['latency_s']:>5}s  citations {c['citations'] - len(c['invalid'])}/{c['citations']}  {label[:40]}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, default=demo_server._json_default, indent=1),
                   encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
