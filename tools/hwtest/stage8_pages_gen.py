#!/usr/bin/env python3
"""生成第 8 阶段落点标定页与清晰度测试页（仅测试资产）。

用法：python3 tools/hwtest/stage8_pages_gen.py --outdir /tmp/stage8_web
输出 calib.html、text.html、text_ground_truth.json。
内容用固定随机种子生成，可重复。
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

CALIB_POINTS = [
    (100, 100), (500, 100), (900, 100),
    (100, 500), (500, 500), (900, 500),
    (100, 900), (500, 900), (900, 900),
]

WORDS_CN = ["会议", "日程", "审批", "报表", "合同", "发票", "库存", "物流", "预算", "工单"]
WORDS_EN = ["alpha", "Bravo", "cache", "Delta", "epoch", "Flux", "gamma", "Hotel", "index", "Jolt"]
SUFFIX = ["元", "件", "页", "条", "项", "次", "号", "期"]


def make_line(rng: random.Random, idx: int, size: int) -> str:
    kind = rng.randrange(4)
    n1 = rng.randrange(10, 99)
    n2 = rng.randrange(100, 9999)
    cn = rng.choice(WORDS_CN)
    en = rng.choice(WORDS_EN)
    sfx = rng.choice(SUFFIX)
    if kind == 0:
        body = f"{cn} {rng.choice(WORDS_CN)} 第{n1}页 共{n2}项 {sfx}"
    elif kind == 1:
        body = f"订单 {en}-{n1}{rng.choice('ABCDEFG')} 金额 {n2}.{rng.randrange(10, 99)} {sfx}"
    elif kind == 2:
        body = f"{en.upper()}_{n1} / {n2} @ {rng.choice(['09:15', '14:30', '18:45'])} {cn}"
    else:
        body = f"{cn}{sfx}{n1}（{en}-{n2}） 备注: {rng.choice(['已审', '待核', '已归档', '加急'])}"
    return f"{idx:02d} {body}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="/tmp/stage8_web")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    # --- 标定页 ---
    marks = []
    for (x, y) in CALIB_POINTS:
        marks.append(
            f'<div class="mark" style="left:{x / 10:g}%;top:{y / 10:g}%">'
            f'<i></i><b></b></div>'
        )
    calib = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>STAGE8 CALIBRATION</title>
<style>
  html,body{{margin:0;height:100%;background:#101010;overflow:hidden}}
  body{{font:12px "Consolas","Microsoft YaHei",monospace;color:#606060}}
  .grid{{position:absolute;inset:0;
    background-image:
      linear-gradient(to right,#242424 1px,transparent 1px),
      linear-gradient(to bottom,#242424 1px,transparent 1px);
    background-size:10% 10%;}}
  .axis{{position:absolute;color:#707070}}
  .maj{{position:absolute;width:1px;height:100%;background:#3a3a3a}}
  .majh{{position:absolute;height:1px;width:100%;background:#3a3a3a}}
  .stage{{position:fixed;inset:0}}
  .mark{{position:absolute;width:0;height:0}}
  .mark i,.mark b{{position:absolute;background:#ff2020;display:block}}
  .mark i{{width:48px;height:2px;left:-24px;top:-1px}}
  .mark b{{height:48px;width:2px;top:-24px;left:-1px}}
  .dot{{position:absolute;width:6px;height:6px;border-radius:50%;background:#ff2020;
    left:-3px;top:-3px}}
  .lbl{{position:absolute;left:8px;top:4px;color:#8a8a8a;font-size:12px}}
  .title{{position:absolute;left:16px;bottom:12px;color:#9a9a9a;font-size:14px;letter-spacing:1px}}
</style></head><body>
<div class="stage"><div class="grid"></div>
{''.join(marks)}

<div class="title">STAGE8 CALIBRATION · move-only · 1000-normalized targets</div></div>
</body></html>
"""
    (out / "calib.html").write_text(calib, encoding="utf-8")

    # --- 清晰度页 ---
    rng = random.Random(args.seed)
    lines12 = [make_line(rng, i + 1, 12) for i in range(20)]
    lines10 = [make_line(rng, i + 1, 10) for i in range(20)]
    body12 = "".join(f"<div>{ln}</div>" for ln in lines12)
    body10 = "".join(f"<div>{ln}</div>" for ln in lines10)
    text = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>STAGE8 TEXT</title>
<style>
  html,body{{margin:0;height:100%;background:#ffffff;color:#111}}
  body{{font-family:"Microsoft YaHei","Segoe UI",sans-serif;padding:8px 16px;overflow:hidden}}
  h1{{font-size:14px;font-weight:600;margin:6px 0 4px}}
  .s12{{font-size:12px;line-height:18px}}
  .s10{{font-size:10px;line-height:14px}}
  .gap{{height:8px}}
  .note{{font-size:11px;color:#666;margin-bottom:2px}}
</style></head><body>
<h1>STAGE8 LEGIBILITY · 12px block (20 lines)</h1>
<div class="note">zoom 100% · do not select text</div>
<div class="s12">{body12}</div>
<div class="gap"></div>
<h1>STAGE8 LEGIBILITY · 10px block (20 lines)</h1>
<div class="s10">{body10}</div>
</body></html>
"""
    (out / "text.html").write_text(text, encoding="utf-8")

    truth = {
        "seed": args.seed,
        "s12": lines12,
        "s10": lines10,
    }
    (out / "text_ground_truth.json").write_text(
        json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
