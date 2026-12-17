"""可演示的 OpenCLIP 图文检索 Demo（不修改任何源码）。"""
import argparse
import html
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE if (HERE / "clip.py").exists() else Path(r"D:\(临时)Python\Python_Final_Project\Python_Final_Project")
sys.path.insert(0, str(SRC))

from clip import CLIP


def load_gallery():
    data = json.loads((SRC / "demo_data" / "cases.json").read_text(encoding="utf-8"))
    return data["gallery"], data["cases"]


def bar(score):
    w = int(max(0.0, min(1.0, (score + 1) / 2)) * 20)
    return "█" * w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "demo.html")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    gallery, cases = load_gallery()
    if args.limit:
        gallery = gallery[: args.limit]

    t0 = time.time()
    cl = CLIP()
    print(f"[load] 模型与 BPE 加载完成 ({time.time()-t0:.1f}s)")

    t0 = time.time()
    img_vecs = []
    for item in gallery:
        img_vecs.append(cl.encode_image(str(SRC / "demo_data" / item["image"])).reshape(-1))
    import numpy as np
    img_mat = np.stack(img_vecs)
    print(f"[encode] {len(gallery)} 张图编码完成 ({time.time()-t0:.1f}s)")

    if args.interactive:
        while True:
            q = input("\n输入文本（q 退出）: ").strip()
            if q.lower() == "q":
                break
            t = cl.encode_text(q).reshape(-1)
            s = (img_mat @ t.reshape(-1, 1)).ravel()
            order = np.argsort(-s)
            for i in order[: args.top]:
                print(f"  {s[i]:+.3f} {bar(s[i]):20s} {gallery[i]['headline'][:70]}")
        return

    # 批量跑 10 个用例
    text_vecs = np.stack([cl.encode_text(g["text"]).reshape(-1) for g in gallery])
    scores = img_mat @ text_vecs.T          # 图×文
    print(f"\n{'用例':<8}{'方向':<12}{'命中':<6}{'Top1分数':>9}   Top1 结果")
    rows = []
    hit = 0
    for c in cases:
        idx = c["query_index"]
        if c["direction"] == "text_to_image":
            s = scores[:, idx]               # 用第 idx 条文本去检索图片
            order = np.argsort(-s)
            got = order[0]
            ok = gallery[got]["article_id"] == c["expected_article_id"]
            label, qtext = "文本→图像", gallery[idx]["headline"]
        else:
            s = scores[idx, :]               # 用第 idx 张图去检索文本
            order = np.argsort(-s)
            got = order[0]
            ok = gallery[got]["article_id"] == c["expected_article_id"]
            label, qtext = "图像→文本", gallery[idx]["headline"]
        hit += ok
        print(f"{c['case_id']:<8}{label:<12}{'PASS' if ok else 'FAIL':<6}{s[order[0]]:>+9.3f}   "
              f"{gallery[got]['headline'][:60]}")
        rows.append((c["case_id"], label, qtext, ok, s[order[0]], order, s))
    print(f"\n合计命中 {hit}/{len(cases)}")

    # 生成 HTML
    def img_uri(item):
        return (SRC / "demo_data" / item["image"]).as_uri()

    parts = ["""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>NumPy OpenCLIP 演示</title>
<style>
body{font-family:system-ui,Segoe UI,Microsoft YaHei;margin:24px;background:#f6f7f9;color:#111}
h1{font-size:20px;margin:0 0 4px}p.sub{color:#666;margin:0 0 18px}
.card{background:#fff;border-radius:10px;padding:14px 16px;margin:0 0 12px;
      box-shadow:0 1px 3px rgba(0,0,0,.08)}
.q{font-weight:600;margin-bottom:8px}.ok{color:#0a7a3d}.bad{color:#b42318}
.row{display:grid;grid-template-columns:140px 1fr 70px 80px;gap:10px;align-items:center;
     padding:6px 0;border-top:1px solid #eee}
img{width:140px;height:95px;object-fit:cover;border-radius:6px;background:#ddd}
.bar{height:8px;background:#2e75b6;border-radius:4px}
.barwrap{height:8px;background:#e6e6e6;border-radius:4px;overflow:hidden}
</style></head><body>
<h1>NumPy OpenCLIP · 图文互相检索演示</h1>
<p class="sub">pure NumPy ViT-B/32 · 10 张候选图 / 10 个查询 · 余弦相似度</p>
"""]
    for case_id, label, qtext, ok, top, order, s in rows:
        parts.append('<div class="card">')
        parts.append(f'<div class="q">{case_id} · {label} · '
                     f'<span class="{"ok" if ok else "bad"}">'
                     f'{"命中" if ok else "未命中"}</span></div>')
        parts.append(f'<div style="color:#555;margin-bottom:6px">查询：{html.escape(qtext[:110])}</div>')
        for j, i in enumerate(order[:3]):
            v = float(s[i])
            pct = int(max(0.0, min(1.0, (v + 1) / 2)) * 100)
            parts.append(
                f'<div class="row"><img src="{img_uri(gallery[i])}">'
                f'<div>{html.escape(gallery[i]["headline"][:90])}<div class="barwrap">'
                f'<div class="bar" style="width:{pct}%"></div></div></div>'
                f'<div style="text-align:right;color:#555">#{j+1}</div>'
                f'<div style="text-align:right">{v:+.3f}</div></div>')
        parts.append("</div>")
    parts.append("</body></html>")
    args.out.write_text("\n".join(parts), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
