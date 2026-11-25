# ฟังก์ชันของผู้สอนที่ make_figures.py ใช้สร้างภาพประกอบทฤษฎี (เดิมอยู่ที่ 02_lab/code_reference) · โค้ดที่ AI เขียนในรอบจริงของ LAB อยู่ที่ 02_lab/code_reference
"""ขั้นที่ 8 — threshold คือการจัดกลุ่ม และตัวแบ่งขาวดำที่เรียนรู้จากตัวอย่าง (pixel classifier)

วิธีรัน (จากโฟลเดอร์ week02/lab3_shape/02_lab):
    python code/binarize_ml.py --model rf --samples 20000
    python code/binarize_ml.py --model logreg --samples 20000
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.filters import threshold_niblack, threshold_sauvola
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..", "..", "..", "02_lab")
DATA = os.path.join(LAB, "data")
IMAGES = os.path.join(LAB, "..", "..", "..", "images")
RESULTS = os.path.join(LAB, "results")
WINDOWS = (15, 31, 61)
FEATURES = ["gray"] + [f"{n}_{w}" for w in WINDOWS for n in ("mean", "std", "diff", "z")] + ["grad"]


def features(gray):
    """feature ของทุกพิกเซล: ค่าเทา · ค่าเฉลี่ยและ std ในหน้าต่าง 3 ขนาด · ผลต่างจากค่าเฉลี่ย · ผลต่างหารด้วย std · ขนาด gradient"""
    g = gray.astype(np.float32)
    cols = [g]
    for w in WINDOWS:
        mean = cv2.blur(g, (w, w))
        std = np.sqrt(np.maximum(cv2.blur(g * g, (w, w)) - mean * mean, 0))
        cols += [mean, std, g - mean, (g - mean) / (std + 1.0)]
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    cols.append(cv2.magnitude(gx, gy))
    return np.stack([c.ravel() for c in cols], axis=1)


def iou(pred_text, gt_text):
    return float((pred_text & gt_text).sum() / (pred_text | gt_text).sum())


def cluster_thresholds(gray):
    """เส้นแบ่งจาก 3 วิธีที่มองค่าเทาเป็นข้อมูล 1 มิติ 2 กลุ่ม"""
    t_otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    x = gray.reshape(-1, 1).astype(np.float64)[::7]                      # หยิบทุกพิกเซลที่ 7 ให้เร็วขึ้น
    km = KMeans(2, n_init=10, random_state=0).fit(x)
    t_km = float(km.cluster_centers_.mean())                             # กึ่งกลางระหว่างจุดศูนย์กลาง 2 กลุ่ม
    gm = GaussianMixture(2, random_state=0).fit(x)
    levels = np.arange(256).reshape(-1, 1).astype(np.float64)
    lo, hi = np.sort(gm.means_.ravel())
    post = gm.predict_proba(levels)[:, np.argmin(gm.means_.ravel())]     # ความน่าจะเป็นของกลุ่มมืด
    inside = [v for v in range(256) if lo <= v <= hi and post[v] >= 0.5]
    t_gm = float(max(inside)) if inside else float("nan")                # จุดที่ความน่าจะเป็นของ 2 กลุ่มเท่ากัน
    return float(t_otsu), t_km, t_gm, np.sort(km.cluster_centers_.ravel()), np.sort(gm.means_.ravel())


def classical(gray):
    """ผลของวิธีดั้งเดิม (True = ตัวหนังสือ)"""
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adap = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 20)
    return {"Otsu": otsu == 0, "adaptive 31/20": adap == 0,
            "Niblack 31/0.2": gray < threshold_niblack(gray, window_size=31, k=0.2),
            "Sauvola 31/0.2": gray < threshold_sauvola(gray, window_size=31, k=0.2)}


def build_model(name):
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=0)
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rf", "hgb", "logreg"], default="rf")
    ap.add_argument("--samples", type=int, default=20000, help="จำนวนพิกเซลที่สุ่มจากหน้าฝึกแต่ละหน้า (ครึ่งหนึ่งเป็นตัวหนังสือ)")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    rng = np.random.default_rng(0)

    # 1) threshold คือการจัดกลุ่ม: Otsu เทียบกับ k-means และ GMM บนค่าเทาของ 2 ภาพ
    pages = {"page_shaded": cv2.imread(os.path.join(DATA, "page_shaded.png"), 0),
             "page_hard": cv2.imread(os.path.join(DATA, "page_hard.png"), 0)}
    gts = {"page_shaded": cv2.imread(os.path.join(DATA, "page_gt.png"), 0) == 0,
           "page_hard": cv2.imread(os.path.join(DATA, "page_hard_gt.png"), 0) == 0}
    clean = np.where(gts["page_shaded"], 60, 230).astype(np.float64)      # หน้าเดียวกันก่อนใส่แสง: ค่าเทามี 2 กลุ่มชัด
    clean = np.clip(clean + np.random.default_rng(1).normal(0, 6, clean.shape), 0, 255).astype(np.uint8)
    report = {"model": args.model, "samples": args.samples, "thresholds": {}}
    print("เส้นแบ่งของ 3 วิธี (Otsu · k-means · GMM)")
    for name, im in (("even_light", clean), ("page_shaded", pages["page_shaded"])):
        t_otsu, t_km, t_gm, c_km, c_gm = cluster_thresholds(im)
        report["thresholds"][name] = {"otsu": t_otsu, "kmeans": round(t_km, 1), "gmm": t_gm,
                                      "kmeans_centers": c_km.round(1).tolist(), "gmm_means": c_gm.round(1).tolist()}
        print(f"  {name:12s} Otsu {t_otsu:.0f} · k-means {t_km:.1f} (ศูนย์กลาง {c_km.round(1)}) · GMM {t_gm:.0f} (ค่าเฉลี่ย {c_gm.round(1)})")

    # 2) ชุดฝึก: สุ่มพิกเซลจากหน้าฝึก 6 หน้า (หน้าทดสอบไม่ถูกใช้ฝึก)
    Xs, ys = [], []
    for k in range(1, 7):
        im = cv2.imread(os.path.join(DATA, "train_pages", f"train_{k}.png"), 0)
        text = (cv2.imread(os.path.join(DATA, "train_pages", f"train_{k}_gt.png"), 0) == 0).ravel()
        F = features(im)
        half = args.samples // 2
        idx = np.r_[rng.choice(np.flatnonzero(text), half, replace=False), rng.choice(np.flatnonzero(~text), half, replace=False)]
        Xs.append(F[idx]); ys.append(text[idx])
    Xtr, ytr = np.vstack(Xs), np.concatenate(ys)
    model = build_model(args.model)
    t0 = time.time(); model.fit(Xtr, ytr); fit_s = time.time() - t0
    print(f"\nฝึก {args.model} ด้วย {len(ytr)} พิกเซล x {Xtr.shape[1]} feature ใช้ {fit_s:.1f} วินาที")

    # 3) ทดสอบบน 2 หน้าที่ไม่เคยเห็น
    report["iou"], preds = {}, {}
    for name, im in pages.items():
        res = classical(im)
        res[f"classifier ({args.model})"] = model.predict(features(im)).reshape(im.shape).astype(bool)
        preds[name] = res
        report["iou"][name] = {m: round(iou(p, gts[name]), 4) for m, p in res.items()}
        report[f"false_ink_{name}"] = {m: int((p & ~gts[name]).sum()) for m, p in res.items()}
    print("\nIoU ของพิกเซลตัวหนังสือ (ในวงเล็บ: จำนวนพิกเซลกระดาษที่ถูกตัดสินเป็นหมึก)")
    for m in preds["page_shaded"]:
        print(f"  {m:20s} page_shaded {report['iou']['page_shaded'][m]:.4f} ({report['false_ink_page_shaded'][m]:6d})   "
              f"page_hard {report['iou']['page_hard'][m]:.4f} ({report['false_ink_page_hard'][m]:6d})")

    # 4) feature ไหนสำคัญ (permutation importance บนพิกเซลที่สุ่มจาก page_hard)
    Fh = features(pages["page_hard"]); yh = gts["page_hard"].ravel()
    idx = np.r_[rng.choice(np.flatnonzero(yh), 5000, replace=False), rng.choice(np.flatnonzero(~yh), 5000, replace=False)]
    pi = permutation_importance(model, Fh[idx], yh[idx], n_repeats=5, random_state=0, n_jobs=-1)
    order = np.argsort(pi.importances_mean)[::-1]
    report["importance"] = {FEATURES[i]: round(float(pi.importances_mean[i]), 4) for i in order}
    print("\nfeature ที่สำคัญที่สุด 5 ตัว (accuracy ที่ลดลงเมื่อสลับค่าของ feature นั้น)")
    for i in order[:5]:
        print(f"  {FEATURES[i]:8s} {pi.importances_mean[i]:.4f}")

    # 5) ภาพเทียบ และภาพถ่ายจริง scan.jpeg
    for name, im in pages.items():
        res = preds[name]
        fig, ax = plt.subplots(2, 3, figsize=(16, 8))
        panels = [("input", im)] + [(f"{m}  IoU {report['iou'][name][m]:.4f}", ~p) for m, p in res.items()]
        for a, (t, p) in zip(ax.ravel(), panels):
            a.imshow(p, cmap="gray"); a.set_title(t, fontsize=11); a.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(RESULTS, f"8_{name}_{args.model}.png"), dpi=100); plt.close(fig)
    scan = cv2.imread(os.path.join(IMAGES, "scan.jpeg"), 0)
    res = classical(scan)
    pred = model.predict(features(scan)).reshape(scan.shape).astype(bool)
    y0, y1, x0, x1 = 700, 1100, 0, 700
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.2))
    for a, (t, p) in zip(ax, [("scan.jpeg (crop)", scan), ("adaptive 31/20", ~res["adaptive 31/20"]),
                              ("Sauvola 31/0.2", ~res["Sauvola 31/0.2"]), (f"classifier ({args.model})", ~pred)]):
        a.imshow(p[y0:y1, x0:x1], cmap="gray"); a.set_title(t, fontsize=11); a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, f"8_scan_{args.model}.png"), dpi=100); plt.close(fig)
    report["scan_ink_fraction"] = {"adaptive 31/20": round(float(res["adaptive 31/20"].mean()), 4),
                                   "Sauvola 31/0.2": round(float(res["Sauvola 31/0.2"].mean()), 4),
                                   f"classifier ({args.model})": round(float(pred.mean()), 4)}
    print("\nสัดส่วนพิกเซลที่ถูกตัดสินเป็นหมึกใน scan.jpeg:", report["scan_ink_fraction"])
    with open(os.path.join(RESULTS, f"8_binarize_{args.model}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("บันทึก results/8_*")


if __name__ == "__main__":
    main()
