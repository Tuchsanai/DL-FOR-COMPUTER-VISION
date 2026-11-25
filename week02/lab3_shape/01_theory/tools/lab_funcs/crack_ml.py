# ฟังก์ชันของผู้สอนที่ make_figures.py ใช้สร้างภาพประกอบทฤษฎี (เดิมอยู่ที่ 02_lab/code_reference) · โค้ดที่ AI เขียนในรอบจริงของ LAB อยู่ที่ 02_lab/code_reference
"""ขั้นที่ 12 — หารอยร้าวแบบ anomaly detection: เรียนจากผิวปกติอย่างเดียว แล้วให้คะแนนความผิดปกติของแต่ละแพตช์

วิธีรัน (จากโฟลเดอร์ week02/lab3_shape/02_lab):
    python code/crack_ml.py --patch 16 --model knn
"""
import argparse
import json
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..", "..", "..", "02_lab")
DATA = os.path.join(LAB, "data", "crack")
IMAGES = os.path.join(LAB, "..", "..", "..", "images")
RESULTS = os.path.join(LAB, "results")
FEATURES = ["std", "min", "dark_frac", "grad_mean", "grad_max", "blackhat_mean", "blackhat_max", "coherence"]
MODELS = ["iforest", "gmm", "knn", "ocsvm"]


def pixel_maps(gray):
    """แผนที่ระดับพิกเซลที่ใช้สร้าง feature: ภาพที่ลบพื้นหลังแล้ว · ขนาด gradient · black-hat · ส่วนประกอบของ structure tensor"""
    g = gray.astype(np.float32)
    flat = g - cv2.GaussianBlur(g, (0, 0), 8)                               # ลบความสว่างที่เปลี่ยนช้า ๆ ออก
    s = cv2.GaussianBlur(g, (0, 0), 1.0)
    gx, gy = cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1)
    bh = cv2.morphologyEx(s, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return flat, cv2.magnitude(gx, gy), bh, gx * gx, gy * gy, gx * gy


def patch_features(gray, p, mask=None):
    """feature 8 ตัวของแพตช์ p x p ที่ไม่ซ้อนกัน · คืน feature และตำแหน่ง (แถว คอลัมน์ ของแพตช์) · ถ้ามี mask ใช้เฉพาะแพตช์ที่อยู่ใน mask ทั้งแพตช์"""
    flat, mag, bh, jxx, jyy, jxy = pixel_maps(gray)
    H, W = gray.shape
    rows, pos = [], []
    for r in range(0, H - p + 1, p):
        for c in range(0, W - p + 1, p):
            if mask is not None and mask[r:r + p, c:c + p].min() == 0:
                continue
            sl = (slice(r, r + p), slice(c, c + p))
            a, b, d = jxx[sl].mean(), jyy[sl].mean(), jxy[sl].mean()
            lam = np.sqrt((a - b) ** 2 + 4 * d * d)
            coherence = lam / (a + b + 1e-6)                                # 0 = ทิศของ gradient กระจาย · 1 = ทิศเดียว (เส้น)
            rows.append([flat[sl].std(), flat[sl].min(), (flat[sl] < -10).mean(), mag[sl].mean(), mag[sl].max(),
                         bh[sl].mean(), bh[sl].max(), coherence])
            pos.append((r // p, c // p))
    return np.array(rows, np.float32), np.array(pos)


def fit_model(name, X):
    """ฝึกจากแพตช์ปกติอย่างเดียว · คืนฟังก์ชันให้คะแนน (ยิ่งมากยิ่งผิดปกติ)"""
    if name == "iforest":
        m = IsolationForest(n_estimators=200, random_state=0).fit(X)
        return lambda Z: -m.score_samples(Z)
    if name == "gmm":
        m = GaussianMixture(3, covariance_type="full", random_state=0).fit(X)
        return lambda Z: -m.score_samples(Z)                                # −log likelihood
    if name == "knn":
        m = NearestNeighbors(n_neighbors=5).fit(X)
        return lambda Z: m.kneighbors(Z)[0].mean(axis=1)                    # ระยะเฉลี่ยถึงเพื่อนบ้านปกติ 5 ตัว
    m = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(X)
    return lambda Z: -m.decision_function(Z)


def best_f1(y, score):
    prec, rec, thr = precision_recall_curve(y, score)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    i = int(np.argmax(f1[:-1]))
    return float(f1[i]), float(prec[i]), float(rec[i]), float(thr[i])


def canny_points(grays, labels, p):
    """Canny เป็นตัวตรวจระดับแพตช์: แพตช์ถูกทำนายว่ามีรอยร้าวเมื่อมีพิกเซลขอบอย่างน้อย 1 พิกเซล · คืน (low, high, precision, recall, F1)"""
    out = []
    for low, high in ((10, 30), (20, 60), (25, 75), (30, 90), (40, 120), (50, 150)):
        pred = []
        for g in grays:
            e = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), low, high)
            H, W = g.shape
            pred += [e[r:r + p, c:c + p].any() for r in range(0, H - p + 1, p) for c in range(0, W - p + 1, p)]
        pred = np.array(pred)
        tp = (pred & labels).sum()
        pr, rc = tp / max(pred.sum(), 1), tp / labels.sum()
        out.append((low, high, float(pr), float(rc), float(2 * pr * rc / (pr + rc + 1e-12))))
    return out


def egg_mask(img, erode=15):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 60, 50), (30, 255, 255))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(m.shape, np.uint8)
    cv2.drawContours(mask, [max(cs, key=cv2.contourArea)], -1, 255, -1)
    return cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode, erode)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--model", choices=MODELS, default="knn")
    args = ap.parse_args()
    p = args.patch
    os.makedirs(RESULTS, exist_ok=True)

    # 1) ชุดฝึก = แพตช์จากผิวปกติ 4 ภาพ · ชุดทดสอบ = แพตช์จาก 4 ภาพที่มีรอยร้าว (ป้ายจากเฉลย ไม่ถูกใช้ฝึก)
    Xn = np.vstack([patch_features(cv2.imread(os.path.join(DATA, f"normal_{k}.png"), 0), p)[0] for k in range(1, 5)])
    tests = [cv2.imread(os.path.join(DATA, f"test_{k}.png"), 0) for k in range(1, 5)]
    gts = [cv2.imread(os.path.join(DATA, f"test_{k}_gt.png"), 0) for k in range(1, 5)]
    Xt, yt = [], []
    for g, gt in zip(tests, gts):
        F, pos = patch_features(g, p)
        Xt.append(F)
        yt += [(gt[r * p:(r + 1) * p, c * p:(c + 1) * p] > 0).sum() >= 3 for r, c in pos]      # แพตช์รอยร้าว = มีพิกเซลรอยร้าวอย่างน้อย 3
    Xt, yt = np.vstack(Xt), np.array(yt)
    scaler = StandardScaler().fit(Xn)
    Zn, Zt = scaler.transform(Xn), scaler.transform(Xt)
    print(f"แพตช์ {p}x{p}: ฝึก {len(Zn)} แพตช์ปกติ · ทดสอบ {len(Zt)} แพตช์ เป็นรอยร้าว {int(yt.sum())} ({yt.mean() * 100:.1f}%)")
    print(f"ถ้าทำนายว่าปกติทุกแพตช์: accuracy {1 - yt.mean():.3f} แต่ recall 0")

    # 2) ตัวตรวจ 4 แบบ: average precision และ F1 ที่ดีที่สุด
    report = {"patch": p, "model": args.model, "n_train": int(len(Zn)), "n_test": int(len(Zt)), "n_crack": int(yt.sum()), "models": {}}
    scores = {}
    print("\nตัวตรวจ    AP     F1 ที่ดีที่สุด (precision / recall)")
    for name in MODELS:
        scores[name] = fit_model(name, Zn)(Zt)
        ap_ = average_precision_score(yt, scores[name])
        f1, pr, rc, th = best_f1(yt, scores[name])
        report["models"][name] = {"ap": round(float(ap_), 4), "f1": round(f1, 4), "precision": round(pr, 4), "recall": round(rc, 4)}
        print(f"{name:8s}  {ap_:.3f}  {f1:.3f} ({pr:.3f} / {rc:.3f})")
    # feature เดี่ยวที่ดีที่สุด (ไม่ต้องเรียน) เป็นตัวเทียบ
    single = {f: average_precision_score(yt, Zt[:, i] if f != "min" else -Zt[:, i]) for i, f in enumerate(FEATURES)}
    report["single_feature_ap"] = {k: round(float(v), 4) for k, v in single.items()}
    print("AP ของ feature เดี่ยว:", {k: round(float(v), 3) for k, v in single.items()})
    # 3) Canny
    cp = canny_points(tests, yt, p)
    report["canny"] = [{"low": a, "high": b, "precision": round(c, 4), "recall": round(d, 4), "f1": round(e, 4)} for a, b, c, d, e in cp]
    print("\nCanny (เบลอ Gaussian 5x5 ก่อน)  low/high  precision  recall  F1")
    for a, b, c, d, e in cp:
        print(f"  {a:3d}/{b:3d}   {c:.3f}  {d:.3f}  {e:.3f}")

    # 4) ภาพ: PR curve · แผนที่คะแนนของภาพทดสอบที่ 1
    fig, ax = plt.subplots(1, 4, figsize=(22, 5.2))
    for name in MODELS:
        pr, rc, _ = precision_recall_curve(yt, scores[name])
        ax[0].plot(rc, pr, label=f"{name}  AP {report['models'][name]['ap']:.3f}", lw=2.5 if name == args.model else 1.2)
    ax[0].scatter([c[3] for c in cp], [c[2] for c in cp], color="k", marker="s", zorder=5, label="Canny (6 settings)")
    for a, b, c, d, e in cp:
        ax[0].annotate(f"{a}/{b}", (d, c), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax[0].set_xlabel("recall"); ax[0].set_ylabel("precision"); ax[0].set_title(f"patch-level PR curve ({p}x{p})"); ax[0].legend(fontsize=9); ax[0].grid(alpha=0.3)
    n1 = (tests[0].shape[0] // p) * (tests[0].shape[1] // p)
    smap = scores[args.model][:n1].reshape(tests[0].shape[0] // p, -1)
    th = best_f1(yt, scores[args.model])[3]
    ax[1].imshow(tests[0], cmap="gray", vmin=0, vmax=255); ax[1].set_title("test_1.png")
    ax[2].imshow(smap, cmap="magma"); ax[2].set_title(f"anomaly score per patch ({args.model})")
    over = cv2.cvtColor(tests[0], cv2.COLOR_GRAY2RGB)
    det, lab1 = smap >= th, yt[:n1].reshape(smap.shape)
    for (r, c), dv in np.ndenumerate(det):
        col = (0, 200, 0) if dv and lab1[r, c] else (255, 0, 0) if dv else (255, 200, 0) if lab1[r, c] else None
        if col:
            cv2.rectangle(over, (c * p, r * p), (c * p + p - 1, r * p + p - 1), col, 1)
    ax[3].imshow(over); ax[3].set_title("green = hit · red = false alarm · yellow = missed")
    for a in ax[1:]:
        a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, f"12_crack_p{p}_{args.model}.png"), dpi=90); plt.close(fig)

    # 5) ภาพจริง cegg.jpg: ไม่มีภาพไข่ปกติให้ฝึก จึงฝึกจากแพตช์ 8x8 ของไข่ใบนี้เอง (รอยร้าวเป็นส่วนน้อย) แล้วดูแพตช์ที่คะแนนสูงสุด 5%
    egg = cv2.imread(os.path.join(IMAGES, "cegg.jpg"))
    gray = cv2.cvtColor(egg, cv2.COLOR_BGR2GRAY)
    mask = egg_mask(egg)
    q = 8
    Fe, pos = patch_features(gray, q, mask)
    Ze = StandardScaler().fit_transform(Fe)
    se = fit_model(args.model, Ze)(Ze)
    top = se >= np.quantile(se, 0.95)
    edges = cv2.Canny(cv2.bilateralFilter(gray, 9, 50, 50), 20, 60) & mask
    amap = np.zeros(gray.shape, np.float32); hit = np.zeros(gray.shape, bool)
    for (r, c), s, t in zip(pos, se, top):
        amap[r * q:(r + 1) * q, c * q:(c + 1) * q] = s
        hit[r * q:(r + 1) * q, c * q:(c + 1) * q] = t
    inside = int((edges > 0).sum()); covered = int(((edges > 0) & hit).sum())
    report["egg"] = {"patches": int(len(se)), "top5_patches": int(top.sum()), "canny_pixels": inside, "canny_pixels_in_top5": covered}
    print(f"\ncegg.jpg: แพตช์ 8x8 ในไข่ {len(se)} · แพตช์ที่คะแนนสูงสุด 5% = {int(top.sum())} · พิกเซลขอบของ Canny 20/60 ใน mask {inside} อยู่ในแพตช์กลุ่มนี้ {covered} ({covered / max(inside, 1) * 100:.0f}%)")
    x0, x1, y0, y1 = 140, 420, 120, 330
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.4))
    rgb = cv2.cvtColor(egg, cv2.COLOR_BGR2RGB)
    o1 = rgb.copy(); o1[cv2.dilate(edges, np.ones((2, 2), np.uint8)) > 0] = (0, 255, 0)
    o2 = rgb.copy(); o2[hit] = (0.5 * o2[hit] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    for a, (t, im) in zip(ax, [("cegg.jpg", rgb), ("Canny 20/60 inside eroded mask", o1), (f"anomaly score ({args.model}, 8x8 patches)", amap), ("top 5% patches", o2)]):
        a.imshow(im[y0:y1, x0:x1], cmap="magma"); a.set_title(t); a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, f"12_egg_{args.model}.png"), dpi=90); plt.close(fig)
    with open(os.path.join(RESULTS, f"12_crack_p{p}_{args.model}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("บันทึก results/12_*")


if __name__ == "__main__":
    main()
