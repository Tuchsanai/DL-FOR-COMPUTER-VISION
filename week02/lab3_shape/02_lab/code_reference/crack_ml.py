"""crack_ml.py - หารอยร้าวแบบ anomaly detection: เรียนจากผิวปกติอย่างเดียว แล้วให้คะแนนความผิดปกติของแต่ละแพตช์

วิธีรัน (รันจากโฟลเดอร์ 02_lab ใน container):
    python code/crack_ml.py --patch 16 --det iforest
        --patch  ขนาดแพตช์ (พิกเซล ตัดแบบไม่ซ้อนกัน)
        --det    ตัวตรวจที่ใช้วาดภาพ: iforest | gmm | knn | ocsvm

ผลที่ได้ (โฟลเดอร์ results/):
    12_pr_p<patch>.png              กราฟ precision-recall ของตัวตรวจทั้ง 4 พร้อมจุดของ Canny
    12_map_test1_p<patch>_<det>.png แผนที่คะแนนของ test_1
    12_egg_<det>.png                ภาพของไข่ (แพตช์ 8x8 คะแนนสูงสุด 5%)
    12_crack_p<patch>_<det>.json    ตัวเลขทั้งหมด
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
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
REPO_DIR = os.path.normpath(os.path.join(LAB_DIR, "..", "..", ".."))
CRACK_DIR = os.path.join(LAB_DIR, "data", "crack")
EGG_PATH = os.path.join(REPO_DIR, "images", "cegg.jpg")
RESULTS_DIR = os.path.join(LAB_DIR, "results")

SEED = 0
DETECTORS = ["iforest", "gmm", "knn", "ocsvm"]
FEATURES = ["std", "min", "dark_frac", "grad_mean", "grad_max", "bhat_mean", "bhat_max", "coherence"]
# ทิศของ feature เดี่ยว: +1 = ค่ามากผิดปกติ, -1 = ค่าน้อยผิดปกติ (ค่าต่ำสุดยิ่งติดลบยิ่งน่าเป็นรอยร้าว)
FEATURE_SIGN = [1, -1, 1, 1, 1, 1, 1, 1]
CRACK_MIN_PIXELS = 3
CANNY_PAIRS = [(10, 30), (20, 60), (25, 75), (30, 90), (40, 120), (50, 150)]
EGG_PATCH = 8
EGG_TOP = 0.05
# ช่วงสีของไข่ใน HSV แบบขั้นที่ 3
HSV_LOW = np.array([0, 60, 50], dtype=np.uint8)
HSV_HIGH = np.array([30, 255, 255], dtype=np.uint8)


def parse_args():
    p = argparse.ArgumentParser(description="หารอยร้าวแบบ anomaly detection")
    p.add_argument("--patch", type=int, default=16, help="ขนาดแพตช์ (พิกเซล)")
    p.add_argument("--det", choices=DETECTORS, default="iforest", help="ตัวตรวจที่ใช้วาดภาพ")
    return p.parse_args()


def read_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % path)
    return img


# ---------------------------------------------------------------- feature ของแพตช์
def to_blocks(a, p):
    """แบ่ง array 2 มิติเป็นแพตช์ p x p แบบไม่ซ้อนกัน -> (ny, nx, p*p) (ตัดขอบที่ไม่ครบแพตช์ทิ้ง)"""
    ny, nx = a.shape[0] // p, a.shape[1] // p
    a = a[:ny * p, :nx * p]
    return a.reshape(ny, p, nx, p).swapaxes(1, 2).reshape(ny, nx, p * p)


def patch_features(gray, p):
    """feature 8 ตัวของทุกแพตช์ -> (ny, nx, 8) ตามลำดับใน FEATURES"""
    g = gray.astype(np.float32)
    flat = to_blocks(g - cv2.GaussianBlur(g, (0, 0), 8), p)       # ภาพเทาที่ลบพื้นหลัง
    smooth = cv2.GaussianBlur(g, (0, 0), 1)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    mag = to_blocks(cv2.magnitude(gx, gy), p)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bhat = to_blocks(cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, kernel), p)
    # structure tensor เฉลี่ยในแพตช์ -> coherence = (l1 - l2) / (l1 + l2)
    jxx = to_blocks(gx * gx, p).mean(axis=2)
    jyy = to_blocks(gy * gy, p).mean(axis=2)
    jxy = to_blocks(gx * gy, p).mean(axis=2)
    coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2) / (jxx + jyy + 1e-6)
    return np.dstack([flat.std(axis=2), flat.min(axis=2), (flat < -10).mean(axis=2),
                      mag.mean(axis=2), mag.max(axis=2),
                      bhat.mean(axis=2), bhat.max(axis=2), coherence]).astype(np.float64)


# ---------------------------------------------------------------- ตัวตรวจ 4 แบบ
class Detector:
    """ฝึกจากข้อมูลปกติ (มาตรฐานแล้ว) และให้คะแนน: ยิ่งมากยิ่งผิดปกติ"""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, Z):
        if self.kind == "iforest":
            self.model = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=4).fit(Z)
        elif self.kind == "gmm":
            self.model = GaussianMixture(n_components=3, random_state=SEED).fit(Z)
        elif self.kind == "knn":
            self.model = NearestNeighbors(n_neighbors=5).fit(Z)
        else:
            self.model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(Z)
        return self

    def score(self, Z, is_train=False):
        if self.kind == "iforest":
            return -self.model.score_samples(Z)
        if self.kind == "gmm":
            return -self.model.score_samples(Z)            # -log likelihood
        if self.kind == "knn":
            if is_train:                                    # ให้คะแนนชุดฝึกเอง: ไม่นับตัวเองเป็นเพื่อนบ้าน
                dist, _ = self.model.kneighbors(Z, n_neighbors=6)
                return dist[:, 1:].mean(axis=1)
            dist, _ = self.model.kneighbors(Z)
            return dist.mean(axis=1)                        # ระยะเฉลี่ยถึงเพื่อนบ้าน 5 ตัว
        return -self.model.decision_function(Z)


def best_f1(y, score):
    prec, rec, thr = precision_recall_curve(y, score)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.argmax(f1[:-1])) if len(f1) > 1 else 0
    return float(f1[i]), float(prec[i]), float(rec[i]), float(thr[i])


def prf(y, pred):
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    prec = tp / float(tp + fp) if tp + fp else 0.0
    rec = tp / float(tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


# ---------------------------------------------------------------- ภาพจริง cegg.jpg
def egg_mask(bgr, erode_size=15):
    """mask ของไข่แบบขั้นที่ 3: สีใน HSV -> ชิ้นใหญ่สุด -> ถมเต็ม -> หดด้วยวงรี"""
    color = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), HSV_LOW, HSV_HIGH)
    contours, _ = cv2.findContours(color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        raise SystemExit("ไม่พบพิกเซลสีไข่ในภาพ")
    mask = np.zeros(color.shape, dtype=np.uint8)
    cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
    return cv2.erode(mask, kernel)


def run_egg(det_kind, report):
    bgr = cv2.imread(EGG_PATH, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % EGG_PATH)
    p = EGG_PATCH
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = egg_mask(bgr, 15)
    F = patch_features(gray, p)
    ny, nx = F.shape[:2]
    inside = to_blocks(mask, p).min(axis=2) > 0           # แพตช์ที่อยู่ใน mask ทั้งแพตช์
    X = F[inside]
    Z = StandardScaler().fit_transform(X)
    score = Detector(det_kind).fit(Z).score(Z, is_train=True)   # ฝึกและให้คะแนนบนแพตช์ชุดเดียวกัน
    cut = float(np.quantile(score, 1.0 - EGG_TOP))
    top = np.zeros((ny, nx), dtype=bool)
    top[inside] = score >= cut
    top_px = cv2.resize(top.astype(np.uint8), (nx * p, ny * p), interpolation=cv2.INTER_NEAREST)
    top_full = np.zeros(mask.shape, dtype=np.uint8)
    top_full[:ny * p, :nx * p] = top_px

    # ขอบของ Canny 20/60 แบบขั้นที่ 3 (bilateral filter ก่อน) ใน mask
    edges = cv2.Canny(cv2.bilateralFilter(gray, 9, 50, 50), 20, 60)
    edges_in = (edges > 0) & (mask > 0)
    n_edges = int(edges_in.sum())
    n_edges_top = int((edges_in & (top_full > 0)).sum())
    n_inside, n_top = int(inside.sum()), int(top.sum())
    print()
    print("== cegg.jpg (%dx%d) แพตช์ %dx%d ตัวตรวจ %s ==" % (bgr.shape[1], bgr.shape[0], p, p, det_kind))
    print("แพตช์ใน mask ของไข่ %d แพตช์  คะแนนสูงสุด 5%% = %d แพตช์" % (n_inside, n_top))
    print("พิกเซลขอบของ Canny 20/60 ใน mask: %d  อยู่ในแพตช์คะแนนสูงสุด 5%%: %d (%.1f%%)"
          % (n_edges, n_edges_top, 100.0 * n_edges_top / max(n_edges, 1)))
    report["egg"] = {"detector": det_kind, "patches_in_mask": n_inside, "top_patches": n_top,
                     "canny_edges_in_mask": n_edges, "canny_edges_in_top": n_edges_top,
                     "fraction": round(n_edges_top / float(max(n_edges, 1)), 4)}

    smap = np.full((ny, nx), np.nan)
    smap[inside] = score
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    over = rgb.copy()
    over[top_full > 0] = (0.5 * over[top_full > 0] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    over[edges_in] = (0, 255, 0)
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    axes[0].imshow(rgb)
    axes[0].set_title("cegg.jpg")
    im = axes[1].imshow(smap, cmap="inferno")
    axes[1].set_title("anomaly score (%s, 8x8 patches in egg mask)" % det_kind)
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    axes[2].imshow(over)
    axes[2].set_title("red = top 5%% patches, green = Canny 20/60 edges (%d of %d in red)" % (n_edges_top, n_edges))
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "12_egg_%s.png" % det_kind)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("บันทึก", out)


def main():
    args = parse_args()
    p = args.patch
    if p < 4:
        raise SystemExit("--patch ต้องไม่น้อยกว่า 4")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    report = {"patch": p, "det": args.det}

    # ---------- ชุดฝึก: ผิวปกติอย่างเดียว
    X_train = np.vstack([patch_features(read_gray(os.path.join(CRACK_DIR, "normal_%d.png" % i)), p).reshape(-1, 8)
                         for i in range(1, 5)])
    scaler = StandardScaler().fit(X_train)           # มาตรฐานด้วยค่าของชุดฝึกเท่านั้น
    Z_train = scaler.transform(X_train)

    # ---------- ชุดทดสอบ
    tests = []
    for i in range(1, 5):
        gray = read_gray(os.path.join(CRACK_DIR, "test_%d.png" % i))
        gt = read_gray(os.path.join(CRACK_DIR, "test_%d_gt.png" % i)) > 127
        F = patch_features(gray, p)
        label = to_blocks(gt.astype(np.uint8), p).sum(axis=2) >= CRACK_MIN_PIXELS
        tests.append({"gray": gray, "gt": gt, "F": F, "label": label})
    X_test = np.vstack([t["F"].reshape(-1, 8) for t in tests])
    y_test = np.concatenate([t["label"].ravel() for t in tests])
    Z_test = scaler.transform(X_test)
    n_pos = int(y_test.sum())
    print("แพตช์ %dx%d: ฝึก %d แพตช์ (ปกติทั้งหมด)  ทดสอบ %d แพตช์ เป็นรอยร้าว %d (%.2f%%)"
          % (p, p, len(X_train), len(y_test), n_pos, 100.0 * n_pos / len(y_test)))
    report.update({"train_patches": int(len(X_train)), "test_patches": int(len(y_test)), "crack_patches": n_pos,
                   "all_normal_accuracy": round(1.0 - n_pos / float(len(y_test)), 4)})

    # ---------- ตัวตรวจ 4 แบบ
    print()
    print("== ตัวตรวจ (ฝึกจากผิวปกติ) ==")
    print("%-8s %8s %8s %10s %8s %8s" % ("ตัวตรวจ", "AP", "F1 สูงสุด", "precision", "recall", "วินาที"))
    scores, report["detectors"] = {}, {}
    for kind in DETECTORS:
        t = time.time()
        det = Detector(kind).fit(Z_train)
        s = det.score(Z_test)
        scores[kind] = s
        ap = float(average_precision_score(y_test, s))
        f1, pr, rc, thr = best_f1(y_test, s)
        sec = time.time() - t
        report["detectors"][kind] = {"ap": round(ap, 4), "best_f1": round(f1, 4), "precision": round(pr, 4),
                                     "recall": round(rc, 4), "seconds": round(sec, 2)}
        print("%-8s %8.4f %8.4f %10.4f %8.4f %8.1f" % (kind, ap, f1, pr, rc, sec))

    print()
    print("== average precision ของ feature เดี่ยว (ใช้ค่า feature เป็นคะแนนตรง ๆ) ==")
    report["single_feature_ap"] = {}
    for j, name in enumerate(FEATURES):
        ap = float(average_precision_score(y_test, FEATURE_SIGN[j] * X_test[:, j]))
        report["single_feature_ap"][name] = round(ap, 4)
        print("  %-10s %.4f%s" % (name, ap, "  (กลับเครื่องหมาย: ค่าน้อย = ผิดปกติ)" if FEATURE_SIGN[j] < 0 else ""))
    print("accuracy ของการทำนายว่าปกติทุกแพตช์: %.4f" % report["all_normal_accuracy"])

    # ---------- Canny
    print()
    print("== Canny (เบลอ Gaussian 5x5 ก่อน) แพตช์ที่มีพิกเซลขอบ = ทำนายเป็นรอยร้าว ==")
    print("%-8s %10s %8s %8s %12s" % ("low/high", "precision", "recall", "F1", "แพตช์ที่ทาย"))
    report["canny"] = []
    for lo, hi in CANNY_PAIRS:
        pred = np.concatenate([
            (to_blocks(cv2.Canny(cv2.GaussianBlur(t["gray"], (5, 5), 0), lo, hi), p).max(axis=2) > 0).ravel()
            for t in tests])
        pr, rc, f1 = prf(y_test, pred)
        report["canny"].append({"low": lo, "high": hi, "precision": round(pr, 4), "recall": round(rc, 4),
                                "f1": round(f1, 4), "predicted": int(pred.sum())})
        print("%-8s %10.4f %8.4f %8.4f %12d" % ("%d/%d" % (lo, hi), pr, rc, f1, int(pred.sum())))

    # ---------- กราฟ precision-recall
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for kind in DETECTORS:
        prec, rec, _ = precision_recall_curve(y_test, scores[kind])
        ax.plot(rec, prec, label="%s (AP %.3f)" % (kind, report["detectors"][kind]["ap"]))
    for c in report["canny"]:
        ax.plot(c["recall"], c["precision"], "k^")
        ax.annotate("%d/%d" % (c["low"], c["high"]), (c["recall"], c["precision"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.plot([], [], "k^", label="Canny low/high")
    ax.axhline(n_pos / float(len(y_test)), color="gray", linestyle=":", label="crack fraction")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Crack patches %dx%d: precision-recall" % (p, p))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "12_pr_p%d.png" % p)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print()
    print("บันทึก", out)

    # ---------- แผนที่คะแนนของ test_1 (ตัวตรวจที่เลือก)
    t1 = tests[0]
    n1 = t1["label"].size
    smap = scores[args.det][:n1].reshape(t1["label"].shape)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(t1["gray"], cmap="gray")
    axes[0].set_title("test_1")
    axes[1].imshow(t1["gt"], cmap="gray")
    axes[1].set_title("ground truth (%d crack patches)" % int(t1["label"].sum()))
    im = axes[2].imshow(smap, cmap="inferno")
    axes[2].set_title("anomaly score per %dx%d patch (%s)" % (p, p, args.det))
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "12_map_test1_p%d_%s.png" % (p, args.det))
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("บันทึก", out)

    # ---------- ภาพจริง
    run_egg(args.det, report)

    report["total_seconds"] = round(time.time() - t0, 1)
    out = os.path.join(RESULTS_DIR, "12_crack_p%d_%s.json" % (p, args.det))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("บันทึก", out)
    print("เวลารวม %.1f วินาที" % report["total_seconds"])


if __name__ == "__main__":
    main()
