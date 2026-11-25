"""binarize_ml.py - เทียบการแบ่งขาวดำแบบ "เลือกเส้นแบ่ง" กับ "ตัวจำแนกพิกเซลที่เรียนรู้จากตัวอย่าง"

วิธีรัน (รันจากโฟลเดอร์ 02_lab ใน container):
    python code/binarize_ml.py --clf rf --n 20000
        --clf  ชนิดของตัวจำแนก: rf | hgb | logreg
        --n    จำนวนพิกเซลที่สุ่มจากหน้าฝึกแต่ละหน้า (ตัวหนังสือครึ่งหนึ่ง กระดาษครึ่งหนึ่ง)

ผลที่ได้ (โฟลเดอร์ results/):
    8_page_shaded_<clf>_n<n>.png   ภาพเทียบทุกวิธีบน page_shaded
    8_page_hard_<clf>_n<n>.png     ภาพเทียบทุกวิธีบน page_hard
    8_scan_<clf>_n<n>.png          scan.jpeg แถว 700-1100 คอลัมน์ 0-700
    8_binarize_<clf>_n<n>.json     ตัวเลขทั้งหมด
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # ไม่มีหน้าจอใน container จึงวาดลงไฟล์อย่างเดียว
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
LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
DATA_DIR = os.path.join(LAB_DIR, "data")
RESULTS_DIR = os.path.join(LAB_DIR, "results")
REPO_IMAGES = os.path.normpath(os.path.join(LAB_DIR, "..", "..", "..", "images"))

WINDOWS = (15, 31, 61)
FEATURE_NAMES = ["gray", "sobel_mag"]
for _w in WINDOWS:
    FEATURE_NAMES += ["mean%d" % _w, "std%d" % _w, "diff%d" % _w, "norm%d" % _w]
SEED = 0


def parse_args():
    p = argparse.ArgumentParser(description="threshold vs pixel classifier")
    p.add_argument("--clf", choices=["rf", "hgb", "logreg"], default="rf",
                   help="ชนิดของตัวจำแนก")
    p.add_argument("--n", type=int, default=20000,
                   help="จำนวนพิกเซลที่สุ่มจากหน้าฝึกแต่ละหน้า")
    return p.parse_args()


def read_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % path)
    return img


def read_gt(path):
    """เฉลย: ตัวหนังสือเป็น 0 -> คืน mask แบบ bool ที่ True = ตัวหนังสือ"""
    return read_gray(path) < 128


def iou_and_fp(pred_text, gt_text):
    """IoU ของพิกเซลตัวหนังสือ และจำนวนพิกเซลกระดาษที่ถูกตัดสินเป็นหมึก (false positive)"""
    inter = np.logical_and(pred_text, gt_text).sum()
    union = np.logical_or(pred_text, gt_text).sum()
    fp = np.logical_and(pred_text, ~gt_text).sum()
    return (float(inter) / float(union) if union else 0.0), int(fp)


# ---------------------------------------------------------------- เส้นแบ่งของค่าเทา
def thr_otsu(gray):
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t)


def _sample_values(gray, n=200000):
    v = gray.reshape(-1, 1).astype(np.float64)
    if len(v) > n:
        idx = np.random.default_rng(SEED).choice(len(v), n, replace=False)
        v = v[idx]
    return v


def thr_kmeans(gray):
    km = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(_sample_values(gray))
    c = np.sort(km.cluster_centers_.ravel())
    return float((c[0] + c[1]) / 2.0)  # กึ่งกลางของจุดศูนย์กลาง 2 กลุ่ม


def thr_gmm(gray):
    gm = GaussianMixture(n_components=2, random_state=SEED).fit(_sample_values(gray))
    means = gm.means_.ravel()
    dark = int(np.argmin(means))
    xs = np.linspace(means.min(), means.max(), 2001)
    p_dark = gm.predict_proba(xs.reshape(-1, 1))[:, dark]
    below = np.where(p_dark < 0.5)[0]  # จุดแรกที่กลุ่มสว่างชนะ = จุดที่ความน่าจะเป็นเท่ากัน
    if len(below) == 0:
        return float(means.mean())
    return float(xs[below[0]])


def threshold_study(shaded, gt_text):
    """Otsu / k-means / GMM บนหน้าแสงไม่เท่า และหน้าเดียวกันที่แสงเท่า"""
    rng = np.random.default_rng(SEED)
    flat = np.where(gt_text, 60.0, 230.0) + rng.normal(0, 6, gt_text.shape)
    flat = np.clip(flat, 0, 255).astype(np.uint8)
    out = {}
    for name, img in (("page_shaded", shaded), ("page_flat", flat)):
        out[name] = {}
        for mname, fn in (("otsu", thr_otsu), ("kmeans", thr_kmeans), ("gmm", thr_gmm)):
            t = fn(img)
            iou, fp = iou_and_fp(img <= t, gt_text)
            out[name][mname] = {"threshold": round(t, 2), "iou": round(iou, 4), "fp": fp}
    return out


# ---------------------------------------------------------------- feature ของพิกเซล
def pixel_features(gray):
    """คืน array (H, W, 14) ตามลำดับใน FEATURE_NAMES"""
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    feats = [g, cv2.magnitude(gx, gy)]
    for w in WINDOWS:
        mean = cv2.blur(g, (w, w))
        sq = cv2.blur(g * g, (w, w))
        std = np.sqrt(np.maximum(sq - mean * mean, 0))
        diff = g - mean
        feats += [mean, std, diff, diff / (std + 1.0)]
    return np.dstack(feats)


def sample_balanced(feat, gt_text, n, rng):
    """สุ่ม n พิกเซล: ตัวหนังสือ n/2 กระดาษ n/2 -> (X, y) โดย y=1 คือตัวหนังสือ"""
    half = n // 2
    flat_gt = gt_text.ravel()
    idx_text = np.flatnonzero(flat_gt)
    idx_paper = np.flatnonzero(~flat_gt)
    pick_t = rng.choice(idx_text, min(half, len(idx_text)), replace=False)
    pick_p = rng.choice(idx_paper, min(half, len(idx_paper)), replace=False)
    idx = np.concatenate([pick_t, pick_p])
    X = feat.reshape(-1, feat.shape[2])[idx]
    y = flat_gt[idx].astype(np.uint8)
    return X, y


def build_train_set(n_per_page):
    rng = np.random.default_rng(SEED)
    Xs, ys = [], []
    for i in range(1, 7):  # ใช้เฉพาะ train_1..train_6 ไม่แตะหน้าทดสอบ
        img = read_gray(os.path.join(DATA_DIR, "train_pages", "train_%d.png" % i))
        gt = read_gt(os.path.join(DATA_DIR, "train_pages", "train_%d_gt.png" % i))
        X, y = sample_balanced(pixel_features(img), gt, n_per_page, rng)
        Xs.append(X)
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


def make_classifier(kind):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=5,
                                      random_state=SEED, n_jobs=4)
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=200, random_state=SEED)
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=1000, random_state=SEED))


def predict_text(clf, feat):
    h, w, d = feat.shape
    return clf.predict(feat.reshape(-1, d)).reshape(h, w).astype(bool)


# ---------------------------------------------------------------- วิธีดั้งเดิมที่ใช้เทียบ
def classical_masks(gray):
    """คืน dict ชื่อวิธี -> mask ตัวหนังสือ (True = หมึก)"""
    t = thr_otsu(gray)
    adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 31, 20)
    return {
        "otsu": gray <= t,
        "adaptive": adaptive == 0,
        "niblack": gray < threshold_niblack(gray, window_size=31, k=0.2),
        "sauvola": gray < threshold_sauvola(gray, window_size=31, k=0.2),
    }


def show_mask(ax, text_mask, title):
    ax.imshow(np.where(text_mask, 0, 255).astype(np.uint8), cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    args = parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    tag = "%s_n%d" % (args.clf, args.n)
    t0 = time.time()
    report = {"clf": args.clf, "n_per_page": args.n}

    # ---------- 1) เส้นแบ่งของค่าเทา 3 วิธี บนหน้าแสงไม่เท่า / แสงเท่า
    shaded = read_gray(os.path.join(DATA_DIR, "page_shaded.png"))
    gt_shaded = read_gt(os.path.join(DATA_DIR, "page_gt.png"))
    report["threshold_study"] = threshold_study(shaded, gt_shaded)
    print("== เส้นแบ่งของค่าเทา (threshold / IoU / กระดาษที่กลายเป็นหมึก) ==")
    for page, d in report["threshold_study"].items():
        for m, r in d.items():
            print("  %-12s %-7s t=%7.2f  IoU=%.4f  FP=%d" % (page, m, r["threshold"], r["iou"], r["fp"]))

    # ---------- 2) ฝึกตัวจำแนกพิกเซล
    X, y = build_train_set(args.n)
    clf = make_classifier(args.clf)
    t_fit = time.time()
    clf.fit(X, y)
    report["train_pixels"] = int(len(y))
    report["fit_seconds"] = round(time.time() - t_fit, 2)
    report["train_accuracy"] = round(float(clf.score(X, y)), 4)
    print("ฝึก %s ด้วย %d พิกเซล ใช้ %.1f วินาที (accuracy บนชุดฝึก %.4f)"
          % (args.clf, len(y), report["fit_seconds"], report["train_accuracy"]))

    # ---------- 3) ทดสอบบน 2 หน้า
    tests = (("page_shaded", "page_shaded.png", "page_gt.png"),
             ("page_hard", "page_hard.png", "page_hard_gt.png"))
    report["test"] = {}
    hard_feat = hard_gt = None
    for name, img_file, gt_file in tests:
        gray = read_gray(os.path.join(DATA_DIR, img_file))
        gt = read_gt(os.path.join(DATA_DIR, gt_file))
        feat = pixel_features(gray)
        masks = classical_masks(gray)
        masks[args.clf] = predict_text(clf, feat)
        if name == "page_hard":
            hard_feat, hard_gt = feat, gt

        report["test"][name] = {}
        print("== %s ==" % name)
        fig, axes = plt.subplots(2, 4, figsize=(18, 9))
        axes = axes.ravel()
        axes[0].imshow(gray, cmap="gray", vmin=0, vmax=255)
        axes[0].set_title(name, fontsize=9)
        axes[0].axis("off")
        show_mask(axes[1], gt, "ground truth")
        for ax, (m, mask) in zip(axes[2:], masks.items()):
            iou, fp = iou_and_fp(mask, gt)
            report["test"][name][m] = {"iou": round(iou, 4), "fp": fp}
            print("  %-9s IoU=%.4f  FP=%d" % (m, iou, fp))
            show_mask(ax, mask, "%s  IoU=%.3f  FP=%d" % (m, iou, fp))
        for ax in axes[2 + len(masks):]:
            ax.axis("off")
        fig.tight_layout()
        out = os.path.join(RESULTS_DIR, "8_%s_%s.png" % (name, tag))
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print("  บันทึก", out)

    # ---------- 4) permutation importance บน page_hard 10000 พิกเซล (ตัวหนังสือครึ่งหนึ่ง)
    Xp, yp = sample_balanced(hard_feat, hard_gt, 10000, np.random.default_rng(SEED))
    pi = permutation_importance(clf, Xp, yp, n_repeats=5, random_state=SEED, n_jobs=4)
    order = np.argsort(pi.importances_mean)[::-1]
    report["permutation_importance"] = [
        {"feature": FEATURE_NAMES[i], "mean": round(float(pi.importances_mean[i]), 4),
         "std": round(float(pi.importances_std[i]), 4)} for i in order]
    print("== permutation importance 5 อันดับแรก (accuracy ที่ลดลงเมื่อสลับค่า feature) ==")
    for r in report["permutation_importance"][:5]:
        print("  %-10s %.4f +/- %.4f" % (r["feature"], r["mean"], r["std"]))

    # ---------- 5) ภาพจริง scan.jpeg แถว 700-1100 คอลัมน์ 0-700
    scan = read_gray(os.path.join(REPO_IMAGES, "scan.jpeg"))
    r0, r1, c0, c1 = 700, 1100, 0, 700
    crop = scan[r0:r1, c0:c1]
    scan_feat = pixel_features(scan)[r0:r1, c0:c1]  # คิด feature ทั้งภาพก่อนแล้วค่อยตัด ขอบจะได้ไม่เพี้ยน
    scan_masks = {
        "adaptive": (cv2.adaptiveThreshold(scan, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, 31, 20) == 0)[r0:r1, c0:c1],
        "sauvola": (scan < threshold_sauvola(scan, window_size=31, k=0.2))[r0:r1, c0:c1],
        args.clf: predict_text(clf, scan_feat),
    }
    fig, axes = plt.subplots(2, 2, figsize=(16, 9.5))
    axes = axes.ravel()
    axes[0].imshow(crop, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("scan.jpeg rows 700-1100, cols 0-700", fontsize=9)
    axes[0].axis("off")
    report["scan_ink_fraction"] = {}
    for ax, (m, mask) in zip(axes[1:], scan_masks.items()):
        frac = float(mask.mean())
        report["scan_ink_fraction"][m] = round(frac, 4)
        show_mask(ax, mask, "%s  ink=%.1f%%" % (m, 100 * frac))
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "8_scan_%s.png" % tag)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("บันทึก", out)

    report["total_seconds"] = round(time.time() - t0, 1)
    out = os.path.join(RESULTS_DIR, "8_binarize_%s.json" % tag)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("บันทึก", out)
    print("เวลารวม %.1f วินาที" % report["total_seconds"])


if __name__ == "__main__":
    main()
