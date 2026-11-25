"""ขั้นที่ 6: สอนตัวจำแนกสีของพิกเซลใน balloon.jpg เป็น 6 คลาสจากเส้นที่ลากกำกับ

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/pixel_classifier.py
"""
import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ---------- 1) ค่าที่กำหนด ----------
LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab1_color/02_lab
REPO_DIR = LAB_DIR.parents[2]
IMAGE_PATH = REPO_DIR / "images" / "balloon.jpg"
REF_PATH = LAB_DIR / "data" / "balloon_ref.png"
RESULT_DIR = LAB_DIR / "results"

SEED = 0
CLASS_NAMES = ["wall", "orange", "red", "yellow_green", "purple", "cyan"]      # คลาส 0-5
CLASS_NAMES_TH = ["ผนัง", "ส้ม", "แดง", "เหลืองอมเขียว", "ม่วง", "ฟ้า"]
N_CLASSES = len(CLASS_NAMES)
# ป้ายในเฉลย (0-7) -> คลาส (0-5): 0 พื้นหลัง, 1 ส้มซ้าย, 2 ส้มขวา, 3 แดงกลม, 4 เหลืองอมเขียว, 5 หัวใจแดง, 6 ม่วง, 7 ฟ้า
REF_TO_CLASS = np.array([0, 1, 1, 2, 3, 2, 4, 5], np.uint8)
CLASS_RGB = np.array([[200, 200, 200], [255, 150, 30], [220, 30, 30],
                      [190, 220, 40], [150, 90, 200], [40, 200, 220]]) / 255.0

# เส้นที่ลากกำกับ: (คลาส, แถวเริ่ม, คอลัมน์เริ่ม, แถวจบ, คอลัมน์จบ)
SCRIBBLES = [
    (0, 30, 30, 30, 760), (0, 60, 60, 280, 60), (0, 150, 520, 150, 770),
    (0, 512, 20, 512, 770), (0, 200, 150, 120, 250),
    (1, 190, 180, 350, 250), (1, 230, 700, 330, 760), (1, 380, 780, 460, 785),
    (2, 200, 610, 490, 610), (2, 380, 490, 430, 770), (2, 210, 500, 330, 470),
    (3, 80, 370, 290, 370), (3, 180, 280, 180, 470),
    (4, 300, 100, 480, 160), (4, 390, 20, 390, 240),
    (5, 320, 370, 490, 370), (5, 400, 275, 400, 465),
]

GP_SAMPLES = 400      # จำนวนพิกเซลที่ใช้ฝึก Gaussian process
GP_STEP = 6           # ทำนายทุก 6 พิกเซล
AL_POINTS = 6         # จำนวนจุดที่เพิ่มใน active learning
AL_BOX = 15           # กรอบ 15x15
AL_MIN_DIST = 60      # ระยะห่างขั้นต่ำระหว่างจุด
N_RANDOM_SETS = 5     # จำนวนชุดสุ่มที่ใช้เทียบ


# ---------- 2) ข้อมูลฝึกจากเส้นที่ลาก ----------
def scribble_pixels(shape):
    """คืน rows, cols, labels, groups ของพิกเซลบนเส้นหนา 1 พิกเซล (groups = หมายเลขเส้น)"""
    taken = np.zeros(shape, bool)
    rows, cols, labels, groups = [], [], [], []
    for line_id, (cls, r1, c1, r2, c2) in enumerate(SCRIBBLES):
        canvas = np.zeros(shape, np.uint8)
        cv2.line(canvas, (c1, r1), (c2, r2), 255, 1)        # OpenCV ใช้พิกัด (x, y) = (คอลัมน์, แถว)
        rr, cc = np.nonzero(canvas)
        keep = ~taken[rr, cc]                                # พิกเซลตรงจุดตัดของ 2 เส้น นับให้เส้นแรกเส้นเดียว
        rr, cc = rr[keep], cc[keep]
        taken[rr, cc] = True
        rows.append(rr)
        cols.append(cc)
        labels.append(np.full(len(rr), cls))
        groups.append(np.full(len(rr), line_id))
    return (np.concatenate(rows), np.concatenate(cols),
            np.concatenate(labels).astype(int), np.concatenate(groups).astype(int))


# ---------- 3) ตัวจำแนก 5 แบบ ----------
def make_classifiers():
    return {
        "nearest_mean": NearestCentroid(),                                       # ระยะ Euclidean
        "qda": QuadraticDiscriminantAnalysis(reg_param=0.01),                    # ระยะ Mahalanobis รายคลาส
        "knn": KNeighborsClassifier(n_neighbors=5),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10)),     # ปรับสเกลก่อน
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=4),
    }


# ---------- 4) ตัววัด ----------
def metrics(pred, truth):
    """accuracy, IoU รายคลาส, mIoU เทียบกับเฉลย (อาร์เรย์ 1 มิติ)"""
    acc = float((pred == truth).mean())
    ious = []
    for c in range(N_CLASSES):
        union = np.logical_or(pred == c, truth == c).sum()
        inter = np.logical_and(pred == c, truth == c).sum()
        ious.append(float(inter / union) if union else 0.0)
    return {"accuracy": round(acc, 4), "iou": [round(v, 4) for v in ious],
            "miou": round(float(np.mean(ious)), 4)}


def fit_and_score(x_train, y_train, x_all, truth):
    """ฝึกตัวจำแนกทั้ง 5 แบบ ทำนายทั้งภาพ คืนตัววัดและแผนที่คลาส"""
    scores, maps = {}, {}
    for name, clf in make_classifiers().items():
        t_start = time.time()
        clf.fit(x_train, y_train)
        pred = clf.predict(x_all).astype(np.uint8)
        scores[name] = metrics(pred, truth)
        scores[name]["seconds"] = round(time.time() - t_start, 2)   # เวลาฝึก + ทำนายทั้งภาพ
        maps[name] = pred
    return scores, maps


def add_boxes(points, truth_map, lab):
    """คืน feature และป้าย (จากเฉลย) ของทุกพิกเซลในกรอบ AL_BOX x AL_BOX รอบแต่ละจุด"""
    half = AL_BOX // 2
    xs, ys = [], []
    for r, c in points:
        xs.append(lab[r - half:r + half + 1, c - half:c + half + 1].reshape(-1, 3))
        ys.append(truth_map[r - half:r + half + 1, c - half:c + half + 1].ravel())
    return np.concatenate(xs), np.concatenate(ys).astype(int)


def pick_uncertain_points(unc_mean, n_points, min_dist, margin):
    """เลือกจุดที่ค่าสูงสุดทีละจุด โดยห่างจากจุดที่เลือกแล้วอย่างน้อย min_dist พิกเซล"""
    score = unc_mean.copy()
    score[:margin] = -1
    score[-margin:] = -1
    score[:, :margin] = -1
    score[:, -margin:] = -1
    rr, cc = np.mgrid[0:score.shape[0], 0:score.shape[1]]
    points = []
    for _ in range(n_points):
        r, c = np.unravel_index(np.argmax(score), score.shape)
        points.append((int(r), int(c), float(unc_mean[r, c])))
        score[(rr - r) ** 2 + (cc - c) ** 2 < min_dist ** 2] = -1
    return points


def main():
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR)
    ref = cv2.imread(str(REF_PATH), cv2.IMREAD_UNCHANGED)
    if img is None or ref is None:
        raise FileNotFoundError("อ่าน balloon.jpg หรือ balloon_ref.png ไม่ได้")
    if ref.ndim == 3:
        ref = ref[:, :, 0]
    h, w = img.shape[:2]
    truth_map = REF_TO_CLASS[ref]                       # เฉลย 6 คลาส
    truth = truth_map.ravel()

    # ----- feature: Lab ของภาพที่เบลอ Gaussian 5x5 -----
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    lab = cv2.cvtColor(blur.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)   # L 0-100, a*, b*
    x_all = lab.reshape(-1, 3).astype(np.float64)

    rows, cols, y, groups = scribble_pixels((h, w))
    x = lab[rows, cols].astype(np.float64)
    agree = float((truth_map[rows, cols] == y).mean())
    print(f"ภาพ {img.shape} · พิกเซลฝึกจากเส้น {len(y):,} พิกเซล จาก {len(SCRIBBLES)} เส้น")
    per_class = {CLASS_NAMES[c]: int((y == c).sum()) for c in range(N_CLASSES)}
    print(f"  จำนวนต่อคลาส: {per_class}")
    print(f"  ป้ายของเส้นตรงกับเฉลย {100 * agree:.1f}% ของพิกเซลบนเส้น")

    # ---------- 5) cross-validation 2 แบบ + วัดกับเฉลยทั้งภาพ ----------
    cv_pixel = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_line = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_results = {}
    for name, clf in make_classifiers().items():
        s_pix = cross_val_score(clf, x, y, cv=cv_pixel)
        s_line = cross_val_score(clf, x, y, groups=groups, cv=cv_line)
        cv_results[name] = {"cv_pixel": round(float(s_pix.mean()), 4), "cv_pixel_std": round(float(s_pix.std()), 4),
                            "cv_line": round(float(s_line.mean()), 4), "cv_line_std": round(float(s_line.std()), 4),
                            "cv_line_folds": [round(float(v), 4) for v in s_line]}
    base_scores, base_maps = fit_and_score(x, y, x_all, truth)

    print("\nก่อนเพิ่มจุด: cross-validation 5 ส่วน (accuracy) และผลเทียบเฉลยทั้งภาพ")
    print(f"  {'ตัวจำแนก':<15}{'CV พิกเซล':>10}{'CV เส้น':>9}{'accuracy':>10}{'mIoU':>8}{'วินาที':>8}   IoU รายคลาส {CLASS_NAMES}")
    for name in base_scores:
        s = base_scores[name]
        print(f"  {name:<15}{cv_results[name]['cv_pixel']:>10.4f}{cv_results[name]['cv_line']:>9.4f}"
              f"{s['accuracy']:>10.4f}{s['miou']:>8.4f}{s['seconds']:>8.2f}   {s['iou']}")

    # ---------- 6) Gaussian process classifier + แผนที่ความไม่แน่ใจ ----------
    rng = np.random.default_rng(SEED)
    gp_idx = rng.choice(len(y), size=min(GP_SAMPLES, len(y)), replace=False)
    gp = make_pipeline(
        StandardScaler(),
        GaussianProcessClassifier(kernel=ConstantKernel(1.0) * RBF(length_scale=1.0), random_state=SEED),
    )
    t_gp = time.time()
    gp.fit(x[gp_idx], y[gp_idx])
    grid_r, grid_c = np.arange(0, h, GP_STEP), np.arange(0, w, GP_STEP)      # ทำนายทุก 6 พิกเซล
    lab_grid = lab[np.ix_(grid_r, grid_c)].reshape(-1, 3).astype(np.float64)
    proba = gp.predict_proba(lab_grid)
    gp_seconds = time.time() - t_gp                                          # เวลาฝึก + ทำนายบนตาราง
    gp_classes = gp.classes_
    gp_pred = gp_classes[proba.argmax(axis=1)]
    unc_grid = (1.0 - proba.max(axis=1)).reshape(len(grid_r), len(grid_c))  # ความไม่แน่ใจ = 1 - ความน่าจะเป็นสูงสุด
    truth_grid = truth_map[np.ix_(grid_r, grid_c)].ravel()
    wrong = gp_pred != truth_grid
    auroc = float(roc_auc_score(wrong, unc_grid.ravel())) if 0 < wrong.sum() < len(wrong) else float("nan")
    gp_scores = metrics(gp_pred, truth_grid)
    # cross-validation ของ GP บนตัวอย่าง 400 พิกเซลชุดเดียวกับที่ใช้ฝึก
    gp_cv_pixel = cross_val_score(gp, x[gp_idx], y[gp_idx], cv=cv_pixel)
    gp_cv_line = cross_val_score(gp, x[gp_idx], y[gp_idx], groups=groups[gp_idx], cv=cv_line)
    gp_info = {
        "n_train": int(len(gp_idx)), "grid_step": GP_STEP, "grid_points": int(len(truth_grid)),
        "kernel": str(gp[-1].kernel_), "seconds": round(gp_seconds, 2),
        "cv_pixel": round(float(gp_cv_pixel.mean()), 4), "cv_line": round(float(gp_cv_line.mean()), 4),
        "accuracy": gp_scores["accuracy"], "miou": gp_scores["miou"],
        "iou": gp_scores["iou"], "error_rate": round(float(wrong.mean()), 4), "auroc": round(auroc, 4),
        "mean_uncertainty_correct": round(float(unc_grid.ravel()[~wrong].mean()), 4),
        "mean_uncertainty_wrong": round(float(unc_grid.ravel()[wrong].mean()), 4) if wrong.any() else None,
    }
    print(f"\nGaussian process (ฝึก {len(gp_idx)} พิกเซล, ทำนาย {len(truth_grid):,} จุดบนตารางทุก {GP_STEP} พิกเซล)")
    print(f"  accuracy {gp_scores['accuracy']:.4f} · mIoU {gp_scores['miou']:.4f} · ทายผิด {100 * wrong.mean():.2f}%")
    print(f"  CV พิกเซล {gp_info['cv_pixel']:.4f} · CV เส้น {gp_info['cv_line']:.4f} (บนตัวอย่าง {len(gp_idx)} พิกเซล) · "
          f"เวลาฝึก + ทำนาย {gp_seconds:.2f} วินาที")
    print(f"  AUROC ของความไม่แน่ใจในการจับพิกเซลที่ทายผิด = {auroc:.4f}")
    print(f"  ความไม่แน่ใจเฉลี่ย: พิกเซลที่ทายถูก {gp_info['mean_uncertainty_correct']} · "
          f"พิกเซลที่ทายผิด {gp_info['mean_uncertainty_wrong']}")

    # ---------- 7) active learning 1 รอบ ----------
    unc_full = cv2.resize(unc_grid.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    unc_mean = cv2.blur(unc_full, (AL_BOX, AL_BOX))            # ค่าเฉลี่ยในหน้าต่าง 15x15
    half = AL_BOX // 2
    picked = pick_uncertain_points(unc_mean, AL_POINTS, AL_MIN_DIST, margin=half)
    al_points = [(r, c) for r, c, _ in picked]
    x_add, y_add = add_boxes(al_points, truth_map, lab)
    al_scores, al_maps = fit_and_score(np.vstack([x, x_add]), np.concatenate([y, y_add]), x_all, truth)
    print(f"\nactive learning: {AL_POINTS} จุดที่ความไม่แน่ใจเฉลี่ย {AL_BOX}x{AL_BOX} สูงสุด (ห่างกัน >= {AL_MIN_DIST} px)")
    for r, c, s in picked:
        print(f"  (แถว {r:>3}, คอลัมน์ {c:>3})  ความไม่แน่ใจเฉลี่ย {s:.3f}  ป้ายจากเฉลยที่จุดกลาง: "
              f"{CLASS_NAMES[truth_map[r, c]]}")

    # สุ่ม 6 จุด 5 ชุดไว้เทียบ
    random_runs = []
    for s in range(N_RANDOM_SETS):
        rng_s = np.random.default_rng(s)
        pts = [(int(rng_s.integers(half, h - half)), int(rng_s.integers(half, w - half))) for _ in range(AL_POINTS)]
        xr, yr = add_boxes(pts, truth_map, lab)
        sc, _ = fit_and_score(np.vstack([x, xr]), np.concatenate([y, yr]), x_all, truth)
        random_runs.append({"seed": s, "points": pts, "scores": sc})

    print(f"\nmIoU เทียบเฉลยทั้งภาพ: ก่อนเพิ่ม · หลังเพิ่ม {AL_POINTS} จุดไม่แน่ใจ · หลังเพิ่ม {AL_POINTS} จุดสุ่ม "
          f"(เฉลี่ย {N_RANDOM_SETS} ชุด ± ส่วนเบี่ยงเบน)")
    print(f"  {'ตัวจำแนก':<15}{'ก่อน':>8}{'ไม่แน่ใจ':>10}{'สุ่มเฉลี่ย':>11}{'± sd':>8}{'สุ่มต่ำสุด':>11}{'สุ่มสูงสุด':>11}"
          f"{'acc ก่อน':>10}{'acc หลัง':>10}{'acc สุ่ม':>10}")
    active_summary = {}
    for name in base_scores:
        rm = np.array([run["scores"][name]["miou"] for run in random_runs])
        ra = np.array([run["scores"][name]["accuracy"] for run in random_runs])
        active_summary[name] = {
            "miou_before": base_scores[name]["miou"], "miou_active": al_scores[name]["miou"],
            "miou_random_mean": round(float(rm.mean()), 4), "miou_random_std": round(float(rm.std()), 4),
            "miou_random_min": round(float(rm.min()), 4), "miou_random_max": round(float(rm.max()), 4),
            "miou_random_each": [round(float(v), 4) for v in rm],
            "acc_before": base_scores[name]["accuracy"], "acc_active": al_scores[name]["accuracy"],
            "acc_random_mean": round(float(ra.mean()), 4),
            "iou_active": al_scores[name]["iou"],
        }
        a = active_summary[name]
        print(f"  {name:<15}{a['miou_before']:>8.4f}{a['miou_active']:>10.4f}{a['miou_random_mean']:>11.4f}"
              f"{a['miou_random_std']:>8.4f}{a['miou_random_min']:>11.4f}{a['miou_random_max']:>11.4f}"
              f"{a['acc_before']:>10.4f}{a['acc_active']:>10.4f}{a['acc_random_mean']:>10.4f}")

    best = max(al_scores, key=lambda n: al_scores[n]["miou"])
    best_map = al_maps[best].reshape(h, w)
    print(f"\nตัวจำแนกที่ mIoU สูงที่สุดหลังเพิ่มจุด: {best} (mIoU {al_scores[best]['miou']:.4f}, "
          f"accuracy {al_scores[best]['accuracy']:.4f})")
    print(f"  IoU รายคลาส {dict(zip(CLASS_NAMES, al_scores[best]['iou']))}")

    # ---------- 8) บันทึกผล ----------
    out_map = RESULT_DIR / "6_classmap.png"
    cv2.imwrite(str(out_map), best_map)                         # ค่าพิกเซล = หมายเลขคลาส 0-5

    cmap = ListedColormap(CLASS_RGB)
    fig, axes = plt.subplots(1, 3, figsize=(24, 6.2))
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    for cls, r1, c1, r2, c2 in SCRIBBLES:
        axes[0].plot([c1, c2], [r1, r2], color="black", linewidth=4)
        axes[0].plot([c1, c2], [r1, r2], color=CLASS_RGB[cls], linewidth=2)
    axes[0].set_title(f"Scribbles: {len(SCRIBBLES)} lines, {len(y)} training pixels")
    axes[1].imshow(best_map, cmap=cmap, vmin=-0.5, vmax=N_CLASSES - 0.5, interpolation="nearest")
    axes[1].set_title(f"Class map: {best} after adding {AL_POINTS} points "
                      f"(mIoU {al_scores[best]['miou']:.3f}, acc {al_scores[best]['accuracy']:.3f})")
    handles = [plt.Line2D([0], [0], marker="s", linestyle="", color=CLASS_RGB[c], markersize=10,
                          label=f"{c} {CLASS_NAMES[c]}") for c in range(N_CLASSES)]
    axes[1].legend(handles=handles, loc="lower center", ncol=6, fontsize=8, framealpha=0.9)
    im = axes[2].imshow(unc_full, cmap="magma", vmin=0, vmax=max(float(unc_full.max()), 1e-6))
    for i, (r, c) in enumerate(al_points):
        axes[2].add_patch(plt.Rectangle((c - half, r - half), AL_BOX, AL_BOX, fill=False, edgecolor="cyan", linewidth=1.5))
        axes[2].annotate(str(i + 1), (c, r), color="cyan", fontsize=11, fontweight="bold",
                         textcoords="offset points", xytext=(9, -4))
    fig.colorbar(im, ax=axes[2], fraction=0.035, label="uncertainty = 1 - max probability")
    axes[2].set_title(f"GP uncertainty (AUROC for errors {auroc:.3f}); boxes = {AL_POINTS} queried points")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    out_img = RESULT_DIR / "6_classifier.jpg"
    fig.savefig(str(out_img), dpi=100)
    plt.close(fig)

    elapsed = time.time() - t0
    out_json = RESULT_DIR / "6_classifier.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "image": "images/balloon.jpg", "feature": "Lab of Gaussian 5x5 blurred image",
            "classes": CLASS_NAMES, "classes_th": CLASS_NAMES_TH,
            "scribbles": {"n_lines": len(SCRIBBLES), "n_pixels": int(len(y)), "pixels_per_class": per_class,
                          "label_agreement_with_reference": round(agree, 4)},
            "cross_validation": cv_results, "full_image_before": base_scores,
            "gaussian_process": gp_info,
            "active_learning": {
                "box": AL_BOX, "min_dist": AL_MIN_DIST,
                "points": [{"row": r, "col": c, "mean_uncertainty": round(s, 4),
                            "label": CLASS_NAMES[truth_map[r, c]]} for r, c, s in picked],
                "full_image_after": al_scores, "summary": active_summary,
                "random_sets": [{"seed": run["seed"], "points": run["points"],
                                 "miou": {n: run["scores"][n]["miou"] for n in run["scores"]}}
                                for run in random_runs],
            },
            "best_after_active": {"classifier": best, **al_scores[best]},
            "elapsed_seconds": round(elapsed, 1),
        }, f, ensure_ascii=False, indent=2)
    print(f"\nบันทึก {out_img}\nบันทึก {out_json}\nบันทึก {out_map}\nใช้เวลา {elapsed:.1f} วินาที")


if __name__ == "__main__":
    main()
