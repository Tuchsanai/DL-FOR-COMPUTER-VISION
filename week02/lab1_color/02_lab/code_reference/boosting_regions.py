"""ขั้นที่ 14: เทียบตัวจำแนกตระกูลต้นไม้บนโจทย์ลูกโป่งของขั้นที่ 6 และวาดเขตตัดสินใจในระนาบ a*-b*

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/boosting_regions.py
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
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------- 1) ค่าที่กำหนด (ส่วนของข้อมูลคัดลอกจาก code/pixel_classifier.py ของขั้นที่ 6) ----------
LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab1_color/02_lab
REPO_DIR = LAB_DIR.parents[2]
IMAGE_PATH = REPO_DIR / "images" / "balloon.jpg"
REF_PATH = LAB_DIR / "data" / "balloon_ref.png"
RESULT_DIR = LAB_DIR / "results"

SEED = 0
CLASS_NAMES = ["wall", "orange", "red", "yellow_green", "purple", "cyan"]      # คลาส 0-5
N_CLASSES = len(CLASS_NAMES)
# ป้ายในเฉลย (0-7) -> คลาส (0-5): 0 พื้นหลัง, 1 ส้มซ้าย, 2 ส้มขวา, 3 แดงกลม, 4 เหลืองอมเขียว, 5 หัวใจแดง, 6 ม่วง, 7 ฟ้า
REF_TO_CLASS = np.array([0, 1, 1, 2, 3, 2, 4, 5], np.uint8)
CLASS_RGB = np.array([[200, 200, 200], [255, 150, 30], [220, 30, 30],
                      [190, 220, 40], [150, 90, 200], [40, 200, 220]]) / 255.0

# เส้นที่ลากกำกับ 17 เส้น: (คลาส, แถวเริ่ม, คอลัมน์เริ่ม, แถวจบ, คอลัมน์จบ)
SCRIBBLES = [
    (0, 30, 30, 30, 760), (0, 60, 60, 280, 60), (0, 150, 520, 150, 770),
    (0, 512, 20, 512, 770), (0, 200, 150, 120, 250),
    (1, 190, 180, 350, 250), (1, 230, 700, 330, 760), (1, 380, 780, 460, 785),
    (2, 200, 610, 490, 610), (2, 380, 490, 430, 770), (2, 210, 500, 330, 470),
    (3, 80, 370, 290, 370), (3, 180, 280, 180, 470),
    (4, 300, 100, 480, 160), (4, 390, 20, 390, 240),
    (5, 320, 370, 490, 370), (5, 400, 275, 400, 465),
]

TREE_DEPTHS = [1, 2, 3, 4, 6, 8, None]             # None = ไม่จำกัดความลึก
BOOST_ITERS = [1, 3, 10, 30, 100, 300]
GRID_N = 400                                       # ความละเอียดของระนาบ a*-b* ที่ใช้ระบายเขตตัดสินใจ


# ---------- 2) ข้อมูลฝึกจากเส้นที่ลาก (เหมือนขั้นที่ 6) ----------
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


# ---------- 3) โมเดล 6 แบบ ----------
def make_models():
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
        "tree": DecisionTreeClassifier(random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=4),
        "extra_trees": ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=4),
        "hist_gb": HistGradientBoostingClassifier(random_state=SEED),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, random_state=SEED)),
    }


# ---------- 4) ตัววัด ----------
def metrics(pred, truth):
    """accuracy, IoU รายคลาส, mIoU เทียบกับเฉลย (อาร์เรย์ 1 มิติ)"""
    ious = []
    for c in range(N_CLASSES):
        union = np.logical_or(pred == c, truth == c).sum()
        inter = np.logical_and(pred == c, truth == c).sum()
        ious.append(float(inter / union) if union else 0.0)
    return {"accuracy": round(float((pred == truth).mean()), 4), "miou": round(float(np.mean(ious)), 4),
            "iou": [round(v, 4) for v in ious]}


def fit_score(model, x, y, x_all, truth):
    """ฝึก แล้วคืน (accuracy บนเส้น, ตัววัดทั้งภาพ, เวลาฝึก, เวลาทำนายทั้งภาพ)"""
    t_start = time.time()
    model.fit(x, y)
    fit_seconds = time.time() - t_start
    train_acc = float((model.predict(x) == y).mean())
    t_start = time.time()
    full = metrics(model.predict(x_all), truth)
    return train_acc, full, fit_seconds, time.time() - t_start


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
    truth = REF_TO_CLASS[ref].ravel()

    # ----- feature: Lab ของภาพที่เบลอ Gaussian 5x5 -----
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    lab = cv2.cvtColor(blur.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)   # L 0-100, a*, b*
    x_all = lab.reshape(-1, 3).astype(np.float64)
    rows, cols, y, groups = scribble_pixels((h, w))
    x = lab[rows, cols].astype(np.float64)
    print(f"ภาพ {img.shape} · พิกเซลฝึกจากเส้น {len(y):,} พิกเซล จาก {len(SCRIBBLES)} เส้น · "
          f"ต่อคลาส {[int((y == c).sum()) for c in range(N_CLASSES)]}")

    # ----- เส้นฐาน: ทายว่าเป็นผนังทุกพิกเซล -----
    baseline = metrics(np.zeros_like(truth), truth)
    print(f"ทายว่าเป็นผนังทุกพิกเซล: accuracy {baseline['accuracy']:.4f} · mIoU {baseline['miou']:.4f}")

    # ---------- 5) เทียบ 6 โมเดลด้วย Lab 3 ค่า ----------
    cv_line = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)   # แบ่งแบบเดียวกับขั้นที่ 6
    models = {}
    print(f"\n  {'โมเดล':<15}{'acc เส้น':>9}{'CV เส้น':>9}{'± sd':>8}{'acc ภาพ':>9}{'mIoU':>8}{'ฝึก(s)':>8}{'ทำนาย(s)':>10}"
          f"   IoU รายคลาส")
    for name, model in make_models().items():
        cv_scores = cross_val_score(model, x, y, groups=groups, cv=cv_line)
        train_acc, full, fit_s, pred_s = fit_score(model, x, y, x_all, truth)
        models[name] = {"train_accuracy": round(train_acc, 4), "cv_line": round(float(cv_scores.mean()), 4),
                        "cv_line_std": round(float(cv_scores.std()), 4),
                        "cv_line_folds": [round(float(v), 4) for v in cv_scores],
                        "full_accuracy": full["accuracy"], "full_miou": full["miou"], "full_iou": full["iou"],
                        "fit_seconds": round(fit_s, 3), "predict_seconds": round(pred_s, 3)}
        m = models[name]
        print(f"  {name:<15}{m['train_accuracy']:>9.4f}{m['cv_line']:>9.4f}{m['cv_line_std']:>8.4f}{m['full_accuracy']:>9.4f}"
              f"{m['full_miou']:>8.4f}{m['fit_seconds']:>8.2f}{m['predict_seconds']:>10.2f}   {m['full_iou']}")

    # ---------- 6) ความซับซ้อนของโมเดล ----------
    depth_curve, boost_curve = [], []
    print("\nต้นไม้ 1 ต้นตามความลึก")
    for depth in TREE_DEPTHS:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
        train_acc, full, _, _ = fit_score(tree, x, y, x_all, truth)
        depth_curve.append({"max_depth": depth, "actual_depth": int(tree.get_depth()), "leaves": int(tree.get_n_leaves()),
                            "train_accuracy": round(train_acc, 4), "full_accuracy": full["accuracy"],
                            "full_miou": full["miou"]})
        d = depth_curve[-1]
        print(f"  ความลึก {str(depth):>5} (จริง {d['actual_depth']:>2}, {d['leaves']:>3} ใบ): acc เส้น {train_acc:.4f} · "
              f"acc ภาพ {full['accuracy']:.4f} · mIoU {full['miou']:.4f}")
    print("HistGradientBoosting ตามจำนวนรอบ (ปิด early stopping)")
    for n_iter in BOOST_ITERS:
        gb = HistGradientBoostingClassifier(max_iter=n_iter, early_stopping=False, random_state=SEED)
        train_acc, full, fit_s, _ = fit_score(gb, x, y, x_all, truth)
        boost_curve.append({"max_iter": n_iter, "train_accuracy": round(train_acc, 4), "full_accuracy": full["accuracy"],
                            "full_miou": full["miou"], "fit_seconds": round(fit_s, 3)})
        print(f"  {n_iter:>4} รอบ: acc เส้น {train_acc:.4f} · acc ภาพ {full['accuracy']:.4f} · mIoU {full['miou']:.4f} · "
              f"ฝึก {fit_s:.2f} วินาที")

    # ---------- 7) เขตตัดสินใจ: ฝึกใหม่ด้วย a* กับ b* อย่างเดียว ----------
    x2, x2_all = x[:, 1:], x_all[:, 1:]
    pad = 5.0
    a_lo, a_hi = x2_all[:, 0].min() - pad, x2_all[:, 0].max() + pad
    b_lo, b_hi = x2_all[:, 1].min() - pad, x2_all[:, 1].max() + pad
    grid_a, grid_b = np.meshgrid(np.linspace(a_lo, a_hi, GRID_N), np.linspace(b_lo, b_hi, GRID_N))
    grid = np.column_stack([grid_a.ravel(), grid_b.ravel()])
    cmap = ListedColormap(CLASS_RGB)
    fig, axes = plt.subplots(2, 4, figsize=(24, 11.5))
    region_axes = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]]
    two_feature = {}
    print("\nโมเดลที่ใช้ a* กับ b* อย่างเดียว")
    for ax, (name, model) in zip(region_axes, make_models().items()):
        train_acc, full, _, _ = fit_score(model, x2, y, x2_all, truth)
        two_feature[name] = {"train_accuracy": round(train_acc, 4), "full_accuracy": full["accuracy"],
                             "full_miou": full["miou"], "full_iou": full["iou"]}
        print(f"  {name:<15} acc เส้น {train_acc:.4f} · acc ภาพ {full['accuracy']:.4f} · mIoU {full['miou']:.4f} "
              f"(3 feature: {models[name]['full_miou']:.4f})")
        regions = model.predict(grid).reshape(GRID_N, GRID_N)
        ax.imshow(regions, origin="lower", extent=[a_lo, a_hi, b_lo, b_hi], cmap=cmap, vmin=-0.5, vmax=N_CLASSES - 0.5,
                  alpha=0.55, aspect="auto", interpolation="nearest")
        ax.scatter(x2[:, 0], x2[:, 1], c=CLASS_RGB[y], s=7, edgecolors="black", linewidths=0.25)
        ax.set_title(f"{name} (a*, b* only)\nscribble acc {train_acc:.3f} | image mIoU {full['miou']:.3f}", fontsize=12)
        ax.set_xlabel("a*")
        ax.set_ylabel("b*")
    handles = [plt.Line2D([0], [0], marker="s", linestyle="", color=CLASS_RGB[c], markeredgecolor="black", markersize=10,
                          label=f"{c} {CLASS_NAMES[c]}") for c in range(N_CLASSES)]
    region_axes[0].legend(handles=handles, loc="best", fontsize=8, framealpha=0.9)

    # ----- กราฟความลึกของต้นไม้ และกราฟจำนวนรอบของ boosting -----
    ax = axes[0, 3]
    pos = np.arange(len(TREE_DEPTHS))
    ax.plot(pos, [d["train_accuracy"] for d in depth_curve], "o-", label="scribble accuracy")
    ax.plot(pos, [d["full_miou"] for d in depth_curve], "s-", label="image mIoU")
    ax.plot(pos, [d["full_accuracy"] for d in depth_curve], "^--", alpha=0.6, label="image accuracy")
    ax.set_xticks(pos)
    ax.set_xticklabels([f"none\n(={d['actual_depth']})" if d["max_depth"] is None else str(d["max_depth"])
                        for d in depth_curve])
    ax.set_xlabel("max depth of one decision tree (Lab, 3 features)")
    ax.set_title("Tree depth")
    ax.set_ylim(0, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    ax = axes[1, 3]
    ax.plot(BOOST_ITERS, [d["train_accuracy"] for d in boost_curve], "o-", label="scribble accuracy")
    ax.plot(BOOST_ITERS, [d["full_miou"] for d in boost_curve], "s-", label="image mIoU")
    ax.plot(BOOST_ITERS, [d["full_accuracy"] for d in boost_curve], "^--", alpha=0.6, label="image accuracy")
    ax.set_xscale("log")
    ax.set_xlabel("boosting iterations (HistGradientBoosting, Lab, 3 features)")
    ax.set_title("Boosting rounds")
    ax.set_ylim(0, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_png = RESULT_DIR / "14_boosting_regions.png"
    fig.savefig(out_png, dpi=90)
    plt.close(fig)

    elapsed = time.time() - t0
    out_json = RESULT_DIR / "14_boosting_regions.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"image": "images/balloon.jpg", "feature": "Lab of Gaussian 5x5 blurred image", "classes": CLASS_NAMES,
                   "n_lines": len(SCRIBBLES), "n_train_pixels": int(len(y)), "all_wall_baseline": baseline,
                   "models_lab3": models, "tree_depth_curve": depth_curve, "boosting_curve": boost_curve,
                   "models_ab2": two_feature, "elapsed_seconds": round(elapsed, 1)}, f, ensure_ascii=False, indent=2)
    print(f"\nบันทึก {out_png}\nบันทึก {out_json}\nใช้เวลา {elapsed:.1f} วินาที")


if __name__ == "__main__":
    main()
