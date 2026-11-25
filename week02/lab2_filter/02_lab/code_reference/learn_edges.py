"""ขั้นที่ 16: ฝึก classifier รายพิกเซลให้หาขอบในภาพที่มี noise เทียบกับ Sobel ที่ใช้ threshold
ขั้นนี้สร้างภาพเองทั้งหมด (ฉากสังเคราะห์) ไม่ใช้ภาพจากโฟลเดอร์อื่น

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/learn_edges.py <sigma ของ noise>
ตัวอย่าง:
    python code/learn_edges.py 10
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
OUT_DIR = LAB_DIR / "results"
SIZE = 256
N_SHAPES = 12
SCENE_BLUR = 0.8                 # Gaussian blur ของฉากก่อนเติม noise
TRAIN_SEEDS = [0, 1, 2, 3, 4, 5]
TEST_SEEDS = [100, 101, 102, 103]
TRANSFER_SIGMA = 40.0            # ทดสอบข้ามระดับ noise โดยไม่ฝึกใหม่
FEATURES = ["sobel_b1", "sobel_b2", "sobel_b3", "lap_b1", "lap_b2", "lap_b3", "sobel_raw", "std5"]


# ---------------------------------------------------------------- ฉากสังเคราะห์
def make_scene(seed, noise_sigma):
    """คืน (ภาพที่ใช้ = ฉากเบลอ sigma 0.8 + Gaussian noise, ขอบจริง, ฉากสะอาด)"""
    rng = np.random.default_rng(seed)
    labels = np.zeros((SIZE, SIZE), dtype=np.int32)          # หมายเลขชิ้น: 0 = พื้น
    grays = [float(rng.uniform(30, 225))]                    # สีเทาของพื้น
    for i in range(1, N_SHAPES + 1):
        cx, cy = (int(v) for v in rng.integers(20, SIZE - 20, 2))
        if rng.random() < 0.5:                               # วงรี
            axes = (int(rng.integers(15, 60)), int(rng.integers(15, 60)))
            cv2.ellipse(labels, (cx, cy), axes, float(rng.uniform(0, 180)), 0, 360, i, -1)
        else:                                                # รูปหลายเหลี่ยมนูน: จุดบนวงกลม เรียงตามมุม
            n_vert = int(rng.integers(3, 8))
            angles = np.sort(rng.uniform(0, 2 * np.pi, n_vert))
            radius = rng.uniform(20, 60)
            pts = np.stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)], axis=1)
            cv2.fillConvexPoly(labels, np.round(pts).astype(np.int32), i)
        grays.append(float(rng.uniform(30, 225)))
    clean = np.array(grays, dtype=np.float32)[labels]

    # ขอบจริง: พิกเซลที่เพื่อนบ้านซ้าย ขวา บน หรือล่างอยู่คนละชิ้น
    edge = np.zeros((SIZE, SIZE), dtype=bool)
    dh = labels[:, 1:] != labels[:, :-1]
    dv = labels[1:, :] != labels[:-1, :]
    edge[:, 1:] |= dh
    edge[:, :-1] |= dh
    edge[1:, :] |= dv
    edge[:-1, :] |= dv

    img = cv2.GaussianBlur(clean, (0, 0), SCENE_BLUR)
    img = img + rng.normal(0.0, noise_sigma, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.float32)
    return img, edge, clean


# ---------------------------------------------------------------- feature
def sobel_mag(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx ** 2 + gy ** 2)


def pixel_features(img):
    """feature 8 ตัวต่อพิกเซล คืนอาร์เรย์ (สูง, กว้าง, 8) ตามลำดับใน FEATURES"""
    blurred = [cv2.GaussianBlur(img, (0, 0), s) for s in (1.0, 2.0, 3.0)]
    feats = [sobel_mag(b) for b in blurred]
    feats += [np.abs(cv2.Laplacian(b, cv2.CV_32F)) for b in blurred]
    feats.append(sobel_mag(img))
    mean = cv2.blur(img, (5, 5))
    mean_sq = cv2.blur(img * img, (5, 5))
    feats.append(np.sqrt(np.maximum(mean_sq - mean ** 2, 0)))        # ส่วนเบี่ยงเบนมาตรฐานในหน้าต่าง 5x5
    return np.stack(feats, axis=2)


def build_set(seeds, noise_sigma):
    scenes = [make_scene(s, noise_sigma) for s in seeds]
    X = np.concatenate([pixel_features(img).reshape(-1, len(FEATURES)) for img, _, _ in scenes])
    y = np.concatenate([edge.ravel() for _, edge, _ in scenes])
    return X, y, scenes


# ---------------------------------------------------------------- threshold และการวัดผล
def best_f1_threshold(score, y):
    """threshold ที่ให้ F1 สูงสุด (ทายว่าเป็นขอบเมื่อ score >= threshold)"""
    prec, rec, thr = precision_recall_curve(y, score)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


def prf(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f)}


def main():
    parser = argparse.ArgumentParser(description="หาขอบด้วย classifier รายพิกเซล เทียบกับ Sobel + threshold")
    parser.add_argument("noise_sigma", type=float, help="sigma ของ Gaussian noise ที่เติมในฉาก")
    args = parser.parse_args()
    ns = args.noise_sigma

    Xtr, ytr, _ = build_set(TRAIN_SEEDS, ns)
    Xte, yte, test_scenes = build_set(TEST_SEEDS, ns)
    Xtf, ytf, transfer_scenes = build_set(TEST_SEEDS, TRANSFER_SIGMA)     # ฉากทดสอบเดิมที่ noise sigma 40
    print(f"noise sigma {ns:g}   ชุดฝึก {len(TRAIN_SEEDS)} ฉาก = {len(ytr)} พิกเซล (ขอบ {ytr.mean() * 100:.2f}%)   "
          f"ชุดทดสอบ {len(TEST_SEEDS)} ฉาก = {len(yte)} พิกเซล (ขอบ {yte.mean() * 100:.2f}%)")

    # ---------- วิธีทั้งหมด: ฟังก์ชันที่ให้คะแนน "ความเป็นขอบ" ของแต่ละพิกเซลจาก feature ----------
    col = {name: i for i, name in enumerate(FEATURES)}
    logreg = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    logreg.fit(Xtr, ytr)
    hgb = HistGradientBoostingClassifier(max_iter=150, random_state=0)
    hgb.fit(Xtr, ytr)
    scorers = {
        "sobel_raw": lambda X: X[:, col["sobel_raw"]],
        "sobel_blur1": lambda X: X[:, col["sobel_b1"]],
        "sobel_blur2": lambda X: X[:, col["sobel_b2"]],
        "logistic": lambda X: logreg.predict_proba(X)[:, 1],
        "grad_boost": lambda X: hgb.predict_proba(X)[:, 1],
    }

    # ---------- เลือก threshold จากชุดฝึก แล้ววัดบนฉากทดสอบ ----------
    results, thresholds = {}, {}
    print(f"\n{'วิธี':<14}{'threshold':>11}{'F1 ชุดฝึก':>11}{'precision':>11}{'recall':>9}{'F1':>9}")
    for name, fn in scorers.items():
        thr, f1_train = best_f1_threshold(fn(Xtr), ytr)
        thresholds[name] = thr
        m = prf(yte, fn(Xte) >= thr)
        results[name] = {"threshold": thr, "train_f1": f1_train, **m}
        print(f"{name:<14}{thr:>11.4f}{f1_train:>11.4f}{m['precision']:>11.4f}{m['recall']:>9.4f}{m['f1']:>9.4f}")

    # ---------- น้ำหนักของ logistic regression (บน feature ที่ปรับมาตรฐานแล้ว) ----------
    lr = logreg.named_steps["logisticregression"]
    weights = {f: float(w) for f, w in zip(FEATURES, lr.coef_[0])}
    print("\nน้ำหนักของ logistic regression (feature ปรับเป็นค่าเฉลี่ย 0 ส่วนเบี่ยงเบนมาตรฐาน 1)")
    for f, w in sorted(weights.items(), key=lambda kv: -abs(kv[1])):
        print(f"  {f:<12}{w:>+9.4f}")
    print(f"  {'ค่าคงที่':<12}{float(lr.intercept_[0]):>+9.4f}")

    # ---------- ทดสอบที่ noise sigma 40 โดยไม่ฝึกใหม่ (ใช้โมเดลและ threshold เดิม) ----------
    transfer = {}
    print(f"\nฉากทดสอบที่ noise sigma {TRANSFER_SIGMA:g} ไม่ฝึกใหม่ ใช้ threshold เดิม")
    print(f"{'วิธี':<14}{'precision':>11}{'recall':>9}{'F1':>9}")
    for name in ("grad_boost", "sobel_blur1"):
        m = prf(ytf, scorers[name](Xtf) >= thresholds[name])
        transfer[name] = m
        print(f"{name:<14}{m['precision']:>11.4f}{m['recall']:>9.4f}{m['f1']:>9.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"16_edges_n{ns:g}"
    info = {
        "noise_sigma": ns,
        "train_seeds": TRAIN_SEEDS,
        "test_seeds": TEST_SEEDS,
        "features": FEATURES,
        "edge_fraction": {"train": float(ytr.mean()), "test": float(yte.mean())},
        "test": results,
        "logistic_weights": weights,
        "logistic_intercept": float(lr.intercept_[0]),
        "transfer_sigma": TRANSFER_SIGMA,
        "transfer": transfer,
    }
    json_path = OUT_DIR / f"{tag}.json"
    json_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- ภาพเทียบของฉากทดสอบฉากแรก ----------
    img, edge, _ = test_scenes[0]
    X0 = pixel_features(img).reshape(-1, len(FEATURES))
    y0 = edge.ravel()
    fig, axes = plt.subplots(2, 4, figsize=(17, 9))
    axes = axes.ravel()
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"test scene (seed {TEST_SEEDS[0]}), noise sigma {ns:g}")
    axes[1].imshow(edge, cmap="gray")
    axes[1].set_title("true edges")
    titles = {"sobel_raw": "Sobel, no blur", "sobel_blur1": "Sobel, blur sigma 1", "sobel_blur2": "Sobel, blur sigma 2",
              "logistic": "logistic regression", "grad_boost": "gradient boosting"}
    for ax, name in zip(axes[2:7], scorers):
        pred = scorers[name](X0) >= thresholds[name]
        ax.imshow(pred.reshape(SIZE, SIZE), cmap="gray")
        ax.set_title(f"{titles[name]}\nF1 {prf(y0, pred)['f1']:.3f} (this scene)")
    img40 = transfer_scenes[0][0]
    pred40 = scorers["grad_boost"](pixel_features(img40).reshape(-1, len(FEATURES))) >= thresholds["grad_boost"]
    axes[7].imshow(pred40.reshape(SIZE, SIZE), cmap="gray")
    axes[7].set_title(f"gradient boosting on noise sigma {TRANSFER_SIGMA:g}\n(no retraining)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig_path = OUT_DIR / f"{tag}.png"
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)

    print(f"\nบันทึก: {json_path}")
    print(f"บันทึก: {fig_path}")


if __name__ == "__main__":
    main()
