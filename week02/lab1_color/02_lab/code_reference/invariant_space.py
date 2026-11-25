"""ขั้นที่ 13: เทียบตัวแทนสี 6 แบบ ว่าแบบไหนทำให้สีเดียวกันจากภาพที่แสงต่างกันไปอยู่กลุ่มเดียวกัน

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/invariant_space.py
"""
import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from count_balls_dt import COLORS, PANEL_ROWS, S_MIN, TRUTH, V_MIN, color_mask, find_peaks   # ช่วง Hue + ตัวหายอดของขั้นที่ 4
from synth_train import EPS, REAL_IMAGES, find_real_image, load_scene, local_white           # ภาพจริง 6 ภาพ + ค่าขาวของขั้นที่ 11

# ---------- 1) ค่าที่กำหนด ----------
RESULT_DIR = Path(__file__).resolve().parents[1] / "results"
SEED = 0
BLUR = 5
N_SCENES = 40
SYNTH_PIXELS = 2000            # พิกเซลลูกบอลต่อฉากสังเคราะห์
REAL_PIXELS = 5000             # พิกเซลลูกบอลต่อภาพจริง
K = 6
COUNT_WINDOW = 61
COLOR_NAMES = list(COLORS)     # red, yellow, green, cyan, blue, purple = ป้าย 1-6
PLOT_RGB = ["#e41a1c", "#e6c700", "#2ca02c", "#17becf", "#1f3fbf", "#9b30c9"]
SPACES = ["bgr", "lab_ab", "log_chroma", "lab_ab_white", "pca12", "lda12"]
SPACE_TITLES = {"bgr": "BGR (shown on its 2 principal axes)", "lab_ab": "Lab a*, b*",
                "log_chroma": "log(B/G), log(R/G)", "lab_ab_white": "a*, b* after local white",
                "pca12": "PCA 2 axes of 12 values (synthetic)", "lda12": "LDA 2 axes of 12 values (synthetic)"}


# ---------- 2) ค่าพื้นฐานของแต่ละพิกเซล ----------
def base_values(bgr):
    """เบลอ 5x5 แล้วคืน dict ของอาร์เรย์รายพิกเซล: bgr, ab, logchroma, ab_white, twelve (12 ค่า)"""
    img01 = cv2.GaussianBlur(bgr, (BLUR, BLUR), 0).astype(np.float32) / 255.0
    lab = cv2.cvtColor(img01, cv2.COLOR_BGR2Lab)                     # ภาพ float: L 0-100, a กับ b ประมาณ -127..127
    white = np.clip(img01 / np.maximum(local_white(img01), EPS), 0.0, 1.0).astype(np.float32)
    lab_white = cv2.cvtColor(white, cv2.COLOR_BGR2Lab)
    b, g, r = img01[:, :, 0], img01[:, :, 1], img01[:, :, 2]
    log_chroma = np.dstack([np.log((b + EPS) / (g + EPS)), np.log((r + EPS) / (g + EPS))])
    twelve = np.dstack([np.log(img01 + EPS), lab, np.log(white + EPS), lab_white])   # logB logG logR L a b ก่อน + หลังหารค่าขาว
    return {"bgr": img01 * 255.0, "lab_ab": lab[:, :, 1:], "log_chroma": log_chroma,
            "lab_ab_white": lab_white[:, :, 1:], "twelve": twelve.astype(np.float32)}


# ---------- 3) สีจริงของพิกเซลลูกบอล (จาก game0.jpg เท่านั้น ใช้ตอนวัดผล) ----------
def truth_label_map():
    img = cv2.imread(str(find_real_image("game0.jpg")), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError("อ่าน game0.jpg ไม่ได้")
    hsv = cv2.cvtColor(img[:PANEL_ROWS], cv2.COLOR_BGR2HSV)
    label = np.zeros(hsv.shape[:2], np.uint8)
    for idx, name in enumerate(COLOR_NAMES, start=1):
        label[color_mask(hsv, COLORS[name]["h"]) > 0] = idx           # S และ V ไม่ต่ำกว่า 90 อยู่ใน color_mask แล้ว
    return label


# ---------- 4) PCA และ LDA ที่เรียนจากฉากสังเคราะห์ ----------
def fit_learned_spaces():
    rng = np.random.default_rng(SEED)
    xs, ys = [], []
    for scene_id in range(N_SCENES):
        img, label = load_scene(scene_id, "full")
        twelve = base_values(img)["twelve"]
        rows, cols = np.nonzero((label >= 1) & (label <= 6))
        pick = rng.choice(len(rows), size=min(SYNTH_PIXELS, len(rows)), replace=False)
        xs.append(twelve[rows[pick], cols[pick]])
        ys.append(label[rows[pick], cols[pick]])
    x, y = np.concatenate(xs).astype(np.float64), np.concatenate(ys).astype(int)
    pca = make_pipeline(StandardScaler(), PCA(n_components=2, random_state=SEED)).fit(x)
    lda = LinearDiscriminantAnalysis(n_components=2).fit(x, y)
    return pca, lda, len(y)


def to_space(values, space, pca, lda):
    """values = dict ของอาร์เรย์ (n, มิติ) ที่เลือกพิกเซลแล้ว"""
    if space == "pca12":
        return pca.transform(values["twelve"].astype(np.float64))
    if space == "lda12":
        return lda.transform(values["twelve"].astype(np.float64))
    return values[space].astype(np.float64)


# ---------- 5) ตัววัดผล ----------
def match_clusters(y_true, cluster):
    """จับคู่กลุ่ม 0..K-1 กับสีจริง 1..6 ให้จำนวนพิกเซลที่ตรงกันมากที่สุด คืนตาราง cluster -> สี"""
    table = np.zeros((K, K), int)
    for c in range(K):
        for t in range(1, K + 1):
            table[c, t - 1] = int(np.sum((cluster == c) & (y_true == t)))
    rows, cols = linear_sum_assignment(-table)
    mapping = np.zeros(K, int)
    mapping[rows] = cols + 1
    return mapping


def fisher_ratio(x, y):
    """ความแปรปรวนระหว่างคลาส / ภายในคลาส (ผลรวมของทุกแกน)"""
    mean_all = x.mean(axis=0)
    between = within = 0.0
    for t in np.unique(y):
        xt = x[y == t]
        between += len(xt) * float(np.sum((xt.mean(axis=0) - mean_all) ** 2))
        within += float(np.sum((xt - xt.mean(axis=0)) ** 2))
    return between / within


def count_from_clusters(pred_label, rows, cols, shape):
    """pred_label = สี (1-6) ที่ทำนายของพิกเซลลูกบอลทุกพิกเซลของภาพ -> นับด้วยยอดของ distance transform"""
    class_map = np.zeros(shape, np.uint8)
    class_map[rows, cols] = pred_label
    counts = {}
    for idx, name in enumerate(COLOR_NAMES, start=1):
        _, _, peaks = find_peaks((class_map == idx).astype(np.uint8) * 255, COUNT_WINDOW)
        counts[name] = len(peaks)
    return counts


def main():
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    truth = truth_label_map()
    ball_rows, ball_cols = np.nonzero(truth)
    ball_truth = truth[ball_rows, ball_cols].astype(int)
    print(f"พิกเซลลูกบอลจาก game0.jpg: {len(ball_truth)} · " + " · ".join(
        f"{n} {int((ball_truth == i).sum())}" for i, n in enumerate(COLOR_NAMES, start=1)))

    pca, lda, n_synth = fit_learned_spaces()
    print(f"ฝึก PCA และ LDA จากพิกเซลสังเคราะห์ {n_synth} พิกเซล · PCA อธิบายความแปรปรวน "
          f"{pca[-1].explained_variance_ratio_.round(3).tolist()}")

    # ----- ค่าของพิกเซลลูกบอลทุกพิกเซลของแต่ละภาพ + ตัวอย่าง 5,000 พิกเซลต่อภาพ -----
    rng = np.random.default_rng(SEED)
    all_values, picks = {}, {}
    for name in REAL_IMAGES:
        img = cv2.imread(str(find_real_image(name)), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"อ่านภาพไม่ได้: {name}")
        values = base_values(img[:PANEL_ROWS])
        all_values[name] = {k: v[ball_rows, ball_cols] for k, v in values.items()}
        picks[name] = rng.choice(len(ball_truth), size=min(REAL_PIXELS, len(ball_truth)), replace=False)
    y_pool = np.concatenate([ball_truth[picks[n]] for n in REAL_IMAGES])
    image_of = np.concatenate([np.full(len(picks[n]), i) for i, n in enumerate(REAL_IMAGES)])

    results, plot_data = {}, {}
    for space in SPACES:
        x_all = {n: to_space(all_values[n], space, pca, lda) for n in REAL_IMAGES}
        x_pool = np.concatenate([x_all[n][picks[n]] for n in REAL_IMAGES])
        km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(x_pool)
        mapping = match_clusters(y_pool, km.labels_)
        pred_pool = mapping[km.labels_]
        per_image, counts_per_image = {}, {}
        for i, name in enumerate(REAL_IMAGES):
            sel = image_of == i
            per_image[name] = float(f1_score(y_pool[sel], pred_pool[sel], labels=list(range(1, K + 1)),
                                             average="macro", zero_division=0))
            counts = count_from_clusters(mapping[km.predict(x_all[name])], ball_rows, ball_cols, truth.shape)
            counts_per_image[name] = {"counts": counts, "total": int(sum(counts.values())),
                                      "abs_error": int(sum(abs(counts[k] - TRUTH[k]) for k in TRUTH))}
        results[space] = {
            "dims": int(x_pool.shape[1]), "fisher_ratio": round(fisher_ratio(x_pool, y_pool), 3),
            "macro_f1_pooled": round(float(f1_score(y_pool, pred_pool, average="macro")), 4),
            "macro_f1_per_image": {n: round(v, 4) for n, v in per_image.items()},
            "macro_f1_mean": round(float(np.mean(list(per_image.values()))), 4),
            "macro_f1_min": round(float(min(per_image.values())), 4),
            "counts_per_image": counts_per_image,
            "count_abs_error_total": int(sum(c["abs_error"] for c in counts_per_image.values())),
            "kmeans_centers": km.cluster_centers_.round(4).tolist(), "cluster_to_color": mapping.tolist(),
        }
        plot_data[space] = (x_pool, km.cluster_centers_)
        r = results[space]
        print(f"\n{space} ({r['dims']} มิติ): Fisher {r['fisher_ratio']:.3f} · macro-F1 เฉลี่ย {r['macro_f1_mean']:.4f} "
              f"ต่ำสุด {r['macro_f1_min']:.4f} · นับผิดรวม 6 ภาพ {r['count_abs_error_total']}")
        for name in REAL_IMAGES:
            c = counts_per_image[name]
            print(f"  {name:<22} F1 {per_image[name]:.4f} · " + " ".join(f"{k}={v}" for k, v in c["counts"].items())
                  + f" · รวม {c['total']} · ผิด {c['abs_error']}")

    # ----- ภาพ: จุดของพิกเซลที่รวมแล้วในระนาบ 2 มิติ -----
    show = np.random.default_rng(SEED).choice(len(y_pool), size=min(9000, len(y_pool)), replace=False)
    colors = np.array(PLOT_RGB)[y_pool[show] - 1]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5))
    for ax, space in zip(axes.ravel(), SPACES):
        x_pool, centers = plot_data[space]
        if x_pool.shape[1] > 2:                      # BGR มี 3 มิติ: ฉายลง 2 แกนหลักเพื่อวาดเท่านั้น
            view = PCA(n_components=2, random_state=SEED).fit(x_pool)
            x_pool, centers = view.transform(x_pool), view.transform(centers)
        ax.scatter(x_pool[show, 0], x_pool[show, 1], c=colors, s=3, alpha=0.35, linewidths=0)
        ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=170, c="black", edgecolors="white", linewidths=1.5)
        r = results[space]
        ax.set_title(f"{SPACE_TITLES[space]}\nFisher {r['fisher_ratio']:.2f} | mean F1 {r['macro_f1_mean']:.3f} "
                     f"| count err {r['count_abs_error_total']}", fontsize=11)
        ax.grid(alpha=0.3)
    fig.suptitle("6 real images pooled (5,000 ball pixels each), coloured by true colour, X = k-means centres", fontsize=13)
    fig.tight_layout()
    out_png = RESULT_DIR / "13_invariant_space.png"
    fig.savefig(out_png, dpi=110)
    plt.close(fig)

    out_json = RESULT_DIR / "13_invariant_space.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"real_images": REAL_IMAGES, "ball_pixels_in_game0": int(len(ball_truth)), "s_min": S_MIN, "v_min": V_MIN,
                   "pixels_per_image": REAL_PIXELS, "synth_pixels": int(n_synth), "k": K, "truth_counts": TRUTH,
                   "pca_explained_variance_ratio": pca[-1].explained_variance_ratio_.round(4).tolist(),
                   "spaces": results, "elapsed_seconds": round(time.time() - t0, 1)}, f, ensure_ascii=False, indent=2)
    print(f"\nบันทึก {out_png}\nบันทึก {out_json}\nใช้เวลา {time.time() - t0:.1f} วินาที")


if __name__ == "__main__":
    main()
