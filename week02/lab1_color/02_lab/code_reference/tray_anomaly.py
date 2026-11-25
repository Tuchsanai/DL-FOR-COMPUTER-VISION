"""ขั้นที่ 17: หาเม็ดผิดสีในถาดลูกอม โดยเรียนเฉพาะสีของเม็ดปกติ (anomaly detection)

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/tray_anomaly.py
"""
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.mixture import GaussianMixture

# ---------- 1) ค่าที่กำหนด ----------
LAB_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = LAB_DIR / "data"
RESULT_DIR = LAB_DIR / "results"
SEED = 0
BLUR = 5
CHROMA_MIN = 10.0
ERODE_SIZE = 7
MIN_AREA = 200
EXPECTED_PIECES = 192
TRAYS = {"normal": "tray_normal.png", "val": "tray_val.png", "test": "tray_test.png"}
METHODS = ["euclidean", "mahalanobis", "gmm2", "isolation_forest"]
METHOD_COLORS = {"euclidean": "tab:blue", "mahalanobis": "tab:orange", "gmm2": "tab:green", "isolation_forest": "tab:red"}
DRAW_METHOD = "gmm2"


# ---------- 2) แยกเม็ดจากพื้นถาด และ feature ของเม็ด ----------
def find_pieces(bgr, truth):
    """คืน dict: feature (n, 3) = ค่ากลาง L*, a*, b* · centroid (n, 2) · area · anomaly · kind (จากจุดกลางที่ใกล้ที่สุด)"""
    blur = cv2.GaussianBlur(bgr, (BLUR, BLUR), 0)
    lab = cv2.cvtColor(blur.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)       # L 0-100, a*, b*
    chroma = np.sqrt(lab[:, :, 1] ** 2 + lab[:, :, 2] ** 2)
    mask = (chroma > CHROMA_MIN).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ERODE_SIZE, ERODE_SIZE))
    mask = cv2.erode(mask, kernel)                                              # ตัดขอบเม็ดและแยกเม็ดที่แตะกัน
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    truth_xy = np.array([[t["x"], t["y"]] for t in truth], np.float64)
    feats, centers, areas, anomaly, kinds, dists = [], [], [], [], [], []
    for i in range(1, n_labels):
        if stats[i, cv2.CC_STAT_AREA] < MIN_AREA:
            continue
        feats.append(np.median(lab[labels == i], axis=0))
        centers.append(centroids[i])
        areas.append(int(stats[i, cv2.CC_STAT_AREA]))
        d = np.hypot(truth_xy[:, 0] - centroids[i][0], truth_xy[:, 1] - centroids[i][1])
        j = int(np.argmin(d))
        anomaly.append(int(truth[j]["anomaly"]))
        kinds.append(str(truth[j]["kind"]))
        dists.append(float(d[j]))
    return {"feature": np.array(feats, np.float64), "centroid": np.array(centers), "area": np.array(areas),
            "anomaly": np.array(anomaly, int), "kind": kinds, "match_distance": np.array(dists)}


# ---------- 3) แบบจำลองของสีปกติ 4 แบบ (คะแนนสูง = ผิดปกติมาก) ----------
def fit_scorers(x_normal):
    mean = x_normal.mean(axis=0)
    cov_inv = np.linalg.inv(np.cov(x_normal, rowvar=False))
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=SEED).fit(x_normal)
    forest = IsolationForest(n_estimators=200, random_state=SEED).fit(x_normal)

    def mahalanobis(x):
        diff = x - mean
        return np.sqrt(np.einsum("ij,jk,ik->i", diff, cov_inv, diff))

    scorers = {"euclidean": lambda x: np.linalg.norm(x - mean, axis=1),
               "mahalanobis": mahalanobis,
               "gmm2": lambda x: -gmm.score_samples(x),                 # ค่าลบของ log-likelihood
               "isolation_forest": lambda x: -forest.score_samples(x)}
    return scorers, gmm, mean


def best_f1_threshold(y_true, score):
    """เกณฑ์ที่ F1 สูงสุดบน precision-recall curve (ทายว่าผิดสีเมื่อคะแนน >= เกณฑ์)"""
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)   # จุดสุดท้ายไม่มีเกณฑ์
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def confusion(y_true, pred):
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"caught": tp, "false_alarm": fp, "missed": fn, "true_normal": tn, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4), "accuracy": round((tp + tn) / len(y_true), 4)}


def main():
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "tray.json", encoding="utf-8") as f:
        truth_all = json.load(f)

    # ----- หาเม็ดของทั้ง 3 ถาด -----
    images, pieces = {}, {}
    for key, file_name in TRAYS.items():
        img = cv2.imread(str(DATA_DIR / file_name), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"อ่าน data/{file_name} ไม่ได้")
        images[key] = img
        pieces[key] = find_pieces(img, truth_all[file_name])
        p = pieces[key]
        kinds = Counter(k for k, a in zip(p["kind"], p["anomaly"]) if a == 1)
        print(f"{file_name}: หาเจอ {len(p['area'])} เม็ด (ใน json {len(truth_all[file_name])}) · ผิดสี {int(p['anomaly'].sum())} "
              f"{dict(kinds)} · พื้นที่ {p['area'].min()}-{p['area'].max()} px · ระยะจับคู่ไกลสุด {p['match_distance'].max():.1f} px")
        if len(p["area"]) != EXPECTED_PIECES:
            raise RuntimeError(f"{file_name}: ต้องหาเจอ {EXPECTED_PIECES} เม็ด แต่หาเจอ {len(p['area'])}")

    # ----- เรียนสีปกติจากถาด normal อย่างเดียว -----
    x_normal = pieces["normal"]["feature"]
    scorers, gmm, mean = fit_scorers(x_normal)
    print(f"\nสีปกติจาก {len(x_normal)} เม็ด: ค่าเฉลี่ย (L*, a*, b*) = {mean.round(2).tolist()}")
    for k in range(2):
        print(f"  Gaussian mixture กลุ่ม {k + 1}: น้ำหนัก {gmm.weights_[k]:.3f} · จุดกลาง {gmm.means_[k].round(2).tolist()}")

    y_val, y_test = pieces["val"]["anomaly"], pieces["test"]["anomaly"]
    baseline = round(float((y_test == 0).mean()), 4)
    print(f"ทายว่าปกติทุกเม็ด (ถาด test): accuracy {baseline:.4f}")

    # ----- เลือกเกณฑ์จากถาด val แล้ววัดกับถาด test -----
    results, test_scores, thresholds = {}, {}, {}
    print(f"\n  {'วิธี':<18}{'เกณฑ์':>9}{'F1 val':>8} | {'AP':>7}{'AUROC':>8}{'จับได้':>7}{'เตือนผิด':>9}{'พลาด':>6}{'prec':>7}{'recall':>8}"
          f"{'F1':>7}{'acc':>7}  ชนิดที่พลาด")
    for name in METHODS:
        threshold, f1_val = best_f1_threshold(y_val, scorers[name](pieces["val"]["feature"]))
        score = scorers[name](pieces["test"]["feature"])
        pred = (score >= threshold).astype(int)
        missed = Counter(k for k, yt, yp in zip(pieces["test"]["kind"], y_test, pred) if yt == 1 and yp == 0)
        false_kinds = Counter(k for k, yt, yp in zip(pieces["test"]["kind"], y_test, pred) if yt == 0 and yp == 1)
        results[name] = {"threshold_from_val": round(threshold, 4), "val_f1_at_threshold": round(f1_val, 4),
                         "val_average_precision": round(float(average_precision_score(y_val, scorers[name](pieces["val"]["feature"]))), 4),
                         "test_average_precision": round(float(average_precision_score(y_test, score)), 4),
                         "test_auroc": round(float(roc_auc_score(y_test, score)), 4),
                         **confusion(y_test, pred), "missed_kinds": dict(missed), "false_alarm_kinds": dict(false_kinds)}
        test_scores[name], thresholds[name] = score, threshold
        r = results[name]
        print(f"  {name:<18}{threshold:>9.3f}{f1_val:>8.3f} | {r['test_average_precision']:>7.4f}{r['test_auroc']:>8.4f}{r['caught']:>7}"
              f"{r['false_alarm']:>9}{r['missed']:>6}{r['precision']:>7.3f}{r['recall']:>8.3f}{r['f1']:>7.3f}{r['accuracy']:>7.3f}  {dict(missed)}")

    # ----- ภาพ -----
    fig, axes = plt.subplots(1, 3, figsize=(25, 7.6))
    # (ก) ถาด test: วงเม็ดตามผลของ Gaussian mixture
    ax = axes[0]
    ax.imshow(cv2.cvtColor(images["test"], cv2.COLOR_BGR2RGB))
    pred = (test_scores[DRAW_METHOD] >= thresholds[DRAW_METHOD]).astype(int)
    styles = {(1, 1): ("lime", "caught"), (1, 0): ("red", "missed"), (0, 1): ("orange", "false alarm")}
    for (cx, cy), yt, yp in zip(pieces["test"]["centroid"], y_test, pred):
        if (yt, yp) in styles:
            ax.add_patch(plt.Circle((cx, cy), 25, fill=False, edgecolor=styles[(yt, yp)][0], linewidth=2.5))
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor="none", markeredgecolor=c, markeredgewidth=2.5,
                          markersize=12, label=label) for c, label in styles.values()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3)
    r = results[DRAW_METHOD]
    ax.set_title(f"tray_test.png, {DRAW_METHOD}: caught {r['caught']}, missed {r['missed']}, false alarms {r['false_alarm']}")
    ax.axis("off")

    # (ข) ระนาบ a*-b*: เส้นเกณฑ์ = ขอบของบริเวณที่มีค่า L* บางค่าทำให้คะแนนต่ำกว่าเกณฑ์
    ax = axes[1]
    everything = np.vstack([pieces[k]["feature"] for k in TRAYS])
    a_lo, a_hi = everything[:, 1].min() - 8, everything[:, 1].max() + 8
    b_lo, b_hi = everything[:, 2].min() - 8, everything[:, 2].max() + 8
    grid_a, grid_b = np.meshgrid(np.linspace(a_lo, a_hi, 150), np.linspace(b_lo, b_hi, 150))
    l_values = np.linspace(x_normal[:, 0].min(), x_normal[:, 0].max(), 12)
    for name in METHODS:
        lowest = np.full(grid_a.shape, np.inf)
        for l_value in l_values:
            points = np.column_stack([np.full(grid_a.size, l_value), grid_a.ravel(), grid_b.ravel()])
            lowest = np.minimum(lowest, scorers[name](points).reshape(grid_a.shape))
        ax.contour(grid_a, grid_b, lowest, levels=[thresholds[name]], colors=[METHOD_COLORS[name]], linewidths=1.8)
    ax.scatter(x_normal[:, 1], x_normal[:, 2], s=14, c="lightgray", edgecolors="gray", linewidths=0.4, label="normal tray")
    xt = pieces["test"]["feature"]
    ax.scatter(xt[y_test == 0, 1], xt[y_test == 0, 2], s=16, c="black", label="test: normal")
    ax.scatter(xt[y_test == 1, 1], xt[y_test == 1, 2], s=90, c="magenta", marker="*", edgecolors="black", linewidths=0.5,
               label="test: off-colour")
    for (a_val, b_val), kind in zip(xt[y_test == 1, 1:], np.array(pieces["test"]["kind"])[y_test == 1]):
        ax.annotate(kind, (a_val, b_val), fontsize=7, textcoords="offset points", xytext=(5, 4))
    handles, labels = ax.get_legend_handles_labels()
    handles += [plt.Line2D([0], [0], color=METHOD_COLORS[n], linewidth=1.8) for n in METHODS]
    labels += [f"threshold: {n}" for n in METHODS]
    ax.legend(handles, labels, fontsize=8, loc="best")
    ax.set_xlabel("a*")
    ax.set_ylabel("b*")
    ax.set_title("Median colour of each piece in the a*-b* plane\n(threshold contour: lowest score over the normal L* range)")
    ax.grid(alpha=0.3)

    # (ค) precision-recall curve บนถาด test
    ax = axes[2]
    for name in METHODS:
        precision, recall, _ = precision_recall_curve(y_test, test_scores[name])
        r = results[name]
        ax.step(recall, precision, where="post", color=METHOD_COLORS[name],
                label=f"{name}: AP {r['test_average_precision']:.3f}, F1 {r['f1']:.3f}")
        ax.plot(r["recall"], r["precision"], "o", color=METHOD_COLORS[name], markersize=9, markeredgecolor="black")
    ax.axhline(float(y_test.mean()), color="gray", linestyle=":", label=f"chance: {y_test.mean():.3f}")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_ylim(0, 1.05)
    ax.set_title("Precision-recall on tray_test.png (dot = threshold chosen on tray_val.png)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    out_png = RESULT_DIR / "17_tray_anomaly.png"
    fig.savefig(out_png, dpi=90)
    plt.close(fig)

    out_json = RESULT_DIR / "17_tray_anomaly.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"pieces_found": {k: int(len(pieces[k]["area"])) for k in TRAYS},
                   "anomalies": {k: int(pieces[k]["anomaly"].sum()) for k in TRAYS},
                   "anomaly_kinds": {k: dict(Counter(kd for kd, a in zip(pieces[k]["kind"], pieces[k]["anomaly"]) if a == 1))
                                     for k in TRAYS},
                   "normal_mean_lab": mean.round(3).tolist(),
                   "gmm": {"weights": gmm.weights_.round(4).tolist(), "means_lab": gmm.means_.round(3).tolist()},
                   "all_normal_baseline_accuracy_test": baseline, "methods": results,
                   "elapsed_seconds": round(time.time() - t0, 1)}, f, ensure_ascii=False, indent=2)
    print(f"\nบันทึก {out_png}\nบันทึก {out_json}\nใช้เวลา {time.time() - t0:.1f} วินาที")


if __name__ == "__main__":
    main()
