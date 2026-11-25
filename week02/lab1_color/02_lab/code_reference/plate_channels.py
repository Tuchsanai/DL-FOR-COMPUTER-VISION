"""ขั้นที่ 16: แกนสีไหนทำให้ตัวเลขในแผ่นจุดปรากฏ — วัดด้วยตัวเลข โดยใช้ "จุด" เป็นหน่วยของข้อมูล

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/plate_channels.py
"""
import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

# ---------- 1) ค่าที่กำหนด ----------
LAB_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = LAB_DIR / "data"
RESULT_DIR = LAB_DIR / "results"
SEED = 0
BASE_AXES = ["gray", "B", "G", "R", "H", "S", "V", "L*", "a*", "b*"]
LEARNED_AXES = ["PCA1", "PCA2", "PCA3", "LDA"]


# ---------- 2) ค่าเฉลี่ยของแต่ละจุดในแต่ละแกน ----------
def pixel_channels(bgr01):
    """คืน dict ของภาพ 1 ช่อง (float) ของ 10 แกนพื้นฐาน จากภาพ BGR ทศนิยม 0-1"""
    hsv = cv2.cvtColor(bgr01, cv2.COLOR_BGR2HSV)             # H 0-360 องศา, S 0-1, V 0-1
    lab = cv2.cvtColor(bgr01, cv2.COLOR_BGR2Lab)             # L 0-100, a*, b*
    return {"gray": cv2.cvtColor(bgr01, cv2.COLOR_BGR2GRAY), "B": bgr01[:, :, 0], "G": bgr01[:, :, 1],
            "R": bgr01[:, :, 2], "H": hsv[:, :, 0], "S": hsv[:, :, 1], "V": hsv[:, :, 2],
            "L*": lab[:, :, 0], "a*": lab[:, :, 1], "b*": lab[:, :, 2]}


def dot_means(channel, dot_map, ids, n_pixels):
    """ค่าเฉลี่ยของ channel ในแต่ละจุด (เรียงตาม ids)"""
    sums = np.bincount(dot_map.ravel(), weights=channel.ravel().astype(np.float64), minlength=len(n_pixels))
    return sums[ids] / n_pixels[ids]


def hue_dot_means(hue_deg, dot_map, ids, n_pixels):
    """Hue เป็นมุม: เฉลี่ยแบบวงกลม (เฉลี่ย cos กับ sin แล้วแปลงกลับเป็นองศา 0-360)"""
    rad = np.deg2rad(hue_deg)
    c = dot_means(np.cos(rad), dot_map, ids, n_pixels)
    s = dot_means(np.sin(rad), dot_map, ids, n_pixels)
    return np.rad2deg(np.arctan2(s, c)) % 360.0


# ---------- 3) ตัววัด ----------
def auc_and_cnr(values, figure):
    auc = float(roc_auc_score(figure, values))
    fg, bg = values[figure == 1], values[figure == 0]
    cnr = abs(fg.mean() - bg.mean()) / np.sqrt((fg.var() + bg.var()) / 2.0)
    return max(auc, 1.0 - auc), bool(auc < 0.5), float(cnr)


def otsu_on_values(values):
    """เกณฑ์ของ Otsu บนค่าของจุดโดยตรง (ลองทุกจุดตัดระหว่างค่าที่เรียงแล้ว) คืน (เกณฑ์, eta)"""
    v = np.sort(values.astype(np.float64))
    n = len(v)
    csum = np.cumsum(v)
    k = np.arange(1, n)                                      # ฝั่งล่างมี k จุด
    w0, w1 = k / n, 1.0 - k / n
    m0, m1 = csum[:-1] / k, (csum[-1] - csum[:-1]) / (n - k)
    between = w0 * w1 * (m0 - m1) ** 2
    between[v[1:] == v[:-1]] = -1.0                          # ตัดระหว่างค่าที่เท่ากันไม่ได้
    best = int(np.argmax(between))
    total = v.var()
    return float((v[best] + v[best + 1]) / 2.0), float(between[best] / total) if total > 0 else 0.0


def otsu_decision(values, figure):
    """ตัดสินจุดโดยไม่ใช้เฉลย: ฝั่งของเกณฑ์ Otsu ที่มีจุดน้อยกว่า = ตัวเลข แล้ววัดกับเฉลย"""
    threshold, eta = otsu_on_values(values)
    high = values > threshold
    pred = (high if high.sum() < (~high).sum() else ~high).astype(int)
    return {"otsu_threshold": round(threshold, 4), "eta": round(eta, 4), "predicted_figure_dots": int(pred.sum()),
            "figure_side": "high" if high.sum() < (~high).sum() else "low",
            "accuracy": round(float(accuracy_score(figure, pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(figure, pred)), 4),
            "f1": round(float(f1_score(figure, pred, zero_division=0)), 4)}


def main():
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    plate = cv2.imread(str(DATA_DIR / "plate.png"), cv2.IMREAD_COLOR)
    dot_map = cv2.imread(str(DATA_DIR / "plate_dots.png"), cv2.IMREAD_UNCHANGED)
    if plate is None or dot_map is None:
        raise FileNotFoundError("อ่าน data/plate.png หรือ data/plate_dots.png ไม่ได้")
    if dot_map.ndim == 3:
        dot_map = dot_map[:, :, 0]
    dot_map = dot_map.astype(np.int64)
    with open(DATA_DIR / "plate.json", encoding="utf-8") as f:
        meta = json.load(f)
    n_pixels = np.bincount(dot_map.ravel(), minlength=max(int(dot_map.max()), max(d["id"] for d in meta["dots"])) + 1)
    dots = [d for d in meta["dots"] if n_pixels[d["id"]] > 0]                 # ข้ามจุดที่ไม่มีพิกเซลในแผนที่
    ids = np.array([d["id"] for d in dots])
    figure = np.array([int(d["figure"]) for d in dots])
    print(f"แผ่นจุด {plate.shape} · จุด {len(ids)} จุด (ใน json {len(meta['dots'])}) · อยู่ในตัวเลข {int(figure.sum())} · "
          f"จุดพื้น {int((figure == 0).sum())} · พิกเซลต่อจุดเฉลี่ย {n_pixels[ids].mean():.0f}")

    # ----- ค่าเฉลี่ยของจุดใน 10 แกนพื้นฐาน -----
    bgr01 = plate.astype(np.float32) / 255.0
    channels = pixel_channels(bgr01)
    values = {name: dot_means(channels[name], dot_map, ids, n_pixels) for name in BASE_AXES if name != "H"}
    values["H"] = hue_dot_means(channels["H"], dot_map, ids, n_pixels)

    # ----- แกนที่เรียนจากข้อมูล -----
    dot_bgr = np.column_stack([values["B"], values["G"], values["R"]])
    pca = PCA(n_components=3, random_state=SEED).fit(dot_bgr)                 # ไม่ใช้เฉลย
    pcs = pca.transform(dot_bgr)
    for i in range(3):
        values[f"PCA{i + 1}"] = pcs[:, i]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)       # แบ่งระดับจุด
    values["LDA"] = cross_val_predict(LinearDiscriminantAnalysis(), dot_bgr, figure, cv=folds, method="decision_function")
    lda_full = LinearDiscriminantAnalysis().fit(dot_bgr, figure)
    lda_dir = lda_full.coef_[0] / np.linalg.norm(lda_full.coef_[0])

    pca_info = []
    print("\nPCA บนค่าเฉลี่ย B, G, R ของจุด")
    for i in range(3):
        pca_info.append({"axis": f"PCA{i + 1}", "explained_variance_ratio": round(float(pca.explained_variance_ratio_[i]), 4),
                         "direction_bgr": [round(float(v), 4) for v in pca.components_[i]]})
        print(f"  PCA{i + 1}: สัดส่วนความแปรปรวน {pca.explained_variance_ratio_[i]:.4f} · ทิศ (B, G, R) = "
              f"({pca.components_[i][0]:+.3f}, {pca.components_[i][1]:+.3f}, {pca.components_[i][2]:+.3f})")
    print(f"  LDA (ฝึกทุกจุด เพื่อดูทิศเท่านั้น): ทิศ (B, G, R) = ({lda_dir[0]:+.3f}, {lda_dir[1]:+.3f}, {lda_dir[2]:+.3f})")
    all_bg = {"accuracy": round(float((figure == 0).mean()), 4), "balanced_accuracy": 0.5, "f1": 0.0}
    print(f"ทายว่าเป็นจุดพื้นทุกจุด: accuracy {all_bg['accuracy']:.4f} (balanced accuracy 0.5, F1 0)")

    # ----- วัดทุกแกน -----
    axes_names = BASE_AXES + LEARNED_AXES
    results = {}
    print(f"\n  {'แกน':<6}{'AUC':>8}{'กลับด้าน':>9}{'CNR':>8}{'eta':>8}{'acc':>8}{'bal acc':>9}{'F1':>8}{'จุดที่ทาย':>10}")
    for name in axes_names:
        auc, flipped, cnr = auc_and_cnr(values[name], figure)
        results[name] = {"auc": round(auc, 4), "auc_flipped": flipped, "cnr": round(cnr, 4),
                         "mean_figure": round(float(values[name][figure == 1].mean()), 4),
                         "mean_background": round(float(values[name][figure == 0].mean()), 4),
                         **otsu_decision(values[name], figure)}
        r = results[name]
        print(f"  {name:<6}{r['auc']:>8.4f}{'ใช่' if flipped else '-':>9}{r['cnr']:>8.3f}{r['eta']:>8.4f}{r['accuracy']:>8.4f}"
              f"{r['balanced_accuracy']:>9.4f}{r['f1']:>8.4f}{r['predicted_figure_dots']:>10}")

    # ----- ภาพ -----
    best_pca = max(["PCA1", "PCA2", "PCA3"], key=lambda k: results[k]["auc"])
    pc_image = pca.transform(bgr01.reshape(-1, 3).astype(np.float64))[:, int(best_pca[-1]) - 1].reshape(plate.shape[:2])
    fig = plt.figure(figsize=(20, 10.5))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.25, 1.0])
    panels = [(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB), "plate.png", None),
              (channels["gray"], f"gray (AUC {results['gray']['auc']:.3f}, eta {results['gray']['eta']:.3f})", "gray"),
              (channels["a*"], f"a* (AUC {results['a*']['auc']:.3f}, eta {results['a*']['eta']:.3f})", "gray"),
              (pc_image, f"{best_pca} (AUC {results[best_pca]['auc']:.3f}, eta {results[best_pca]['eta']:.3f})", "gray")]
    for i, (image, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(image, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")
    ax = fig.add_subplot(grid[1, :])
    pos = np.arange(len(axes_names))
    ax.bar(pos - 0.2, [results[n]["auc"] for n in axes_names], 0.4, label="AUC (figure dots vs background dots)")
    ax.bar(pos + 0.2, [results[n]["eta"] for n in axes_names], 0.4, label="Otsu eta (no labels used)")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xticks(pos)
    ax.set_xticklabels(axes_names)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Per-axis separability of {len(ids)} dots ({int(figure.sum())} in the figure)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    out_png = RESULT_DIR / "16_plate_channels.png"
    fig.savefig(out_png, dpi=100)
    plt.close(fig)

    out_json = RESULT_DIR / "16_plate_channels.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"n_dots": int(len(ids)), "n_figure_dots": int(figure.sum()), "n_background_dots": int((figure == 0).sum()),
                   "all_background_baseline": all_bg, "pca": pca_info, "best_pca_axis": best_pca,
                   "lda_direction_bgr_fit_on_all_dots": [round(float(v), 4) for v in lda_dir],
                   "axes": results, "elapsed_seconds": round(time.time() - t0, 1)}, f, ensure_ascii=False, indent=2)
    print(f"\nบันทึก {out_png}\nบันทึก {out_json}\nใช้เวลา {time.time() - t0:.1f} วินาที")


if __name__ == "__main__":
    main()
