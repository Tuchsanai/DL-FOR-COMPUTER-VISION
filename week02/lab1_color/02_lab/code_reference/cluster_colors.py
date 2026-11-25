"""ขั้นที่ 5: จัดกลุ่มสีของพิกเซลลูกบอลโดยไม่กำหนดช่วง Hue เอง (k-means / Gaussian mixture)

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/cluster_colors.py game0.jpg
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

# ---------- 1) ค่าที่กำหนด ----------
LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab1_color/02_lab
REPO_DIR = LAB_DIR.parents[2]
RESULT_DIR = LAB_DIR / "results"

PANEL_ROWS = 800          # แผงลูกบอล = 800 แถวบน
S_MIN, V_MIN = 90, 90     # พิกเซลลูกบอล: S และ V ไม่ต่ำกว่า 90
N_SAMPLE = 20000          # จำนวนพิกเซลที่สุ่มมาฝึก
SEED = 0
K_RANGE = range(2, 11)    # K ที่ลอง: 2..10
K_FINAL = 6
SIGMA, WINDOW, MIN_PEAK = 2.0, 61, 8.0     # การหายอดของ distance transform (เหมือนขั้นที่ 4)
TRUTH_SORTED = [14, 18, 19, 26, 33, 40]    # เฉลยที่เรียงแล้ว
PROB_THRESHOLD = 0.9
EDGE_PX = 5               # "ขอบ" = ห่างจากขอบไม่เกินกี่พิกเซล


def parse_args():
    p = argparse.ArgumentParser(description="จัดกลุ่มสีของพิกเซลลูกบอลด้วย k-means และ Gaussian mixture")
    p.add_argument("image", nargs="?", default="game0.jpg",
                   help="ชื่อไฟล์ภาพ (หาใน images/ ของรีโป แล้วใน data/) หรือ path เต็ม")
    return p.parse_args()


def find_image(name):
    for cand in (Path(name), REPO_DIR / "images" / name, LAB_DIR / "data" / name):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"หาไฟล์ภาพไม่เจอ: {name}")


# ---------- 2) นับลูกบอลของกลุ่มหนึ่งด้วยยอดของ distance transform ----------
def count_peaks(mask):
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    smooth = cv2.GaussianBlur(dist, (0, 0), SIGMA)
    local_max = cv2.dilate(smooth, np.ones((WINDOW, WINDOW), np.uint8))
    is_peak = ((smooth == local_max) & (smooth > MIN_PEAK)).astype(np.uint8)
    return cv2.connectedComponents(is_peak, connectivity=8)[0] - 1


def count_balls_per_cluster(labels_flat, ball_idx, shape, k):
    """labels_flat: ป้ายกลุ่มของพิกเซลลูกบอลแต่ละพิกเซล -> จำนวนลูกบอลของแต่ละกลุ่ม"""
    label_map = np.full(shape[0] * shape[1], -1, np.int32)
    label_map[ball_idx] = labels_flat
    label_map = label_map.reshape(shape)
    counts = [count_peaks((label_map == c).astype(np.uint8) * 255) for c in range(k)]
    return counts, label_map


def main():
    args = parse_args()
    image_path = find_image(args.image)
    tag = f"5_{image_path.stem}"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- 3) เตรียมข้อมูล ----------
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"อ่านภาพไม่ได้: {image_path}")
    panel = cv2.GaussianBlur(img[:PANEL_ROWS], (5, 5), 0)          # เบลอ Gaussian 5x5
    h, w = panel.shape[:2]
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    ball_mask = (hsv[:, :, 1] >= S_MIN) & (hsv[:, :, 2] >= V_MIN)  # พิกเซลลูกบอล
    ball_idx = np.flatnonzero(ball_mask.ravel())
    lab = cv2.cvtColor(panel.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)   # L 0-100, a*, b* มีเครื่องหมาย

    features = {                                                    # คุณลักษณะของพิกเซลลูกบอลทุกพิกเซล
        "BGR": panel.reshape(-1, 3)[ball_idx].astype(np.float64),
        "Lab": lab.reshape(-1, 3)[ball_idx].astype(np.float64),
        "ab": lab.reshape(-1, 3)[ball_idx][:, 1:].astype(np.float64),
    }
    n_ball = len(ball_idx)
    rng = np.random.default_rng(SEED)
    sample = rng.choice(n_ball, size=min(N_SAMPLE, n_ball), replace=False)   # ตัวอย่างสุ่ม 20,000 พิกเซล
    print(f"ภาพ {image_path.name}: แผง {h}x{w}  พิกเซลลูกบอล {n_ball:,} ({100.0 * n_ball / (h * w):.1f}%)  "
          f"ตัวอย่างฝึก {len(sample):,}")

    # ---------- 4) เลือก K ในระนาบ a*-b* ----------
    x_ab = features["ab"][sample]
    k_selection = []
    print("\nเลือก K ในระนาบ a*-b*")
    print(f"  {'K':>3}{'silhouette (k-means)':>24}{'BIC (GMM full)':>20}")
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(x_ab)
        sil = float(silhouette_score(x_ab, km.labels_))
        gm = GaussianMixture(n_components=k, covariance_type="full", n_init=3, random_state=SEED).fit(x_ab)
        bic = float(gm.bic(x_ab))
        k_selection.append({"k": k, "silhouette": round(sil, 4), "bic": round(bic, 1)})
        print(f"  {k:>3}{sil:>24.4f}{bic:>20.1f}")
    best_sil = max(k_selection, key=lambda d: d["silhouette"])["k"]
    best_bic = min(k_selection, key=lambda d: d["bic"])["k"]
    print(f"  silhouette สูงสุดที่ K = {best_sil} · BIC ต่ำสุดที่ K = {best_bic}")

    # ---------- 5) K = 6: k-means กับ GMM ใน 3 ปริภูมิสี ----------
    comparison = []
    gmm_ab = None
    print(f"\nK = {K_FINAL}: นับลูกบอลของแต่ละกลุ่ม (ยอด distance transform หน้าต่าง {WINDOW} ค่า > {MIN_PEAK:g})")
    print(f"  เฉลยที่เรียงแล้ว: {TRUTH_SORTED}")
    for space, x_all in features.items():
        x_train = x_all[sample]
        for method in ("kmeans", "gmm"):
            if method == "kmeans":
                model = KMeans(n_clusters=K_FINAL, n_init=10, random_state=SEED).fit(x_train)
            else:
                model = GaussianMixture(n_components=K_FINAL, covariance_type="full", n_init=3,
                                        random_state=SEED).fit(x_train)
                if space == "ab":
                    gmm_ab = model
            labels = model.predict(x_all)                            # ทำนายพิกเซลลูกบอลทุกพิกเซล
            counts, _ = count_balls_per_cluster(labels, ball_idx, (h, w), K_FINAL)
            counts_sorted = sorted(counts)
            abs_err = int(sum(abs(a - b) for a, b in zip(counts_sorted, TRUTH_SORTED)))
            comparison.append({
                "space": space, "method": method, "counts_sorted": counts_sorted,
                "total": int(sum(counts)), "abs_error_sum": abs_err,
                "match": counts_sorted == TRUTH_SORTED,
                "cluster_pixels": [int((labels == c).sum()) for c in range(K_FINAL)],
                "cluster_counts": [int(c) for c in counts],
            })
            print(f"  {space:<4}{method:<8} {str(counts_sorted):<28} รวม {sum(counts):>4}  "
                  f"ผลต่างรวม {abs_err:>3}  {'ตรงเฉลย' if counts_sorted == TRUTH_SORTED else 'ไม่ตรง'}")

    # ---------- 6) GMM ในระนาบ a*-b*: ความน่าจะเป็น ขอบ และแกนของวงรี ----------
    proba = gmm_ab.predict_proba(features["ab"])                     # ความน่าจะเป็นของแต่ละกลุ่ม
    max_prob = proba.max(axis=1)
    labels_ab = proba.argmax(axis=1)
    uncertain = max_prob < PROB_THRESHOLD
    frac_uncertain = float(uncertain.mean())

    label_map = np.full(h * w, -1, np.int32)
    label_map[ball_idx] = labels_ab
    label_map = label_map.reshape(h, w)
    # ขอบ (นิยามหลัก): ห่างจากพิกเซลที่ไม่ใช่กลุ่มเดียวกัน (พื้นหลังหรือกลุ่มอื่น) ไม่เกิน EDGE_PX
    dist_same = np.zeros((h, w), np.float32)
    for c in range(K_FINAL):
        dist_same = np.maximum(dist_same, cv2.distanceTransform((label_map == c).astype(np.uint8), cv2.DIST_L2, 5))
    edge_cluster = (dist_same.ravel()[ball_idx] <= EDGE_PX)
    # ขอบ (นิยามรอง): ห่างจากพิกเซลที่ไม่ใช่ลูกบอล (S หรือ V < 90) ไม่เกิน EDGE_PX
    dist_ball = cv2.distanceTransform(ball_mask.astype(np.uint8), cv2.DIST_L2, 5)
    edge_ball = (dist_ball.ravel()[ball_idx] <= EDGE_PX)

    def pct(a):
        return round(100.0 * float(a), 2)

    n_unc = max(int(uncertain.sum()), 1)
    edge_stats = {
        "edge_px": EDGE_PX,
        "uncertain_fraction": round(frac_uncertain, 4),
        "uncertain_pixels": int(uncertain.sum()),
        "uncertain_at_edge_pct": pct((uncertain & edge_cluster).sum() / n_unc),
        "all_ball_pixels_at_edge_pct": pct(edge_cluster.mean()),
        "uncertain_at_ballmask_edge_pct": pct((uncertain & edge_ball).sum() / n_unc),
        "all_ball_pixels_at_ballmask_edge_pct": pct(edge_ball.mean()),
    }
    print(f"\nGMM ในระนาบ a*-b* (K = {K_FINAL})")
    print(f"  พิกเซลที่ความน่าจะเป็นสูงสุด < {PROB_THRESHOLD}: {int(uncertain.sum()):,} จาก {n_ball:,} "
          f"= {100.0 * frac_uncertain:.2f}%")
    print(f"  ในจำนวนนี้อยู่ที่ขอบลูกบอล (ห่างจากพิกเซลนอกกลุ่มตัวเอง <= {EDGE_PX} px): "
          f"{edge_stats['uncertain_at_edge_pct']:.1f}%   "
          f"(เทียบ: พิกเซลลูกบอลทั้งหมดอยู่ที่ขอบ {edge_stats['all_ball_pixels_at_edge_pct']:.1f}%)")
    print(f"  ถ้านิยามขอบจาก mask ลูกบอลอย่างเดียว (ห่างจากพิกเซลที่ S หรือ V < 90 <= {EDGE_PX} px): "
          f"{edge_stats['uncertain_at_ballmask_edge_pct']:.1f}%   "
          f"(เทียบ: ทั้งหมด {edge_stats['all_ball_pixels_at_ballmask_edge_pct']:.1f}%)")

    clusters = []
    bgr_all = panel.reshape(-1, 3)[ball_idx]
    print("  แกนของแต่ละกลุ่ม (ความยาวเต็มแกนของวงรี 2 sigma = 4 x sqrt(eigenvalue) หน่วย a*b*)")
    print(f"  {'กลุ่ม':<6}{'a*':>8}{'b*':>8}{'น้ำหนัก':>9}{'แกนยาว':>9}{'แกนสั้น':>9}{'ยาว/สั้น':>9}{'มุม':>7}   สีเฉลี่ย (B,G,R)")
    for c in range(K_FINAL):
        evals, evecs = np.linalg.eigh(gmm_ab.covariances_[c])       # ค่าเรียงจากน้อยไปมาก
        minor, major = 4.0 * np.sqrt(evals[0]), 4.0 * np.sqrt(evals[1])
        angle = float(np.degrees(np.arctan2(evecs[1, 1], evecs[0, 1])))   # ทิศของแกนยาวในระนาบ a*-b*
        member = labels_ab == c
        mean_bgr = bgr_all[member].mean(axis=0) if member.any() else np.zeros(3)
        clusters.append({
            "cluster": c, "mean_a": round(float(gmm_ab.means_[c, 0]), 2),
            "mean_b": round(float(gmm_ab.means_[c, 1]), 2), "weight": round(float(gmm_ab.weights_[c]), 4),
            "major_axis": round(float(major), 2), "minor_axis": round(float(minor), 2),
            "axis_ratio": round(float(major / minor), 2), "angle_deg": round(angle, 1),
            "pixels": int(member.sum()), "mean_bgr": [round(float(v), 1) for v in mean_bgr],
            "uncertain_pct": pct(uncertain[member].mean()) if member.any() else 0.0,
        })
        print(f"  {c:<6}{gmm_ab.means_[c, 0]:>8.1f}{gmm_ab.means_[c, 1]:>8.1f}{gmm_ab.weights_[c]:>9.3f}"
              f"{major:>9.1f}{minor:>9.1f}{major / minor:>9.2f}{angle:>7.0f}   "
              f"({mean_bgr[0]:.0f}, {mean_bgr[1]:.0f}, {mean_bgr[2]:.0f})")

    # ---------- 7) ภาพรวม ----------
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))

    ks = [d["k"] for d in k_selection]
    ax = axes[0]
    ax.plot(ks, [d["silhouette"] for d in k_selection], "o-", color="tab:blue")
    ax.set_xlabel("K")
    ax.set_ylabel("silhouette (k-means)", color="tab:blue")
    ax.axvline(K_FINAL, color="gray", linestyle=":")
    ax2 = ax.twinx()
    ax2.plot(ks, [d["bic"] for d in k_selection], "s--", color="tab:red")
    ax2.set_ylabel("BIC (GMM, full covariance)", color="tab:red")
    ax.set_title(f"Choosing K in a*-b* plane (best silhouette K={best_sil}, lowest BIC K={best_bic})")

    ax = axes[1]
    rgb_sample = bgr_all[sample][:, ::-1] / 255.0                   # ระบายจุดด้วยสีจริงของพิกเซล
    ax.scatter(x_ab[:, 0], x_ab[:, 1], c=rgb_sample, s=3, linewidths=0)
    for cl in clusters:
        ax.add_patch(Ellipse((cl["mean_a"], cl["mean_b"]), width=cl["major_axis"], height=cl["minor_axis"],
                             angle=cl["angle_deg"], fill=False, edgecolor="black", linewidth=1.5))
        ax.plot(cl["mean_a"], cl["mean_b"], "k+", markersize=12, markeredgewidth=2)
        ax.annotate(str(cl["cluster"]), (cl["mean_a"], cl["mean_b"]), textcoords="offset points",
                    xytext=(8, 8), fontsize=12, fontweight="bold")
    ax.set_xlabel("a*")
    ax.set_ylabel("b*")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"Ball pixels in a*-b* plane, GMM K={K_FINAL}: centers (+) and 2-sigma ellipses")

    ax = axes[2]
    prob_map = np.full(h * w, np.nan, np.float32)
    prob_map[ball_idx] = max_prob
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("black")                                           # พิกเซลที่ไม่ใช่ลูกบอล = ดำ
    im = ax.imshow(prob_map.reshape(h, w), cmap=cmap, vmin=1.0 / K_FINAL, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.04, label="max posterior probability")
    ax.set_title(f"Max probability map (GMM a*b*): {100.0 * frac_uncertain:.1f}% of ball pixels < {PROB_THRESHOLD}")
    ax.axis("off")

    fig.tight_layout()
    out_img = RESULT_DIR / f"{tag}_clusters.jpg"
    fig.savefig(str(out_img), dpi=100)
    plt.close(fig)

    out_json = RESULT_DIR / f"{tag}_clusters.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "image": image_path.name, "panel_rows": PANEL_ROWS, "blur": "Gaussian 5x5",
            "s_min": S_MIN, "v_min": V_MIN, "ball_pixels": int(n_ball), "n_sample": int(len(sample)),
            "seed": SEED, "k_selection": k_selection, "best_k_silhouette": best_sil, "best_k_bic": best_bic,
            "k_final": K_FINAL, "peak_window": WINDOW, "peak_min": MIN_PEAK, "peak_sigma": SIGMA,
            "truth_sorted": TRUTH_SORTED, "comparison": comparison,
            "gmm_ab": {"prob_threshold": PROB_THRESHOLD, **edge_stats, "clusters": clusters},
        }, f, ensure_ascii=False, indent=2)
    print(f"\nบันทึก {out_img}\nบันทึก {out_json}")


if __name__ == "__main__":
    main()
