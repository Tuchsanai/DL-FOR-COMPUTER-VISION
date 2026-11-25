"""ขั้นที่ 9: นับลูกบอลในแผงลูกบอล (800 แถวบน) โดยไม่ใช้ช่วง Hue ตายตัว
จัดกลุ่ม Hue เป็น 6 กลุ่มด้วย k-means บนค่า H ตรง ๆ เทียบกับ von Mises mixture (Hue เป็นวงกลม)

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/hue_mixture.py game0.jpg
    python code/hue_mixture.py game0.jpg data/game0_dim.jpg data/game0_warm.jpg
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import i0e
from sklearn.cluster import KMeans

# ใช้ของขั้นที่ 4 (หายอดของ distance transform) และขั้นที่ 8 (สนามแสงจาก Gaussian process) ซ้ำ
from count_balls_dt import PANEL_ROWS, TRUTH, find_image, find_peaks
from illumination_gp import divide_light, fit_gp, sample_light

# ---------- 1) ค่าที่กำหนด ----------
LAB_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = LAB_DIR / "results"

SEED = 0
BLUR = 5
S_MIN, V_MIN = 90, 90         # พิกเซลลูกบอล: S และ V ไม่ต่ำกว่า 90 หลังหารสนามแสง
H_BINS = 180                  # Hue ของ OpenCV มีค่า 0-179 (1 หน่วย = 2 องศา)
RED_HALF_WIDTH = 15           # สีแดง = Hue ที่ห่างจาก 0 ไม่เกิน 15 บนวงกลม
N_GROUPS = 6
KMEANS_SAMPLES = 20000
PEAK_MIN_SEP = 0.35           # เรเดียน: ระยะห่างขั้นต่ำของยอดเริ่มต้น
KAPPA_INIT = 20.0
EM_ITERS = 200
COUNT_WINDOW = 61             # หน้าต่างหายอดของ distance transform (ค่ามากกว่า 8 กำหนดใน find_peaks)
NAMES = ["red", "yellow", "green", "cyan", "blue", "purple"]      # ลำดับบนวงกลม เริ่มจากแดง
BIN_ANGLES = 2.0 * np.pi * np.arange(H_BINS) / H_BINS             # มุมของ Hue แต่ละค่า (เรเดียน)
PLOT_RGB = {"red": "#d62728", "yellow": "#e0b000", "green": "#2ca02c", "cyan": "#17becf",
            "blue": "#1f3fbf", "purple": "#b030c0"}


def parse_args():
    p = argparse.ArgumentParser(description="นับลูกบอลด้วยการจัดกลุ่ม Hue (k-means เทียบกับ von Mises mixture)")
    p.add_argument("images", nargs="*", default=["game0.jpg"],
                   help="ชื่อไฟล์ภาพ 1 ภาพหรือหลายภาพ (หาใน images/ ของรีโป แล้วใน data/) หรือ path เต็ม")
    return p.parse_args()


# ---------- 2) สถิติบนวงกลม ----------
def circ_dist(a, b):
    """ระยะบนวงกลมของ Hue (หน่วย H, คาบ 180)"""
    d = np.abs(np.asarray(a, dtype=np.float64) - b) % H_BINS
    return np.minimum(d, H_BINS - d)


def red_statistics(hist):
    """ค่าเฉลี่ยแบบเส้นตรง, ค่าเฉลี่ยบนวงกลม และความยาวเวกเตอร์ลัพธ์ R ของ Hue ที่ห่างจาก 0 ไม่เกิน 15"""
    hues = np.arange(H_BINS)
    w = np.where(circ_dist(hues, 0) <= RED_HALF_WIDTH, hist, 0).astype(np.float64)
    n = w.sum()
    if n == 0:
        return {"n_pixels": 0, "linear_mean": None, "circular_mean": None, "R": None}
    c, s = (w * np.cos(BIN_ANGLES)).sum() / n, (w * np.sin(BIN_ANGLES)).sum() / n
    return {"n_pixels": int(n),
            "linear_mean": round(float((w * hues).sum() / n), 2),
            "circular_mean": round(float(np.degrees(np.arctan2(s, c)) % 360.0 / 2.0), 2),     # กลับเป็นหน่วย H
            "R": round(float(np.hypot(c, s)), 4)}


# ---------- 3) k-means บนค่า H ตรง ๆ ----------
def kmeans_hue(h_values):
    """คืน (จุดกลาง 6 ค่า, ตาราง Hue -> หมายเลขกลุ่ม) โดยมอง H เป็นเส้นตรง 0-179"""
    rng = np.random.default_rng(SEED)
    n = min(KMEANS_SAMPLES, len(h_values))
    sample = rng.choice(h_values, size=n, replace=False).astype(np.float64).reshape(-1, 1)
    km = KMeans(n_clusters=N_GROUPS, n_init=10, random_state=SEED).fit(sample)
    centers = km.cluster_centers_.ravel()
    lookup = np.abs(np.arange(H_BINS)[:, None] - centers[None, :]).argmin(axis=1)      # ระยะแบบเส้นตรง
    return centers, lookup


# ---------- 4) von Mises mixture (EM บน histogram) ----------
def vm_logpdf(theta, mu, kappa):
    """log ของ von Mises: exp(kappa cos(theta - mu)) / (2 pi I0(kappa)) ใช้ i0e กันค่าล้น"""
    return kappa * (np.cos(theta - mu) - 1.0) - np.log(2.0 * np.pi * i0e(kappa))


def initial_peaks(hist):
    """ยอดสูงสุด N_GROUPS ยอดของ histogram ที่ห่างกันเกิน PEAK_MIN_SEP เรเดียน"""
    picked = []
    for j in np.argsort(hist)[::-1]:
        d = np.abs(np.angle(np.exp(1j * (BIN_ANGLES[j] - BIN_ANGLES[picked])))) if picked else np.array([np.inf])
        if d.min() > PEAK_MIN_SEP:
            picked.append(int(j))
        if len(picked) == N_GROUPS:
            break
    return BIN_ANGLES[picked]


def fit_von_mises_mixture(hist):
    """EM: น้ำหนักของแต่ละมุมคือจำนวนพิกเซลใน bin นั้น คืน (mu, kappa, weight, ตาราง Hue -> กลุ่ม, log-likelihood)"""
    counts = hist.astype(np.float64)
    mu = initial_peaks(hist)
    k = len(mu)
    kappa = np.full(k, KAPPA_INIT)
    weight = np.full(k, 1.0 / k)
    loglik = 0.0
    for _ in range(EM_ITERS):
        # E-step: ความรับผิดชอบของแต่ละกลุ่มต่อแต่ละ bin
        logp = np.log(weight)[None, :] + vm_logpdf(BIN_ANGLES[:, None], mu[None, :], kappa[None, :])
        top = logp.max(axis=1, keepdims=True)
        log_total = top + np.log(np.exp(logp - top).sum(axis=1, keepdims=True))
        resp = np.exp(logp - log_total)
        loglik = float((counts * log_total.ravel()).sum())
        # M-step: ค่าเฉลี่ยบนวงกลมแบบถ่วงน้ำหนัก และ kappa จากความยาวเวกเตอร์ลัพธ์
        w = counts[:, None] * resp
        total = w.sum(axis=0) + 1e-12
        c, s = (w * np.cos(BIN_ANGLES)[:, None]).sum(axis=0), (w * np.sin(BIN_ANGLES)[:, None]).sum(axis=0)
        mu = np.arctan2(s, c) % (2.0 * np.pi)
        r_bar = np.clip(np.hypot(c, s) / total, 1e-6, 1.0 - 1e-6)
        kappa = np.clip(r_bar * (2.0 - r_bar ** 2) / (1.0 - r_bar ** 2), 0.1, 2000.0)     # ค่าประมาณของ A^-1(R)
        weight = total / total.sum()
    logp = np.log(weight)[None, :] + vm_logpdf(BIN_ANGLES[:, None], mu[None, :], kappa[None, :])
    return mu, kappa, weight, logp.argmax(axis=1), loglik


# ---------- 5) ตั้งชื่อกลุ่ม และนับ ----------
def name_groups(centers_h):
    """กลุ่มที่ใกล้ H = 0 ที่สุดบนวงกลมคือแดง แล้วเรียงตามมุมที่เพิ่มขึ้น คืน {หมายเลขกลุ่ม: ชื่อ}"""
    centers_h = np.asarray(centers_h, dtype=np.float64)
    red = int(np.argmin(circ_dist(centers_h, 0)))
    order = np.argsort((centers_h - centers_h[red]) % H_BINS)        # แดงได้ 0 จึงมาก่อน
    return {int(g): NAMES[i] for i, g in enumerate(order) if i < len(NAMES)}


def count_groups(hue, ball, lookup, names):
    """นับลูกบอลของแต่ละกลุ่มด้วยยอดของ distance transform"""
    group_map = lookup[hue]
    counts = {n: 0 for n in NAMES}
    for g, name in names.items():
        mask = (ball & (group_map == g)).astype(np.uint8) * 255
        _, _, peaks = find_peaks(mask, COUNT_WINDOW)
        counts[name] = len(peaks)
    return counts


def summarize(counts):
    return {"counts": counts, "total": int(sum(counts.values())),
            "abs_error": int(sum(abs(counts[k] - TRUTH[k]) for k in TRUTH)),
            "colors_correct": int(sum(counts[k] == TRUTH[k] for k in TRUTH))}


def process_image(image_path):
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"อ่านภาพไม่ได้: {image_path}")
    panel = cv2.GaussianBlur(img, (BLUR, BLUR), 0)[:PANEL_ROWS]
    v = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)[:, :, 2]
    points, values = sample_light(v)                                   # ช่อง 80x80, P99 ของ V
    field, _, kernel = fit_gp(points, values, v.shape)
    hsv = cv2.cvtColor(divide_light(panel, field), cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    ball = (hsv[:, :, 1] >= S_MIN) & (hsv[:, :, 2] >= V_MIN)
    hist = np.bincount(hue[ball], minlength=H_BINS).astype(np.int64)
    print(f"\n=== {image_path.name}: แผงลูกบอล {panel.shape} · พิกเซลลูกบอล {int(ball.sum()):,} "
          f"({100 * ball.mean():.1f}%) · สนามแสง {field.min():.2f}-{field.max():.2f}")
    if ball.sum() < N_GROUPS:
        raise RuntimeError("พิกเซลลูกบอลน้อยเกินไป")

    red = red_statistics(hist)
    print(f"  สีแดง (H ห่างจาก 0 ไม่เกิน {RED_HALF_WIDTH}): {red['n_pixels']:,} พิกเซล · ค่าเฉลี่ยแบบเส้นตรง "
          f"{red['linear_mean']} · ค่าเฉลี่ยบนวงกลม {red['circular_mean']} · R = {red['R']}")

    km_centers, km_lookup = kmeans_hue(hue[ball])
    km_names = name_groups(km_centers)
    km = summarize(count_groups(hue, ball, km_lookup, km_names))

    mu, kappa, weight, vm_lookup, loglik = fit_von_mises_mixture(hist)
    mu_h = mu / (2.0 * np.pi) * H_BINS
    vm_names = name_groups(mu_h)
    vm = summarize(count_groups(hue, ball, vm_lookup, vm_names))

    print("  k-means จุดกลาง H: " + " · ".join(f"{km_names[g]} {km_centers[g]:.1f}" for g in np.argsort(km_centers)))
    print("  von Mises   mu H: " + " · ".join(f"{vm_names.get(g, '?')} {mu_h[g]:.1f} (kappa {kappa[g]:.0f}, "
                                                f"w {weight[g]:.3f})" for g in np.argsort(mu_h)))
    print(f"  {'':<12}" + "".join(f"{n:>8}" for n in NAMES) + f"{'รวม':>8}{'ผิดรวม':>8}")
    print(f"  {'เฉลย':<12}" + "".join(f"{TRUTH[n]:>8}" for n in NAMES) + f"{sum(TRUTH.values()):>8}")
    for label, res in (("k-means", km), ("von Mises", vm)):
        print(f"  {label:<12}" + "".join(f"{res['counts'][n]:>8}" for n in NAMES)
              + f"{res['total']:>8}{res['abs_error']:>8}")

    return {
        "image": image_path.name, "ball_pixels": int(ball.sum()), "gp_kernel": str(kernel),
        "field_range": [round(float(field.min()), 4), round(float(field.max()), 4)],
        "red_statistics": red,
        "kmeans": {"centers_h": {km_names[g]: round(float(km_centers[g]), 2) for g in range(len(km_centers))}, **km},
        "von_mises": {"components": {vm_names.get(g, f"extra{g}"): {"mu_h": round(float(mu_h[g]), 2),
                                                                 "kappa": round(float(kappa[g]), 2),
                                                                 "weight": round(float(weight[g]), 4)}
                                     for g in range(len(mu))},
                      "n_components": int(len(mu)), "log_likelihood": round(loglik, 1), **vm},
        "_plot": {"hist": hist, "mu": mu, "kappa": kappa, "weight": weight, "vm_names": vm_names,
                  "km_centers": km_centers, "km_names": km_names},
    }


def plot_all(results, out_path):
    """histogram ของ Hue ของทุกภาพ + เส้นของ mixture + จุดกลางของ k-means"""
    fig, axes = plt.subplots(len(results), 1, figsize=(13, 3.6 * len(results)), squeeze=False)
    hues = np.arange(H_BINS)
    for ax, res in zip(axes[:, 0], results):
        p = res["_plot"]
        n = p["hist"].sum()
        ax.bar(hues, p["hist"], width=1.0, color="0.75", label="Hue histogram (ball pixels)")
        total = np.zeros(H_BINS)
        for g in range(len(p["mu"])):
            curve = n * p["weight"][g] * np.exp(vm_logpdf(BIN_ANGLES, p["mu"][g], p["kappa"][g])) * (2 * np.pi / H_BINS)
            total += curve
            name = p["vm_names"].get(g, "extra")
            ax.plot(hues, curve, color=PLOT_RGB.get(name, "black"), linewidth=1.8)
        ax.plot(hues, total, "k-", linewidth=0.8, label="von Mises mixture (sum)")
        top = max(float(p["hist"].max()), 1.0)
        for g, c in enumerate(p["km_centers"]):
            name = p["km_names"][g]
            ax.plot([c], [top * 1.08], marker="v", markersize=10, color=PLOT_RGB[name], markeredgecolor="black",
                    label="k-means centres" if g == 0 else None)
            ax.axvline(c, color=PLOT_RGB[name], linestyle=":", linewidth=1)
        ax.set_xlim(-0.5, H_BINS - 0.5)
        ax.set_ylim(0, top * 1.18)
        ax.set_ylabel("pixels")
        ax.set_title(f"{res['image']}: k-means count {res['kmeans']['total']} (abs err {res['kmeans']['abs_error']}) | "
                     f"von Mises count {res['von_mises']['total']} (abs err {res['von_mises']['abs_error']}) | "
                     f"truth {sum(TRUTH.values())}")
        ax.legend(loc="upper right", fontsize=8)
    axes[-1, 0].set_xlabel("Hue (OpenCV 0-179); colours of curves / markers = group name")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=100)
    plt.close(fig)


def main():
    args = parse_args()
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [find_image(name) for name in args.images]
    results = [process_image(p) for p in paths]
    tag = "all" if len(paths) > 1 else paths[0].stem

    print("\nสรุป (จำนวนรวม / ผลรวมค่าผิด / จำนวนสีที่นับตรง)")
    for res in results:
        k, v = res["kmeans"], res["von_mises"]
        print(f"  {res['image']:<24} k-means {k['total']:>4} / {k['abs_error']:>3} / {k['colors_correct']}   "
              f"von Mises {v['total']:>4} / {v['abs_error']:>3} / {v['colors_correct']}")

    out_img = RESULT_DIR / f"9_hue_mixture_{tag}.png"
    plot_all(results, out_img)
    out_json = RESULT_DIR / f"9_hue_mixture_{tag}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "settings": {"blur": BLUR, "s_min": S_MIN, "v_min": V_MIN, "red_half_width": RED_HALF_WIDTH,
                         "kmeans_samples": KMEANS_SAMPLES, "peak_min_sep_rad": PEAK_MIN_SEP,
                         "kappa_init": KAPPA_INIT, "em_iters": EM_ITERS, "count_window": COUNT_WINDOW},
            "truth": TRUTH, "truth_total": int(sum(TRUTH.values())),
            "images": [{k: v for k, v in res.items() if k != "_plot"} for res in results],
            "elapsed_seconds": round(time.time() - t0, 2),
        }, f, ensure_ascii=False, indent=2)
    print(f"\nบันทึก {out_img}\nบันทึก {out_json}\nใช้เวลา {time.time() - t0:.1f} วินาที")


if __name__ == "__main__":
    main()
