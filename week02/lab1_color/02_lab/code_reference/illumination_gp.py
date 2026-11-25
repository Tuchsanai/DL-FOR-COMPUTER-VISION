"""ขั้นที่ 8: ประมาณสนามแสงของแผงลูกบอล (800 แถวบน) แล้วหารออกจากภาพ ก่อนนับด้วยช่วง HSV ตายตัว

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/illumination_gp.py game0_shadow.jpg --truth illum_shadow.npy
    python code/illumination_gp.py game0_dim.jpg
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
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

# ใช้ช่วง HSV, เฉลย และวิธีหายอดชุดเดียวกับขั้นที่ 4 (ไฟล์ count_balls_dt.py อยู่โฟลเดอร์เดียวกัน)
from count_balls_dt import COLORS, PANEL_ROWS, TRUTH, color_mask, find_image, find_peaks

# ---------- 1) ค่าที่กำหนด ----------
LAB_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = LAB_DIR / "results"

SEED = 0
BLUR = 5              # Gaussian 5x5 ก่อนทำอย่างอื่น
CELL = 80             # ช่องเก็บตัวอย่าง 80x80 พิกเซล
PERCENTILE = 99       # ตัวอย่างของแสง = เปอร์เซ็นไทล์ที่ 99 ของ V ในช่อง
COORD_UNIT = 1000.0   # พิกัดที่ป้อนให้โมเดลมีหน่วยเป็นพันพิกเซล
LENGTH_INIT, LENGTH_BOUNDS = 0.3, (0.2, 5.0)
GP_GRID = 8           # ทำนาย Gaussian process ทุก 8 พิกเซล แล้วขยายเป็นขนาดเต็ม
MAX_WINDOW = 81       # หน้าต่างของค่าสูงสุดของ V
MAX_SIGMA = 40        # Gaussian ที่เบลอค่าสูงสุด
COUNT_WINDOW = 61     # หน้าต่างหายอดของ distance transform (ขั้นที่ 4)
FIELD_FLOOR = 0.05    # กันการหารด้วยค่าที่เล็กเกินไป
METHODS = ["gp", "poly1", "poly2", "max_filter"]


# ---------- 2) รับค่าตอนสั่งรัน ----------
def parse_args():
    p = argparse.ArgumentParser(description="ประมาณสนามแสงของแผงลูกบอลแล้วหารออกจากภาพ")
    p.add_argument("image", nargs="?", default="game0_shadow.jpg",
                   help="ชื่อไฟล์ภาพ (หาใน images/ ของรีโป แล้วใน data/) หรือ path เต็ม")
    p.add_argument("-t", "--truth", default=None,
                   help="ไฟล์สนามแสงจริง .npy (ถ้ามี) หาตาม path ที่ให้ แล้วใน data/")
    return p.parse_args()


def find_truth(name):
    for cand in (Path(name), LAB_DIR / "data" / name):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"หาไฟล์สนามแสงจริงไม่เจอ: {name}")


def load_truth(path, shape):
    """อ่านสนามแสงจริง แล้วทำให้มีขนาดเท่าแผงลูกบอล"""
    field = np.squeeze(np.load(str(path))).astype(np.float64)
    if field.ndim == 3:                                   # มีหลายช่องสี -> เฉลี่ยเป็นช่องเดียว
        field = field.mean(axis=2)
    if field.shape[0] > shape[0] and field.shape[1] == shape[1]:
        field = field[:shape[0]]                          # เป็นของทั้งภาพ -> ตัด 800 แถวบน
    if field.shape != shape:
        field = cv2.resize(field, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return field


# ---------- 3) ตัวอย่างของแสง ----------
def sample_light(v):
    """แบ่งแผงเป็นช่อง CELL x CELL คืน (พิกัดกลางช่อง [x, y] เป็นพิกเซล, ค่า P99 ของ V / 255)"""
    h, w = v.shape
    points, values = [], []
    for y0 in range(0, h, CELL):
        for x0 in range(0, w, CELL):
            cell = v[y0:y0 + CELL, x0:x0 + CELL]
            if cell.shape[0] < CELL // 2 or cell.shape[1] < CELL // 2:
                continue                                  # ช่องที่ขอบภาพซึ่งเล็กกว่าครึ่งช่อง ไม่ใช้
            points.append((x0 + cell.shape[1] / 2.0, y0 + cell.shape[0] / 2.0))
            values.append(np.percentile(cell, PERCENTILE) / 255.0)
    return np.array(points), np.array(values)


# ---------- 4) ประมาณสนามแสง 4 วิธี ----------
def fit_gp(points, values, shape):
    """Gaussian process regression คืน (ค่าเฉลี่ย, ส่วนเบี่ยงเบนมาตรฐาน, kernel ที่ปรับแล้ว)"""
    kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=LENGTH_INIT, length_scale_bounds=LENGTH_BOUNDS)
              + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e-1)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=SEED)
    gp.fit(points / COORD_UNIT, values)
    h, w = shape
    gy, gx = np.arange(0, h, GP_GRID) + GP_GRID / 2.0, np.arange(0, w, GP_GRID) + GP_GRID / 2.0
    xx, yy = np.meshgrid(gx, gy)
    mean, std = gp.predict(np.column_stack([xx.ravel(), yy.ravel()]) / COORD_UNIT, return_std=True)
    mean = cv2.resize(mean.reshape(xx.shape), (w, h), interpolation=cv2.INTER_LINEAR)
    std = cv2.resize(std.reshape(xx.shape), (w, h), interpolation=cv2.INTER_LINEAR)
    return mean, std, gp.kernel_


def poly_features(x, y, degree):
    cols = [np.ones_like(x), x, y]
    if degree == 2:
        cols += [x * x, x * y, y * y]
    return np.column_stack(cols)


def fit_poly(points, values, shape, degree):
    """พหุนามดีกรี 1 หรือ 2 ด้วย least squares"""
    px, py = points[:, 0] / COORD_UNIT, points[:, 1] / COORD_UNIT
    coef, *_ = np.linalg.lstsq(poly_features(px, py, degree), values, rcond=None)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    feats = poly_features(xx.ravel() / COORD_UNIT, yy.ravel() / COORD_UNIT, degree)
    return (feats @ coef).reshape(shape)


def fit_max_filter(v):
    """ค่าสูงสุดของ V ในหน้าต่าง MAX_WINDOW แล้วเบลอด้วย Gaussian"""
    local_max = cv2.dilate(v, np.ones((MAX_WINDOW, MAX_WINDOW), np.uint8))
    return cv2.GaussianBlur(local_max.astype(np.float32), (0, 0), MAX_SIGMA).astype(np.float64) / 255.0


def normalized_rmse(field, truth):
    """RMSE หลังหารสนามแสงทั้งสองด้วยค่าเฉลี่ยของตัวเอง"""
    return float(np.sqrt(np.mean((field / field.mean() - truth / truth.mean()) ** 2)))


# ---------- 5) หารแสงออก และนับลูกบอล ----------
def divide_light(panel, field):
    """หารทุกช่องสีด้วยสนามแสง (ค่า 0-1) แล้วตัดค่าให้อยู่ใน 0-255"""
    safe = np.maximum(field, FIELD_FLOOR)[:, :, None]
    return np.clip(panel.astype(np.float64) / safe, 0, 255).astype(np.uint8)


def count_balls(panel):
    """นับลูกบอลแยกตามสีแบบขั้นที่ 4: ช่วง HSV ตายตัว + ยอดของ distance transform"""
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    counts = {}
    for name, cfg in COLORS.items():
        _, _, peaks = find_peaks(color_mask(hsv, cfg["h"]), COUNT_WINDOW)
        counts[name] = len(peaks)
    return counts


def count_summary(counts):
    return {"counts": counts, "total": int(sum(counts.values())),
            "abs_error": int(sum(abs(counts[k] - TRUTH[k]) for k in TRUTH)),
            "colors_correct": int(sum(counts[k] == TRUTH[k] for k in TRUTH))}


def main():
    args = parse_args()
    t0 = time.time()
    image_path = find_image(args.image)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"อ่านภาพไม่ได้: {image_path}")
    panel = cv2.GaussianBlur(img, (BLUR, BLUR), 0)[:PANEL_ROWS]          # เบลอก่อน แล้วตัดแผงลูกบอล
    v = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)[:, :, 2]
    shape = v.shape
    print(f"ภาพ {image_path.name}: ขนาด {img.shape}  แผงลูกบอล {panel.shape}")

    points, values = sample_light(v)
    print(f"ตัวอย่างของแสง {len(values)} จุด (ช่อง {CELL}x{CELL}, P{PERCENTILE} ของ V / 255): "
          f"ต่ำสุด {values.min():.3f} · กลาง {np.median(values):.3f} · สูงสุด {values.max():.3f}")

    # ----- ประมาณสนามแสง 4 วิธี -----
    t_gp = time.time()
    gp_mean, gp_std, gp_kernel = fit_gp(points, values, shape)
    gp_seconds = time.time() - t_gp
    fields = {"gp": gp_mean, "poly1": fit_poly(points, values, shape, 1),
              "poly2": fit_poly(points, values, shape, 2), "max_filter": fit_max_filter(v)}
    print(f"Gaussian process: kernel หลังปรับ = {gp_kernel}  ({gp_seconds:.1f} วินาที)")
    print(f"  ส่วนเบี่ยงเบนมาตรฐาน: ต่ำสุด {gp_std.min():.4f} · เฉลี่ย {gp_std.mean():.4f} · สูงสุด {gp_std.max():.4f}")

    # ----- RMSE เทียบสนามแสงจริง -----
    truth, rmse = None, {}
    if args.truth:
        truth_path = find_truth(args.truth)
        truth = load_truth(truth_path, shape)
        rmse = {m: round(normalized_rmse(fields[m], truth), 4) for m in METHODS}
        print(f"สนามแสงจริง {truth_path.name}: ช่วงค่า {truth.min():.3f}-{truth.max():.3f}")
        print("  RMSE (หลังหารด้วยค่าเฉลี่ยของตัวเอง): " + " · ".join(f"{m} {rmse[m]:.4f}" for m in METHODS))

    # ----- หารแสงออก แล้วนับ -----
    corrected = {m: divide_light(panel, fields[m]) for m in METHODS}
    results = {"before": count_summary(count_balls(panel))}
    for m in METHODS:
        results[m] = count_summary(count_balls(corrected[m]))
    names = list(TRUTH)
    print(f"\nนับลูกบอล (หน้าต่าง {COUNT_WINDOW})")
    print(f"  {'':<12}" + "".join(f"{n:>8}" for n in names) + f"{'รวม':>8}{'ผิดรวม':>8}")
    print(f"  {'เฉลย':<12}" + "".join(f"{TRUTH[n]:>8}" for n in names) + f"{sum(TRUTH.values()):>8}")
    for key, res in results.items():
        print(f"  {key:<12}" + "".join(f"{res['counts'][n]:>8}" for n in names)
              + f"{res['total']:>8}{res['abs_error']:>8}")

    # ----- ภาพรวม -----
    mid = shape[0] // 2
    fig, axes = plt.subplots(2, 3, figsize=(21, 9.5))
    axes[0, 0].imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
    sc = axes[0, 0].scatter(points[:, 0], points[:, 1], c=values, cmap="viridis", s=28, edgecolors="white",
                            linewidths=0.6, vmin=0, vmax=1)
    fig.colorbar(sc, ax=axes[0, 0], fraction=0.03)
    axes[0, 0].set_title(f"{image_path.name}: {len(values)} light samples (P{PERCENTILE} of V / 255)")
    im = axes[0, 1].imshow(gp_mean, cmap="viridis", vmin=0, vmax=max(1.0, float(gp_mean.max())))
    fig.colorbar(im, ax=axes[0, 1], fraction=0.03)
    axes[0, 1].set_title("Light field: Gaussian process mean")
    im = axes[0, 2].imshow(gp_std, cmap="magma")
    fig.colorbar(im, ax=axes[0, 2], fraction=0.03)
    axes[0, 2].set_title("Gaussian process standard deviation")
    for m in METHODS:
        axes[1, 0].plot(fields[m][mid] / fields[m].mean(), label=m)
    if truth is not None:
        axes[1, 0].plot(truth[mid] / truth.mean(), "k--", linewidth=2, label="true field")
    axes[1, 0].set_title(f"Light field along middle row {mid} (each divided by its own mean)")
    axes[1, 0].set_xlabel("column (pixel)")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    axes[1, 1].imshow(cv2.cvtColor(corrected["gp"], cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f"After dividing by GP field: count {results['gp']['total']} "
                         f"(before {results['before']['total']}, truth {sum(TRUTH.values())})")
    labels = ["before"] + METHODS
    axes[1, 2].bar(labels, [results[k]["abs_error"] for k in labels], color="steelblue")
    for i, k in enumerate(labels):
        axes[1, 2].text(i, results[k]["abs_error"], f"{results[k]['abs_error']}\n(total {results[k]['total']})",
                        ha="center", va="bottom")
    axes[1, 2].set_title("Sum of absolute count errors over 6 colours")
    axes[1, 2].margins(y=0.25)
    for ax in (axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 1]):
        ax.axis("off")
    fig.tight_layout()
    out_img = RESULT_DIR / f"8_{image_path.stem}_field.jpg"
    fig.savefig(str(out_img), dpi=90)
    plt.close(fig)

    out_json = RESULT_DIR / f"8_{image_path.stem}_field.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "image": image_path.name, "panel_rows": PANEL_ROWS, "truth_field": args.truth,
            "settings": {"blur": BLUR, "cell": CELL, "percentile": PERCENTILE, "length_init": LENGTH_INIT,
                         "length_bounds": LENGTH_BOUNDS, "gp_grid": GP_GRID, "max_window": MAX_WINDOW,
                         "max_sigma": MAX_SIGMA, "count_window": COUNT_WINDOW},
            "samples": {"n": int(len(values)), "min": round(float(values.min()), 4),
                        "median": round(float(np.median(values)), 4), "max": round(float(values.max()), 4)},
            "gp": {"kernel": str(gp_kernel), "seconds": round(gp_seconds, 2),
                   "std_min": round(float(gp_std.min()), 5), "std_mean": round(float(gp_std.mean()), 5),
                   "std_max": round(float(gp_std.max()), 5)},
            "field_range": {m: [round(float(fields[m].min()), 4), round(float(fields[m].max()), 4)] for m in METHODS},
            "rmse_normalized": rmse, "truth_counts": TRUTH, "truth_total": int(sum(TRUTH.values())),
            "counting": results, "elapsed_seconds": round(time.time() - t0, 2),
        }, f, ensure_ascii=False, indent=2)
    print(f"\nบันทึก {out_img}\nบันทึก {out_json}\nใช้เวลา {time.time() - t0:.1f} วินาที")


if __name__ == "__main__":
    main()
