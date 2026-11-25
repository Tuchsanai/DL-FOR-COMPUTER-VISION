"""ขั้นที่ 4: นับลูกบอลในแผงลูกบอล (800 แถวบน) ด้วย distance transform + การหายอด

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/count_balls_dt.py game0.jpg --window 41
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# ---------- 1) ค่าที่กำหนด ----------
LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab1_color/02_lab
REPO_DIR = LAB_DIR.parents[2]
RESULT_DIR = LAB_DIR / "results"

PANEL_ROWS = 800      # แผงลูกบอล = 800 แถวบนของภาพ
S_MIN = 90
V_MIN = 90
SIGMA = 2.0           # sigma ของ Gaussian ที่ใช้เกลี่ย distance transform
MIN_PEAK = 8.0        # ยอดต้องมีค่ามากกว่านี้ (พิกเซล)

COLORS = {
    "red": {"th": "แดง", "h": [(0, 7), (172, 179)], "bgr": (0, 0, 255)},
    "yellow": {"th": "เหลือง", "h": [(18, 33)], "bgr": (0, 220, 255)},
    "green": {"th": "เขียว", "h": [(45, 75)], "bgr": (0, 200, 0)},
    "cyan": {"th": "ฟ้า", "h": [(85, 100)], "bgr": (255, 220, 0)},
    "blue": {"th": "น้ำเงิน", "h": [(103, 118)], "bgr": (255, 0, 0)},
    "purple": {"th": "ม่วง", "h": [(140, 165)], "bgr": (255, 0, 200)},
}

# เฉลยที่นับด้วยตาของแผงลูกบอล game0
TRUTH = {"red": 33, "yellow": 40, "green": 18, "cyan": 14, "blue": 26, "purple": 19}


# ---------- 2) รับค่าตอนสั่งรัน ----------
def parse_args():
    p = argparse.ArgumentParser(description="นับลูกบอลแยกตามสีด้วย distance transform + การหายอด")
    p.add_argument("image", nargs="?", default="game0.jpg",
                   help="ชื่อไฟล์ภาพ (หาใน images/ ของรีโป แล้วใน data/) หรือ path เต็ม")
    p.add_argument("-w", "--window", type=int, default=41,
                   help="ขนาดหน้าต่าง (พิกเซล) ที่ใช้หายอด (ค่าเริ่มต้น 41)")
    return p.parse_args()


def find_image(name):
    """หาไฟล์ภาพ: path ที่ให้มา -> images/ ของรีโป -> data/ ของแล็บ"""
    for cand in (Path(name), REPO_DIR / "images" / name, LAB_DIR / "data" / name):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"หาไฟล์ภาพไม่เจอ: {name}")


# ---------- 3) mask ของแต่ละสี ----------
def color_mask(hsv, h_ranges):
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for h_lo, h_hi in h_ranges:
        mask |= cv2.inRange(hsv, (h_lo, S_MIN, V_MIN), (h_hi, 255, 255))
    return mask


# ---------- 4) distance transform + หายอด ----------
def find_peaks(mask, window):
    """คืน (dist ดิบ, dist ที่เกลี่ยแล้ว, รายการยอด [(x, y, ค่าเกลี่ย, ค่าดิบ), ...])"""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)            # ระยะถึงขอบ mask ที่ใกล้ที่สุด
    smooth = cv2.GaussianBlur(dist, (0, 0), SIGMA)                # เกลี่ยให้เหลือยอดเดียวต่อลูก
    local_max = cv2.dilate(smooth, np.ones((window, window), np.uint8))  # ค่าสูงสุดในหน้าต่างรอบตัว
    is_peak = ((smooth == local_max) & (smooth > MIN_PEAK)).astype(np.uint8)
    # ยอดที่เป็นที่ราบ (หลายพิกเซลค่าเท่ากันติดกัน) ให้นับเป็นยอดเดียว
    n_labels, _, _, centroids = cv2.connectedComponentsWithStats(is_peak, connectivity=8)
    peaks = []
    for i in range(1, n_labels):
        cx, cy = centroids[i]
        x, y = int(round(cx)), int(round(cy))
        peaks.append((x, y, float(smooth[y, x]), float(dist[y, x])))
    return dist, smooth, peaks


def main():
    args = parse_args()
    if args.window < 3:
        raise SystemExit("ขนาดหน้าต่างต้องไม่ต่ำกว่า 3")
    image_path = find_image(args.image)
    tag = f"4_{image_path.stem}_w{args.window}"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"อ่านภาพไม่ได้: {image_path}")
    panel = img[:PANEL_ROWS]
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    print(f"ภาพ {image_path.name}: ขนาด {img.shape}  แผงลูกบอล {panel.shape}  หน้าต่าง = {args.window}")

    dots = panel.copy()
    dist_all = np.zeros(panel.shape[:2], np.float32)     # distance transform รวมทุกสี (ไว้วาดภาพ)
    counts, details, all_values = {}, {}, []
    print(f"  {'สี':<8}{'นับได้':>7}{'เฉลย':>7}{'ต่าง':>6}   ค่ากลาง DT ที่ยอด (เกลี่ยแล้ว / ดิบ)")
    for name, cfg in COLORS.items():
        mask = color_mask(hsv, cfg["h"])
        dist, smooth, peaks = find_peaks(mask, args.window)
        dist_all = np.maximum(dist_all, smooth)
        for x, y, _, _ in peaks:
            cv2.circle(dots, (x, y), 9, (255, 255, 255), -1)
            cv2.circle(dots, (x, y), 6, cfg["bgr"], -1)
            cv2.circle(dots, (x, y), 9, (0, 0, 0), 1)
        vals = [p[2] for p in peaks]
        raw_vals = [p[3] for p in peaks]
        all_values += vals
        med = float(np.median(vals)) if vals else 0.0
        med_raw = float(np.median(raw_vals)) if raw_vals else 0.0
        counts[name] = len(peaks)
        details[name] = {
            "name_th": cfg["th"], "h_ranges": cfg["h"], "count": len(peaks), "truth": TRUTH[name],
            "diff": len(peaks) - TRUTH[name], "mask_pixels": int(cv2.countNonZero(mask)),
            "median_peak_dt": round(med, 2), "median_peak_dt_raw": round(med_raw, 2),
            "min_peak_dt": round(float(min(vals)), 2) if vals else 0.0,
            "max_peak_dt": round(float(max(vals)), 2) if vals else 0.0,
            "peaks_xy_dt": [[x, y, round(v, 1)] for x, y, v, _ in peaks],
        }
        print(f"  {name:<8}{len(peaks):>7}{TRUTH[name]:>7}{len(peaks) - TRUTH[name]:>+6}   {med:6.1f} / {med_raw:6.1f}")

    total, total_truth = int(sum(counts.values())), int(sum(TRUTH.values()))
    median_all = float(np.median(all_values)) if all_values else 0.0
    print(f"  {'รวม':<8}{total:>7}{total_truth:>7}{total - total_truth:>+6}   {median_all:6.1f}  (ค่ากลางของทุกยอด)")

    # ----- ภาพ distance transform คู่กับภาพจุด -----
    dist_u8 = cv2.normalize(dist_all, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    dist_vis = cv2.applyColorMap(dist_u8, cv2.COLORMAP_INFERNO)
    pair = np.hstack([dist_vis, dots])
    banner = np.zeros((40, pair.shape[1], 3), np.uint8)
    summary = "  ".join(f"{k}={v}" for k, v in counts.items())
    cv2.putText(banner, f"distance transform (sigma {SIGMA:g}) | peaks: window={args.window}  total={total}  {summary}",
                (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    out_img = RESULT_DIR / f"{tag}_peaks.jpg"
    cv2.imwrite(str(out_img), np.vstack([pair, banner]))

    out_json = RESULT_DIR / f"{tag}_counts.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"image": image_path.name, "panel_rows": PANEL_ROWS, "window": args.window,
                   "sigma": SIGMA, "min_peak": MIN_PEAK, "s_min": S_MIN, "v_min": V_MIN,
                   "counts": counts, "total": total, "truth": TRUTH, "truth_total": total_truth,
                   "median_peak_dt": round(median_all, 2), "details": details},
                  f, ensure_ascii=False, indent=2)
    print(f"บันทึก {out_img}\nบันทึก {out_json}")


if __name__ == "__main__":
    main()
