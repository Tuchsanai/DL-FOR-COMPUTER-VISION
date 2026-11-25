"""ขั้นที่ 3: นับลูกบอลแยกตามสีในแผงลูกบอล (800 แถวบนของภาพ) ด้วยช่วง Hue ตายตัว + erosion

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/count_balls.py game0.jpg --kernel 25
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------- 1) ค่าที่กำหนด ----------
LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab1_color/02_lab
REPO_DIR = LAB_DIR.parents[2]
RESULT_DIR = LAB_DIR / "results"

PANEL_ROWS = 800      # แผงลูกบอล = 800 แถวบนของภาพ
S_MIN = 90
V_MIN = 90

# ช่วง Hue (หน่วย OpenCV 0-179) ของแต่ละสี และสี BGR ที่ใช้วาด
COLORS = {
    "red": {"th": "แดง", "h": [(0, 7), (172, 179)], "bgr": (0, 0, 255)},
    "yellow": {"th": "เหลือง", "h": [(18, 33)], "bgr": (0, 220, 255)},
    "green": {"th": "เขียว", "h": [(45, 75)], "bgr": (0, 200, 0)},
    "cyan": {"th": "ฟ้า", "h": [(85, 100)], "bgr": (255, 220, 0)},
    "blue": {"th": "น้ำเงิน", "h": [(103, 118)], "bgr": (255, 0, 0)},
    "purple": {"th": "ม่วง", "h": [(140, 165)], "bgr": (255, 0, 200)},
}


# ---------- 2) รับค่าตอนสั่งรัน ----------
def parse_args():
    p = argparse.ArgumentParser(description="นับลูกบอลแยกตามสีด้วยช่วง Hue + erosion + connected components")
    p.add_argument("image", nargs="?", default="game0.jpg",
                   help="ชื่อไฟล์ภาพ (หาใน images/ ของรีโป แล้วใน data/) หรือ path เต็ม")
    p.add_argument("-k", "--kernel", type=int, default=25,
                   help="ขนาด kernel วงรีของ erosion เป็นพิกเซล (ค่าเริ่มต้น 25)")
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


# ---------- 4) กราฟ histogram ของ Hue ----------
def plot_hue_histogram(hsv, out_path, title):
    valid = cv2.inRange(hsv, (0, S_MIN, V_MIN), (179, 255, 255))   # S และ V ไม่ต่ำกว่า 90
    hist = cv2.calcHist([hsv], [0], valid, [180], [0, 180]).ravel()
    bar_colors = [
        cv2.cvtColor(np.uint8([[[h, 255, 255]]]), cv2.COLOR_HSV2RGB)[0, 0] / 255.0 for h in range(180)
    ]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(np.arange(180), hist, width=1.0, color=bar_colors)
    top = max(float(hist.max()), 1.0)
    for name, cfg in COLORS.items():
        rgb = tuple(c / 255.0 for c in cfg["bgr"][::-1])
        for h_lo, h_hi in cfg["h"]:
            ax.axvspan(h_lo - 0.5, h_hi + 0.5, color=rgb, alpha=0.12)       # แถบช่วง Hue
            ax.axvline(h_lo - 0.5, color="black", linestyle="--", linewidth=0.8)
            ax.axvline(h_hi + 0.5, color="black", linestyle="--", linewidth=0.8)
            ax.text((h_lo + h_hi) / 2.0, top * 1.03, name, ha="center", va="bottom", fontsize=9)
    ax.set_xlim(-0.5, 179.5)
    ax.set_ylim(0, top * 1.12)
    ax.set_xlabel("Hue (OpenCV 0-179)")
    ax.set_ylabel("pixel count")
    ax.set_title(f"{title}: Hue histogram of ball panel (S >= {S_MIN}, V >= {V_MIN})")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=120)
    plt.close(fig)
    return hist


def main():
    args = parse_args()
    if args.kernel < 1:
        raise SystemExit("ขนาด kernel ต้องเป็นจำนวนเต็มบวก")
    image_path = find_image(args.image)
    stem = image_path.stem
    tag = f"3_{stem}_k{args.kernel}"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"อ่านภาพไม่ได้: {image_path}")
    panel = img[:PANEL_ROWS]                           # 800 แถวบน = แผงลูกบอล
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    print(f"ภาพ {image_path.name}: ขนาด {img.shape}  แผงลูกบอล {panel.shape}  kernel = {args.kernel}")

    # ----- กราฟ Hue -----
    out_hue = RESULT_DIR / f"{tag}_hue.png"
    plot_hue_histogram(hsv, out_hue, image_path.name)

    # ----- mask -> erosion -> connected components -----
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.kernel, args.kernel))
    dots = panel.copy()
    counts, details = {}, {}
    for name, cfg in COLORS.items():
        mask = color_mask(hsv, cfg["h"])
        eroded = cv2.erode(mask, kernel)
        n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(eroded, connectivity=8)
        n_before = cv2.connectedComponents(mask, connectivity=8)[0] - 1   # จำนวนก้อนก่อน erosion
        centers = []
        for i in range(1, n_labels):                                       # ป้าย 0 คือพื้นหลัง
            cx, cy = centroids[i]
            centers.append([round(float(cx), 1), round(float(cy), 1)])
            center = (int(round(cx)), int(round(cy)))
            cv2.circle(dots, center, 9, (255, 255, 255), -1)               # ขอบขาวให้เห็นชัด
            cv2.circle(dots, center, 6, cfg["bgr"], -1)
            cv2.circle(dots, center, 9, (0, 0, 0), 1)
        counts[name] = n_labels - 1
        details[name] = {
            "name_th": cfg["th"], "h_ranges": cfg["h"], "count": n_labels - 1,
            "mask_pixels": int(cv2.countNonZero(mask)),
            "eroded_pixels": int(cv2.countNonZero(eroded)),
            "components_before_erosion": int(n_before),
            "centers_xy": centers,
        }
        print(f"  {name:<7} ({cfg['th']}): mask {details[name]['mask_pixels']:>7} px  "
              f"ก้อนก่อน erosion {n_before:>3}  นับได้หลัง erosion {n_labels - 1:>3}")

    total = int(sum(counts.values()))
    print(f"  รวมทุกสี: {total} ลูก")

    summary = "  ".join(f"{k}={v}" for k, v in counts.items())
    # แถบข้อความสรุปต่อไว้ใต้ภาพ (ไม่เขียนทับลูกบอล)
    banner = np.zeros((40, dots.shape[1], 3), np.uint8)
    cv2.putText(banner, f"k={args.kernel}  total={total}  {summary}", (10, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    out_dots = RESULT_DIR / f"{tag}_dots.jpg"
    cv2.imwrite(str(out_dots), np.vstack([dots, banner]))

    out_json = RESULT_DIR / f"{tag}_counts.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"image": image_path.name, "panel_rows": PANEL_ROWS, "kernel": args.kernel,
                   "kernel_shape": "ellipse", "s_min": S_MIN, "v_min": V_MIN,
                   "counts": counts, "total": total, "details": details},
                  f, ensure_ascii=False, indent=2)
    print(f"บันทึก {out_hue}\nบันทึก {out_dots}\nบันทึก {out_json}")


if __name__ == "__main__":
    main()
