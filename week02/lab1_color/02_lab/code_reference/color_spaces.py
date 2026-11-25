"""ขั้นที่ 2: วัดสีของลูกโป่งใน BGR / HSV / Lab แล้วแยกสีด้วยช่วง HSV ตายตัว

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/color_spaces.py
"""
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------- 1) ตำแหน่งไฟล์และค่าที่กำหนด ----------
LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab1_color/02_lab
REPO_DIR = LAB_DIR.parents[2]
IMAGE_PATH = REPO_DIR / "images" / "balloon.jpg"
REF_PATH = LAB_DIR / "data" / "balloon_ref.png"
RESULT_DIR = LAB_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

PATCH = 7  # ขนาดแพตช์ 7x7

# จุดวัดสี (แถว, คอลัมน์)
POINTS = {
    "wall": ("ผนัง", (60, 100)),
    "wall_shadow": ("เงาบนผนัง", (260, 110)),
    "purple": ("ม่วง", (400, 100)),
    "orange_left": ("ส้มซ้าย", (250, 200)),
    "yellow_green": ("เหลืองอมเขียว", (180, 380)),
    "cyan": ("ฟ้า", (400, 370)),
    "red_round": ("แดงกลม", (270, 480)),
    "red_heart": ("หัวใจแดง", (300, 620)),
    "orange_right": ("ส้มขวา", (270, 730)),
}

# คู่สีที่นำมาเทียบ
PAIRS = [
    ("cyan", "wall"),
    ("red_heart", "red_round"),
    ("orange_left", "yellow_green"),
    ("purple", "wall_shadow"),
    ("red_heart", "cyan"),
]

# ช่วง HSV ตายตัว: ชื่อ -> (ช่วง H หลายช่วงได้, S ต่ำสุด, ป้ายเฉลยที่นับเป็นสีนี้)
V_MIN = 100
RANGES = {
    "red_single": {"th": "แดง (H 0-10 ช่วงเดียว)", "h": [(0, 10)], "s_min": 100, "labels": [3, 5]},
    "red_double": {"th": "แดง (H 0-10 + 170-179)", "h": [(0, 10), (170, 179)], "s_min": 100, "labels": [3, 5]},
    "orange": {"th": "ส้ม (H 15-30)", "h": [(15, 30)], "s_min": 40, "labels": [1, 2]},
    "yellow_green": {"th": "เหลืองอมเขียว (H 31-45)", "h": [(31, 45)], "s_min": 40, "labels": [4]},
    "cyan": {"th": "ฟ้า (H 85-95)", "h": [(85, 95)], "s_min": 90, "labels": [7]},
    "purple": {"th": "ม่วง (H 110-140)", "h": [(110, 140)], "s_min": 30, "labels": [6]},
}


# ---------- 2) ค่าเฉลี่ยของแพตช์ใน 3 ปริภูมิสี ----------
def patch_stats(img, row, col, size=PATCH):
    """เฉลี่ย BGR ของแพตช์ size x size รอบ (row, col) แล้วแปลงค่าเฉลี่ยนั้นเป็น HSV และ Lab"""
    half = size // 2
    patch = img[row - half:row + half + 1, col - half:col + half + 1].astype(np.float32)
    mean_bgr = patch.reshape(-1, 3).mean(axis=0)                 # B, G, R ช่วง 0-255
    one = (mean_bgr / 255.0).reshape(1, 1, 3).astype(np.float32)  # ภาพ 1x1 แบบ float 0-1
    h, s, v = cv2.cvtColor(one, cv2.COLOR_BGR2HSV)[0, 0]          # H 0-360, S 0-1, V 0-1
    hsv = np.array([h / 2.0, s * 255.0, v * 255.0])               # แปลงเป็นหน่วย OpenCV 8 บิต
    lab = cv2.cvtColor(one, cv2.COLOR_BGR2Lab)[0, 0]              # L 0-100, a/b ประมาณ -127..127
    return {
        "bgr": [round(float(x), 1) for x in mean_bgr],
        "hsv": [round(float(x), 1) for x in hsv],
        "lab": [round(float(x), 1) for x in lab],
    }


# ---------- 3) เทียบสีเป็นคู่ ----------
def hue_diff(h1, h2):
    """ผลต่างของ Hue บนวงกลม (หน่วย OpenCV: รอบวง = 180)"""
    d = abs(h1 - h2) % 180.0
    return min(d, 180.0 - d)


def delta_e(lab1, lab2):
    """ΔE แบบ CIE76 = ระยะ Euclidean ใน Lab"""
    return float(np.linalg.norm(np.array(lab1) - np.array(lab2)))


# ---------- 4) mask และ IoU ----------
def make_mask(hsv_img, h_ranges, s_min, v_min=V_MIN):
    mask = np.zeros(hsv_img.shape[:2], np.uint8)
    for h_lo, h_hi in h_ranges:
        part = cv2.inRange(hsv_img, (h_lo, s_min, v_min), (h_hi, 255, 255))
        mask = cv2.bitwise_or(mask, part)
    return mask


def iou(mask, truth):
    a, b = mask > 0, truth > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def main():
    img = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"อ่านภาพไม่ได้: {IMAGE_PATH}")
    ref = cv2.imread(str(REF_PATH), cv2.IMREAD_UNCHANGED)
    if ref is None:
        raise FileNotFoundError(f"อ่านเฉลยไม่ได้: {REF_PATH}")
    if ref.ndim == 3:                       # เผื่อไฟล์เฉลยถูกเก็บเป็น 3 ช่อง
        ref = ref[:, :, 0]
    if ref.shape != img.shape[:2]:
        raise ValueError(f"ขนาดเฉลย {ref.shape} ไม่เท่ากับภาพ {img.shape[:2]}")
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)   # H 0-179, S 0-255, V 0-255

    # ----- 2) ตารางสีของแต่ละจุด -----
    patches = {}
    print(f"ค่าเฉลี่ยแพตช์ {PATCH}x{PATCH}  (HSV หน่วย OpenCV: H 0-179, S/V 0-255 · Lab: L 0-100)")
    print(f"{'จุด':<16}{'(แถว,คอลัมน์)':<16}{'B':>6}{'G':>7}{'R':>7} |{'H':>7}{'S':>7}{'V':>7} |{'L':>7}{'a':>7}{'b':>7}")
    for key, (thai, (row, col)) in POINTS.items():
        st = patch_stats(img, row, col)
        patches[key] = {"name_th": thai, "row": row, "col": col, **st,
                        "ref_label": int(ref[row, col])}
        b, g, r = st["bgr"]
        h, s, v = st["hsv"]
        L, a, bb = st["lab"]
        print(f"{key:<16}{str((row, col)):<16}{b:6.1f}{g:7.1f}{r:7.1f} |{h:7.1f}{s:7.1f}{v:7.1f} |{L:7.1f}{a:7.1f}{bb:7.1f}")

    # ----- 3) เทียบคู่ -----
    pairs = []
    print("\nเทียบสีเป็นคู่  (ΔHue หน่วย OpenCV สูงสุด 90 · ΔE = ระยะ Euclidean ใน Lab)")
    for k1, k2 in PAIRS:
        dh = hue_diff(patches[k1]["hsv"][0], patches[k2]["hsv"][0])
        de = delta_e(patches[k1]["lab"], patches[k2]["lab"])
        pairs.append({"a": k1, "b": k2, "a_th": patches[k1]["name_th"], "b_th": patches[k2]["name_th"],
                      "hue_diff": round(dh, 1), "hue_diff_deg": round(dh * 2, 1), "delta_e": round(de, 1)})
        print(f"  {k1:>12} vs {k2:<13} ΔHue = {dh:5.1f} ({dh * 2:5.1f} องศา)   ΔE = {de:6.1f}")

    # ----- 3) กราฟ histogram -----
    h_ch, s_ch = hsv_img[:, :, 0], hsv_img[:, :, 1]
    sat_mask = (s_ch >= 40).astype(np.uint8) * 255
    hue_hist = cv2.calcHist([hsv_img], [0], sat_mask, [180], [0, 180]).ravel()
    hs_hist = cv2.calcHist([hsv_img], [0, 1], None, [180, 256], [0, 180, 0, 256])  # แกน 0 = H, แกน 1 = S

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    bar_colors = [
        cv2.cvtColor(np.uint8([[[h, 255, 255]]]), cv2.COLOR_HSV2RGB)[0, 0] / 255.0 for h in range(180)
    ]
    axes[0].bar(np.arange(180), hue_hist, width=1.0, color=bar_colors)
    axes[0].set_title("Hue histogram (pixels with S >= 40)")
    axes[0].set_xlabel("Hue (OpenCV 0-179)")
    axes[0].set_ylabel("pixel count")
    axes[0].set_xlim(0, 180)
    im = axes[1].imshow(np.log1p(hs_hist.T), origin="lower", aspect="auto",
                        extent=[0, 180, 0, 256], cmap="viridis")
    axes[1].set_title("2D histogram: Hue vs Saturation (log scale)")
    axes[1].set_xlabel("Hue (OpenCV 0-179)")
    axes[1].set_ylabel("Saturation (0-255)")
    fig.colorbar(im, ax=axes[1], label="log(1 + count)")
    fig.tight_layout()
    out_hist = RESULT_DIR / "2_histograms.png"
    fig.savefig(str(out_hist), dpi=120)
    plt.close(fig)
    print(f"\nบันทึก {out_hist}")

    # ----- 4) mask ด้วยช่วง HSV ตายตัว + IoU -----
    masks_out = {}
    mask_images = {}
    print(f"\nIoU ของ mask จาก cv2.inRange เทียบเฉลย (V >= {V_MIN} ทุกสี)")
    for key, cfg in RANGES.items():
        mask = make_mask(hsv_img, cfg["h"], cfg["s_min"])
        truth = np.isin(ref, cfg["labels"])
        score = iou(mask, truth)
        mask_images[key] = (mask, truth)
        masks_out[key] = {
            "name_th": cfg["th"], "h_ranges": cfg["h"], "s_min": cfg["s_min"], "v_min": V_MIN,
            "ref_labels": cfg["labels"], "mask_pixels": int((mask > 0).sum()),
            "ref_pixels": int(truth.sum()), "iou": round(score, 4),
        }
        print(f"  {key:<13} H {str(cfg['h']):<24} S>={cfg['s_min']:<4} "
              f"mask {int((mask > 0).sum()):>7} px  เฉลย {int(truth.sum()):>7} px  IoU = {score:.3f}")

    fig, axes = plt.subplots(2, 4, figsize=(20, 7.5))
    axes = axes.ravel()
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("balloon.jpg")
    axes[1].imshow(ref, cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
    axes[1].set_title("reference labels 0-7")
    for ax, (key, (mask, truth)) in zip(axes[2:], mask_images.items()):
        ax.imshow(mask, cmap="gray", vmin=0, vmax=255)
        ax.contour(truth.astype(np.uint8), levels=[0.5], colors="red", linewidths=1)  # ขอบเฉลย
        cfg = RANGES[key]
        ax.set_title(f"{key}: H {cfg['h']} S>={cfg['s_min']}\nIoU = {masks_out[key]['iou']:.3f}")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Fixed HSV ranges with cv2.inRange (white = mask, red line = reference outline)")
    fig.tight_layout()
    out_masks = RESULT_DIR / "2_masks.jpg"
    fig.savefig(str(out_masks), dpi=110)
    plt.close(fig)
    print(f"บันทึก {out_masks}")

    out_json = RESULT_DIR / "2_colors.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"image": "images/balloon.jpg", "patch_size": PATCH,
                   "units": {"hsv": "OpenCV H 0-179, S 0-255, V 0-255", "lab": "L 0-100, a/b signed",
                             "hue_diff": "OpenCV hue units on a circle (max 90)"},
                   "patches": patches, "pairs": pairs, "masks": masks_out},
                  f, ensure_ascii=False, indent=2)
    print(f"บันทึก {out_json}")


if __name__ == "__main__":
    main()
