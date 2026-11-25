"""ขั้นที่ 1: สำรวจว่าภาพ balloon.jpg เก็บเป็นตัวเลขอย่างไร

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/inspect_image.py
"""
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # ไม่มีจอใน container จึงวาดลงไฟล์อย่างเดียว
import matplotlib.pyplot as plt
import numpy as np

# ---------- 1) ตำแหน่งไฟล์ ----------
LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab1_color/02_lab
REPO_DIR = LAB_DIR.parents[2]                      # รากของรีโป
IMAGE_PATH = REPO_DIR / "images" / "balloon.jpg"
RESULT_DIR = LAB_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

ROW, COL = 300, 560        # พิกเซลบนลูกโป่งหัวใจสีแดง
ADD_VALUE = 100            # ความสว่างที่บวกเพิ่ม


def main():
    # ---------- 2) อ่านภาพ ----------
    img = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR)   # ได้ลำดับช่องสี B, G, R
    if img is None:
        raise FileNotFoundError(f"อ่านภาพไม่ได้: {IMAGE_PATH}")

    # ---------- 3) พิมพ์ขนาด ชนิดข้อมูล และค่าพิกเซล ----------
    h, w, c = img.shape
    print(f"ไฟล์ภาพ        : {IMAGE_PATH}")
    print(f"shape          : {img.shape}  (สูง {h} แถว, กว้าง {w} คอลัมน์, {c} ช่องสี)")
    print(f"dtype          : {img.dtype}  (ค่าต่ำสุด {img.min()}, ค่าสูงสุด {img.max()})")
    print(f"จำนวนค่าทั้งหมด : {img.size:,}  (= {h} x {w} x {c})")

    b, g, r = (int(v) for v in img[ROW, COL])
    print(f"พิกเซล [แถว {ROW}, คอลัมน์ {COL}] = {img[ROW, COL].tolist()}")
    print(f"  ตัวที่ 1 = B (น้ำเงิน) = {b}")
    print(f"  ตัวที่ 2 = G (เขียว)   = {g}")
    print(f"  ตัวที่ 3 = R (แดง)     = {r}")

    # ---------- 4) ภาพเทียบช่องสี ----------
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # สลับเป็น RGB ให้ matplotlib แสดงสีถูก
    ch_b, ch_g, ch_r = cv2.split(img)

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.2))
    panels = [
        (rgb, "Correct colors (BGR -> RGB)", None),
        (img, "No channel swap (BGR shown as RGB)", None),
        (ch_b, "B channel", "gray"),
        (ch_g, "G channel", "gray"),
        (ch_r, "R channel", "gray"),
    ]
    for ax, (image, title, cmap) in zip(axes, panels):
        ax.imshow(image, cmap=cmap, vmin=0, vmax=255)
        ax.plot(COL, ROW, marker="+", color="white", markersize=12, markeredgewidth=2)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    out_channels = RESULT_DIR / "1_channels.jpg"
    fig.savefig(str(out_channels), dpi=120)
    plt.close(fig)
    print(f"บันทึก {out_channels}")

    # ---------- 5) เพิ่มความสว่าง 100 ด้วย 2 วิธี ----------
    bright_numpy = img + np.uint8(ADD_VALUE)                 # uint8 ล้นแล้ววนกลับ (mod 256)
    bright_cv2 = cv2.add(img, np.full_like(img, ADD_VALUE))  # อิ่มตัวที่ 255 (saturate)

    # นับจำนวนค่า (ทุกช่องสี) ที่ผลบวกจริงเกิน 255 — ต้องขยายชนิดข้อมูลก่อนบวก
    true_sum = img.astype(np.int32) + ADD_VALUE
    overflow_mask = true_sum > 255
    n_overflow = int(overflow_mask.sum())
    print(f"ค่าที่ผลบวก +{ADD_VALUE} เกิน 255 : {n_overflow:,} จาก {img.size:,} ค่า "
          f"({100.0 * n_overflow / img.size:.2f}%)")
    n_diff = int((bright_numpy != bright_cv2).sum())
    print(f"ค่าที่ NumPy กับ cv2.add ให้ผลต่างกัน : {n_diff:,}")
    print(f"พิกเซล [{ROW}, {COL}] เดิม      : {img[ROW, COL].tolist()}")
    print(f"พิกเซล [{ROW}, {COL}] NumPy +   : {bright_numpy[ROW, COL].tolist()}")
    print(f"พิกเซล [{ROW}, {COL}] cv2.add   : {bright_cv2[ROW, COL].tolist()}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    panels = [
        (img, "Original"),
        (bright_numpy, f"NumPy: img + {ADD_VALUE} (wraps around)"),
        (bright_cv2, f"cv2.add(img, {ADD_VALUE}) (saturates at 255)"),
    ]
    for ax, (image, title) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"Values whose sum exceeds 255: {n_overflow:,} of {img.size:,}")
    fig.tight_layout()
    out_bright = RESULT_DIR / "1_brightness.jpg"
    fig.savefig(str(out_bright), dpi=120)
    plt.close(fig)
    print(f"บันทึก {out_bright}")


if __name__ == "__main__":
    main()
