"""ขั้นที่ 1: กรองภาพด้วย kernel 3x3 จำนวน 5 แบบ ด้วย cv2.filter2D

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/kernels.py
"""
from pathlib import Path

import cv2
import numpy as np

# ---------- ที่อยู่ไฟล์ ----------
LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
IMG_PATH = REPO_DIR / "images" / "Taj_Mahal.jpg"
OUT_DIR = LAB_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 1) อ่านภาพแล้วแปลงเป็นภาพเทา ----------
bgr = cv2.imread(str(IMG_PATH))
if bgr is None:
    raise FileNotFoundError(f"อ่านภาพไม่ได้: {IMG_PATH}")
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
print(f"ภาพ: {IMG_PATH.name}  ขนาดภาพเทา (สูง, กว้าง) = {gray.shape}  dtype = {gray.dtype}")

# ---------- kernel 3x3 ทั้ง 5 แบบ ----------
kernels = {
    "identity": np.array([[0, 0, 0],
                          [0, 1, 0],
                          [0, 0, 0]], dtype=np.float64),
    "box": np.ones((3, 3), dtype=np.float64) / 9.0,
    "sharpen": np.array([[0, -1, 0],
                         [-1, 5, -1],
                         [0, -1, 0]], dtype=np.float64),
    "edge": np.array([[-1, -1, -1],
                      [-1, 8, -1],
                      [-1, -1, -1]], dtype=np.float64),
    "sobel_x": np.array([[-1, 0, 1],
                         [-2, 0, 2],
                         [-1, 0, 1]], dtype=np.float64),
}

# ---------- 2) กรองภาพ ให้ผลเป็นทศนิยม (CV_64F) ----------
results = {}
print()
print(f"{'kernel':<10}{'sum(kernel)':>12}{'mean':>12}{'min':>12}{'max':>12}")
for name, k in kernels.items():
    out = cv2.filter2D(gray, cv2.CV_64F, k)        # ddepth=CV_64F: ไม่ตัดค่าติดลบ/เกิน 255
    results[name] = out
    print(f"{name:<10}{k.sum():>12.4f}{out.mean():>12.4f}{out.min():>12.2f}{out.max():>12.2f}")
print(f"(ภาพเทาเดิม: mean = {gray.mean():.4f}  min = {gray.min()}  max = {gray.max()})")

# ---------- 3) แพตช์ 5x5 และค่าหลังกรองที่พิกเซลกลาง ----------
r0, c0 = 300, 400
patch = gray[r0:r0 + 5, c0:c0 + 5]
print()
print(f"แพตช์ 5x5 ของภาพเทา แถว {r0}-{r0 + 4} คอลัมน์ {c0}-{c0 + 4}:")
print(patch)
rc, cc = r0 + 2, c0 + 2                            # พิกเซลกลาง (302, 402)
print(f"ค่าภาพเทาที่ (แถว {rc}, คอลัมน์ {cc}) = {gray[rc, cc]}")
for name in ("box", "sharpen"):
    print(f"ค่าหลังกรองแบบ {name:<8} ที่ (แถว {rc}, คอลัมน์ {cc}) = {results[name][rc, cc]:.4f}")

# ---------- 4) ภาพเทียบ ----------
def to_show(name, out):
    """แปลงผลทศนิยมเป็นภาพ uint8 สำหรับแสดงผล"""
    if name in ("edge", "sobel_x"):
        # ผลมีทั้งบวกและลบ: ให้ 0 เป็นสีเทากลาง (128) ลบ = มืด บวก = สว่าง
        return np.clip(out / 4.0 + 128.0, 0, 255).astype(np.uint8)
    # identity / box / sharpen: อยู่ในช่วงภาพปกติ ตัดค่าที่เกิน 0..255 เฉพาะตอนแสดงผล
    return np.clip(out, 0, 255).astype(np.uint8)


def label(img, text):
    """แปะชื่อไว้มุมซ้ายบนของภาพ"""
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


tiles = [label(gray, "original (gray)")]
for name, out in results.items():
    note = " (x1/4 + 128)" if name in ("edge", "sobel_x") else ""
    tiles.append(label(to_show(name, out), f"{name}  sum={kernels[name].sum():.0f}{note}"))

grid = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])   # ตาราง 2 แถว x 3 คอลัมน์
out_path = OUT_DIR / "1_kernels.jpg"
cv2.imwrite(str(out_path), grid)
print()
print(f"บันทึกภาพเทียบ: {out_path}  ขนาด {grid.shape[1]}x{grid.shape[0]}")
