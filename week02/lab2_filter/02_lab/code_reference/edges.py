"""ขั้นที่ 4: หาขอบด้วย Sobel และ Laplacian บนภาพเทา

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/edges.py
"""
from pathlib import Path

import cv2
import numpy as np

# ---------- ที่อยู่ไฟล์ ----------
LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
ORIG_PATH = REPO_DIR / "images" / "Taj_Mahal.jpg"
NOISY_PATH = LAB_DIR / "data" / "taj_noisy_a.png"
OUT_DIR = LAB_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"อ่านภาพไม่ได้: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def label(img, text):
    """แปะชื่อไว้เหนือภาพ (ภาพเทา uint8)"""
    bar = np.zeros((34, img.shape[1]), dtype=np.uint8)
    cv2.putText(bar, text, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2, cv2.LINE_AA)
    return np.vstack([bar, img])


gray = read_gray(ORIG_PATH)
noisy = read_gray(NOISY_PATH)
blurred = cv2.GaussianBlur(noisy, (5, 5), 0)       # ลด noise ก่อนหาขอบ (sigma คำนวณจากขนาด 5 -> 1.1)
total = gray.size
print(f"ภาพเทา {ORIG_PATH.name}: ขนาด (สูง, กว้าง) = {gray.shape}  จำนวนพิกเซล = {total}")

# ---------- 1) Sobel แกน x: CV_8U เทียบกับ CV_64F ----------
THR_SOBEL = 50
sobel_8u = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)      # ค่าติดลบถูกตัดเป็น 0 ค่าเกิน 255 ถูกตัดเป็น 255
sobel_64f = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)    # เก็บเครื่องหมายและค่าเต็ม

n_8u = int((sobel_8u > THR_SOBEL).sum())                  # CV_8U ไม่มีค่าลบ ขนาด = ตัวค่าเอง
n_64f = int((np.abs(sobel_64f) > THR_SOBEL).sum())
n_64f_pos = int((sobel_64f > THR_SOBEL).sum())
n_64f_neg = int((sobel_64f < -THR_SOBEL).sum())

print()
print(f"Sobel แกน x (ksize=3) เกณฑ์ |ค่า| > {THR_SOBEL}")
print(f"CV_8U : ช่วงค่า {sobel_8u.min()} ถึง {sobel_8u.max()}   จำนวนพิกเซล = {n_8u} ({n_8u / total * 100:.2f}%)")
print(f"CV_64F: ช่วงค่า {sobel_64f.min():.0f} ถึง {sobel_64f.max():.0f}   จำนวนพิกเซล = {n_64f} ({n_64f / total * 100:.2f}%)")
print(f"CV_64F: ค่ามากกว่า +{THR_SOBEL} = {n_64f_pos} พิกเซล   ค่าน้อยกว่า -{THR_SOBEL} = {n_64f_neg} พิกเซล")
print(f"ขอบที่ CV_8U มองไม่เห็น = {n_64f - n_8u} พิกเซล ({(n_64f - n_8u) / max(n_64f, 1) * 100:.2f}% ของขอบทั้งหมด)")

# ---------- 2) + 3) ขนาด gradient และ Laplacian ของ 3 ภาพ ----------
THR_MAG = 100
images = {
    "original": gray,
    "noisy_a": noisy,
    "noisy_a + Gaussian 5x5": blurred,
}
magnitudes = {}
print()
print(f"{'ภาพ':<26}{'|gradient| > ' + str(THR_MAG):>18}{'% ของภาพ':>12}{'std ของ Laplacian':>20}")
for name, img in images.items():
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)                            # sqrt(gx^2 + gy^2)
    lap = cv2.Laplacian(img, cv2.CV_64F)                   # ksize=1 (kernel 3x3: กลาง -4 บนล่างซ้ายขวา 1)
    magnitudes[name] = mag
    n_edge = int((mag > THR_MAG).sum())
    print(f"{name:<26}{n_edge:>18}{n_edge / total * 100:>11.2f}%{lap.std():>20.4f}")

# ---------- 4) ภาพเทียบ ----------
abs_64f = np.clip(np.abs(sobel_64f), 0, 255).astype(np.uint8)       # ค่าสัมบูรณ์ ตัดที่ 255 เพื่อแสดงผล
depth_img = np.hstack([
    label(sobel_8u, f"Sobel x CV_8U   >{THR_SOBEL}: {n_8u} px"),
    label(abs_64f, f"|Sobel x| CV_64F   >{THR_SOBEL}: {n_64f} px"),
])
depth_path = OUT_DIR / "4_sobel_depth.jpg"
cv2.imwrite(str(depth_path), depth_img)

tiles = []
for name, mag in magnitudes.items():
    show = np.clip(mag, 0, 255).astype(np.uint8)                    # ใช้สเกลเดียวกันทั้ง 3 ภาพ (ตัดที่ 255)
    tiles.append(label(show, f"|grad| {name}   >{THR_MAG}: {int((mag > THR_MAG).sum())} px"))
edges_path = OUT_DIR / "4_edges.jpg"
cv2.imwrite(str(edges_path), np.hstack(tiles))

print()
print(f"บันทึก: {depth_path}")
print(f"บันทึก: {edges_path}")
