"""ขั้นที่ 2: วิเคราะห์ว่าภาพ taj_noisy_a.png / taj_noisy_b.png มี noise แบบไหน

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/noise_inspect.py
"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                    # วาดกราฟลงไฟล์ ไม่ต้องมีหน้าจอ
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity

# ---------- ที่อยู่ไฟล์ ----------
LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
ORIG_PATH = REPO_DIR / "images" / "Taj_Mahal.jpg"
NOISY_PATHS = {
    "a": LAB_DIR / "data" / "taj_noisy_a.png",
    "b": LAB_DIR / "data" / "taj_noisy_b.png",
}
OUT_DIR = LAB_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_color(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)   # BGR uint8
    if img is None:
        raise FileNotFoundError(f"อ่านภาพไม่ได้: {path}")
    return img


orig = read_color(ORIG_PATH)
noisy = {name: read_color(p) for name, p in NOISY_PATHS.items()}
for name, img in noisy.items():
    if img.shape != orig.shape:
        raise ValueError(f"ภาพ {name} ขนาด {img.shape} ไม่เท่าภาพต้นฉบับ {orig.shape}")
print(f"ภาพต้นฉบับ {ORIG_PATH.name}: ขนาด (สูง, กว้าง, ช่องสี) = {orig.shape}")


def frac_all_channels(img, value):
    """สัดส่วนพิกเซลที่ทั้ง 3 ช่องสีมีค่าเท่ากับ value"""
    return float(np.all(img == value, axis=2).mean())


print(f"ภาพต้นฉบับ: พิกเซลที่ 3 ช่องเป็น 0 = {frac_all_channels(orig, 0) * 100:.4f}%   "
      f"3 ช่องเป็น 255 = {frac_all_channels(orig, 255) * 100:.4f}%")

# ---------- 1) ผลต่าง (จำนวนเต็มติดลบได้) + 2) สถิติ + 3) PSNR / SSIM ----------
diffs = {}
for name, img in noisy.items():
    diff = img.astype(np.int16) - orig.astype(np.int16)      # ช่วง -255..255
    diffs[name] = diff

    std = diff.std()
    same_pixel = float(np.all(diff == 0, axis=2).mean())      # พิกเซลที่ทั้ง 3 ช่องไม่เปลี่ยน
    same_value = float((diff == 0).mean())                    # นับทีละค่า (พิกเซล x ช่องสี)
    black = frac_all_channels(img, 0)
    white = frac_all_channels(img, 255)

    psnr = cv2.PSNR(orig, img)                                # 8 บิต ค่าสูงสุด 255
    ssim = structural_similarity(orig, img, channel_axis=2, data_range=255)

    print()
    print(f"=== ภาพ {name}: {NOISY_PATHS[name].name} ===")
    print(f"ผลต่าง: mean = {diff.mean():.4f}  std = {std:.4f}  min = {diff.min()}  max = {diff.max()}")
    print(f"สัดส่วนพิกเซลที่ค่าไม่เปลี่ยนเลย (ทั้ง 3 ช่อง) = {same_pixel * 100:.4f}%")
    print(f"สัดส่วนค่าที่ไม่เปลี่ยน (นับแยกทีละช่องสี)     = {same_value * 100:.4f}%")
    print(f"สัดส่วนพิกเซลที่ทั้ง 3 ช่องเป็น 0   = {black * 100:.4f}%")
    print(f"สัดส่วนพิกเซลที่ทั้ง 3 ช่องเป็น 255 = {white * 100:.4f}%")
    print(f"รวม 0 หรือ 255                      = {(black + white) * 100:.4f}%")
    print(f"PSNR = {psnr:.4f} dB   SSIM (ภาพสี) = {ssim:.4f}")

# ---------- กราฟ histogram ของผลต่าง ----------
bins = np.arange(-255.5, 256.5, 1.0)                          # 1 ช่องต่อ 1 ค่าจำนวนเต็ม
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for row, (name, diff) in enumerate(diffs.items()):
    values = diff.ravel()
    for col, use_log in enumerate((False, True)):
        ax = axes[row, col]
        ax.hist(values, bins=bins, color="tab:blue" if name == "a" else "tab:red")
        if use_log:
            ax.set_yscale("log")
        ax.set_xlim(-260, 260)
        ax.set_title(f"taj_noisy_{name} - original   std={values.std():.2f}"
                     f"   ({'log' if use_log else 'linear'} y)")
        ax.set_xlabel("difference (noisy - original)")
        ax.set_ylabel("count")
        ax.grid(alpha=0.3)
fig.tight_layout()
hist_path = OUT_DIR / "2_noise_hist.png"
fig.savefig(hist_path, dpi=120)
plt.close(fig)
print()
print(f"บันทึกกราฟ histogram: {hist_path}")

# ---------- 4) ภาพซูม 100x100 เริ่มที่แถว 300 คอลัมน์ 350 ----------
R0, C0, SIZE, SCALE = 300, 350, 100, 4


def zoom_tile(img, text):
    crop = img[R0:R0 + SIZE, C0:C0 + SIZE]
    big = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
    bar = np.zeros((32, big.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, text, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, big])


gap = np.full((32 + SIZE * SCALE, 8, 3), 255, dtype=np.uint8)
zoom = np.hstack([
    zoom_tile(orig, "original"), gap,
    zoom_tile(noisy["a"], "taj_noisy_a"), gap,
    zoom_tile(noisy["b"], "taj_noisy_b"),
])
zoom_path = OUT_DIR / "2_noise_zoom.jpg"
cv2.imwrite(str(zoom_path), zoom, [cv2.IMWRITE_JPEG_QUALITY, 95])
print(f"บันทึกภาพซูม: {zoom_path}  ขนาด {zoom.shape[1]}x{zoom.shape[0]}")
