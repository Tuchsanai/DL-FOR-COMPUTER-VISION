"""ขั้นที่ 8: ดูสเปกตรัมความถี่ของภาพต้นฉบับ ภาพที่มี noise และภาพเบลอ

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/spectrum.py
"""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity

# ---------- ที่อยู่ไฟล์ ----------
LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
PATHS = {
    "original": REPO_DIR / "images" / "Taj_Mahal.jpg",
    "noisy_a": LAB_DIR / "data" / "taj_noisy_a.png",
    "blur": LAB_DIR / "data" / "taj_blur.png",
}
OUT_DIR = LAB_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [0.10, 0.25]                          # รอบต่อพิกเซล
BANDS = [(0.02, 0.04), (0.05, 0.07), (0.10, 0.12), (0.15, 0.17), (0.20, 0.22), (0.30, 0.32)]
SIGMA_THEORY = 2.0
CUTOFFS = [0.05, 0.10, 0.25]


def read_color(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)   # BGR uint8
    if img is None:
        raise FileNotFoundError(f"อ่านภาพไม่ได้: {path}")
    return img


def radial_frequency(h, w):
    """ความถี่เชิงรัศมีของทุกช่องของ DFT (รอบต่อพิกเซล) จัดเรียงแบบเดียวกับ np.fft.fft2"""
    fy = np.fft.fftfreq(h)[:, None]                 # -0.5 .. 0.5 รอบต่อพิกเซล ตามแนวตั้ง
    fx = np.fft.fftfreq(w)[None, :]                 # ตามแนวนอน
    return np.sqrt(fx ** 2 + fy ** 2)


def power_spectrum(gray):
    """ภาพเทา -> ลบค่าเฉลี่ย -> คูณ Hann window -> DFT 2 มิติ -> พลังงาน |F|^2"""
    g = gray.astype(np.float64)
    g = g - g.mean()                                # เอาองค์ประกอบ DC ออก
    h, w = g.shape
    window = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    F = np.fft.fft2(g * window)
    return np.abs(F) ** 2


def lowpass_color(img, radius, cutoff):
    """ตัดทุกความถี่ที่สูงกว่า cutoff ทิ้ง ทีละช่องสี (ไม่คูณ window)"""
    mask = radius <= cutoff
    out = np.empty_like(img)
    for c in range(3):
        F = np.fft.fft2(img[:, :, c].astype(np.float64))
        back = np.fft.ifft2(F * mask).real
        out[:, :, c] = np.clip(np.rint(back), 0, 255).astype(np.uint8)
    return out


def metrics(reference, img):
    psnr = cv2.PSNR(reference, img)
    ssim = structural_similarity(reference, img, channel_axis=2, data_range=255)
    return float(psnr), float(ssim)


def label(img, text):
    bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, text, (4, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


# ---------- 1) สเปกตรัมพลังงานของ 3 ภาพ ----------
color = {name: read_color(p) for name, p in PATHS.items()}
for name, img in color.items():
    if img.shape != color["original"].shape:
        raise ValueError(f"ภาพ {name} ขนาด {img.shape} ไม่เท่าภาพต้นฉบับ {color['original'].shape}")
gray = {name: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for name, img in color.items()}
H, W = gray["original"].shape
radius = radial_frequency(H, W)
power = {name: power_spectrum(g) for name, g in gray.items()}
print(f"ขนาดภาพ (สูง, กว้าง) = ({H}, {W})   ความถี่สูงสุดตามแกน = 0.5 รอบต่อพิกเซล")

# ---------- 2) สัดส่วนพลังงานเหนือความถี่ที่กำหนด ----------
result = {"image_shape": [H, W], "energy_fraction_above": {}, "blur_attenuation": [], "lowpass": [], "blur_image": {}}
print()
print(f"{'ภาพ':<12}" + "".join(f"{'พลังงานเหนือ ' + format(t, '.2f'):>22}" for t in THRESHOLDS))
for name, P in power.items():
    total = P.sum()
    fracs = {f"{t:.2f}": float(P[radius > t].sum() / total) for t in THRESHOLDS}
    result["energy_fraction_above"][name] = {k: round(v, 6) for k, v in fracs.items()}
    print(f"{name:<12}" + "".join(f"{v * 100:>21.4f}%" for v in fracs.values()))

# ---------- 3) blur ลดขนาดสเปกตรัมลงเท่าไร เทียบกับทฤษฎี ----------
print()
print(f"{'ช่วงความถี่':<14}{'กลางช่วง':>10}{'วัดได้':>12}{'ทฤษฎี (sigma=2)':>18}{'วัดได้/ทฤษฎี':>14}")
for lo, hi in BANDS:
    band = (radius >= lo) & (radius < hi)
    measured = float(np.sqrt(power["blur"][band].sum() / power["original"][band].sum()))
    fc = (lo + hi) / 2
    theory = float(np.exp(-2 * np.pi ** 2 * SIGMA_THEORY ** 2 * fc ** 2))
    result["blur_attenuation"].append({"band": [lo, hi], "center": round(fc, 4), "measured": round(measured, 6),
                                       "theory": round(theory, 6), "ratio": round(measured / theory, 4)})
    print(f"{lo:.2f}-{hi:.2f}{'':<5}{fc:>10.3f}{measured:>12.4f}{theory:>18.4f}{measured / theory:>14.2f}")

# ---------- 4) ตัดความถี่สูงของภาพต้นฉบับทิ้ง แล้ววัดผล ----------
orig = color["original"]
print()
print(f"{'ภาพ':<28}{'PSNR (dB)':>12}{'SSIM':>10}{'สัดส่วนความถี่ที่เก็บ':>24}")
lowpassed = {}
for cutoff in CUTOFFS:
    lp = lowpass_color(orig, radius, cutoff)
    lowpassed[cutoff] = lp
    psnr, ssim = metrics(orig, lp)
    kept = float((radius <= cutoff).mean())         # สัดส่วนสัมประสิทธิ์ DFT ที่เก็บไว้
    result["lowpass"].append({"cutoff": cutoff, "psnr": round(psnr, 4), "ssim": round(ssim, 4),
                              "kept_fraction": round(kept, 6)})
    print(f"{'ต้นฉบับ ตัดเหนือ ' + format(cutoff, '.2f'):<28}{psnr:>12.4f}{ssim:>10.4f}{kept * 100:>23.2f}%")
psnr_b, ssim_b = metrics(orig, color["blur"])
result["blur_image"] = {"psnr": round(psnr_b, 4), "ssim": round(ssim_b, 4)}
print(f"{'taj_blur.png':<28}{psnr_b:>12.4f}{ssim_b:>10.4f}")

# ---------- 5) เก็บผล ----------
# 5.1 log ของสเปกตรัม 3 ภาพ + กราฟพลังงานเฉลี่ยตามความถี่
bin_edges = np.arange(0.0, 0.5 + 1e-9, 0.005)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
bin_index = np.digitize(radius.ravel(), bin_edges) - 1
valid = (bin_index >= 0) & (bin_index < len(bin_centers))
counts = np.bincount(bin_index[valid], minlength=len(bin_centers))
radial = {}
for name, P in power.items():
    sums = np.bincount(bin_index[valid], weights=P.ravel()[valid], minlength=len(bin_centers))
    radial[name] = sums / np.maximum(counts, 1)
result["radial_profile"] = {"frequency": [round(float(f), 4) for f in bin_centers],
                            **{name: [float(v) for v in prof] for name, prof in radial.items()}}

log_specs = {name: np.log10(np.fft.fftshift(P) + 1.0) for name, P in power.items()}
vmin = min(s.min() for s in log_specs.values())
vmax = max(s.max() for s in log_specs.values())
fig, axes = plt.subplots(1, 4, figsize=(22, 5.2))
for ax, (name, spec) in zip(axes[:3], log_specs.items()):
    im = ax.imshow(spec, cmap="magma", vmin=vmin, vmax=vmax, extent=[-0.5, 0.5, 0.5, -0.5], aspect="auto")
    ax.set_title(f"log10 power spectrum: {name}")
    ax.set_xlabel("fx (cycles/pixel)")
    ax.set_ylabel("fy (cycles/pixel)")
fig.colorbar(im, ax=axes[2], fraction=0.046)
ax = axes[3]
for name, prof in radial.items():
    ax.semilogy(bin_centers, prof, label=name)
for t in THRESHOLDS:
    ax.axvline(t, color="gray", linestyle=":", linewidth=1)
ax.set_title("mean power vs. radial frequency")
ax.set_xlabel("frequency (cycles/pixel)")
ax.set_ylabel("mean power")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
spec_path = OUT_DIR / "8_spectrum.png"
fig.savefig(spec_path, dpi=110)
plt.close(fig)

# 5.2 ภาพซูมกลางภาพ 200x200 ของข้อ 4
size = 200
r0, c0 = (H - size) // 2, (W - size) // 2


def crop(x):
    return x[r0:r0 + size, c0:c0 + size]


tiles = [label(crop(orig), "original")]
for item in result["lowpass"]:
    tiles.append(label(crop(lowpassed[item["cutoff"]]), f"cut>{item['cutoff']:.2f} {item['psnr']:.2f}dB"))
tiles.append(label(crop(color["blur"]), f"taj_blur {psnr_b:.2f}dB"))
grid = cv2.resize(np.hstack(tiles), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
lowpass_path = OUT_DIR / "8_lowpass.jpg"
cv2.imwrite(str(lowpass_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 95])

# 5.3 json
json_path = OUT_DIR / "8_spectrum.json"
json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

print()
print(f"บันทึก: {spec_path}")
print(f"บันทึก: {lowpass_path}")
print(f"บันทึก: {json_path}")
