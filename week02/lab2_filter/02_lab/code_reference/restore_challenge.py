"""ขั้นที่ 17 (โจทย์ท้าทาย) : ตัวอย่างเฉลย · กู้ภาพ challenge/text_shaken.png
    กล้องสั่นแนวนอน (motion blur) + Gaussian noise + salt-and-pepper

รัน (ใน container):
    python week02/lab2_filter/02_lab/code_reference/restore_challenge.py
ผลลัพธ์:
    results/17_reference.json   results/17_reference.jpg   results/17_spectrum.png

ลำดับของเฉลย (เลขข้อ = ทฤษฎีใน 01_theory/README.md)
  1. ซ่อมเฉพาะพิกเซลที่เป็นจุดขาวดำ ด้วยค่าจาก median 5x5 (ข้อ 5, 9)  พิกเซลอื่นไม่แตะ เพื่อไม่ให้รูปร่างของ blur เปลี่ยน
  2. BM3D h = 6 ลด Gaussian noise ก่อนกู้ blur (ข้อ 10)  เพราะ deconvolution ขยาย noise (ข้อ 14)
  3. วัดความยาวของ motion blur จากแถบมืดในสเปกตรัม (ข้อ 12, 13) แล้วทำ Wiener ด้วย PSF แบบเส้นแนวนอน (ข้อ 14)
  4. bilateral 9, 40, 5 เก็บ noise ที่ Wiener ขยายขึ้นมา (ข้อ 6)
"""
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity

LAB_DIR = Path(__file__).resolve().parents[1]          # week02/lab2_filter/02_lab
REPO_DIR = LAB_DIR.parents[2]
OUT_DIR = LAB_DIR / "results"
TARGET = (29.0, 0.87)
K = 0.01
PAD = 32
ZOOM = (slice(470, 590), slice(120, 600))              # บริเวณตัวหนังสือ


def to_u8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def repair_impulses(img):
    """แทนเฉพาะพิกเซลที่ทั้ง 3 ช่องสีเป็น 0 หรือ 255 ด้วยค่าจาก median 5x5"""
    mask = np.all(img == 0, axis=2) | np.all(img == 255, axis=2)
    out = img.copy()
    out[mask] = cv2.medianBlur(img, 5)[mask]
    return out, float(mask.mean())


def bm3d(img, h):
    return cv2.merge([cv2.xphoto.bm3dDenoising(img[:, :, c], h=float(h)) for c in range(3)])


def row_spectrum(img):
    """พลังงานตามความถี่แนวนอน fx (เฉลี่ยทุก fy) ของภาพเทา"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    win = np.hanning(g.shape[0])[:, None] * np.hanning(g.shape[1])[None, :]
    power = np.abs(np.fft.fft2((g - g.mean()) * win)) ** 2
    n = g.shape[1] // 2
    return np.fft.fftfreq(g.shape[1])[1:n], power.mean(axis=0)[1:n]


def estimate_motion_length(img):
    """motion blur ยาว L ทำให้ H(fx) = 0 ที่ fx = 1/L, 2/L, ... จึงหาหุบแรกของสเปกตรัมแนวนอน"""
    fx, p = row_spectrum(img)
    logp = np.convolve(np.log(p), np.ones(5) / 5, mode="same")
    band = (fx > 0.05) & (fx < 0.30)
    idx = np.where(band)[0]
    # หุบแรก = จุดต่ำสุดในช่วง ±8 ช่อง ที่สเปกตรัมกลับขึ้นมาอีกอย่างน้อย e^0.5 เท่าภายใน 25 ช่องถัดไป
    for i in idx:
        if logp[i] == logp[i - 8:i + 9].min() and logp[i + 1:i + 26].max() - logp[i] > 0.5:
            return 1.0 / fx[i], fx, p
    return 1.0 / fx[idx[int(np.argmin(logp[idx]))]], fx, p


def wiener_motion(img, length, k):
    """Wiener ด้วย PSF เส้นแนวนอนยาว length พิกเซล (ศูนย์กลางอยู่ที่พิกเซลกลางของเส้น)"""
    p = cv2.copyMakeBorder(img, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT_101).astype(np.float64)
    psf = np.zeros(p.shape[:2])
    half = length // 2
    psf[0, :half + 1] = 1
    if half:
        psf[0, -half:] = 1
    h = np.fft.fft2(psf / psf.sum())
    gain = np.conj(h) / (np.abs(h) ** 2 + k)
    out = [np.real(np.fft.ifft2(np.fft.fft2(p[:, :, c]) * gain)) for c in range(3)]
    return to_u8(np.stack(out, 2)[PAD:-PAD, PAD:-PAD])


def main():
    original = cv2.imread(str(REPO_DIR / "images" / "thai_text1.jpg"))
    damaged = cv2.imread(str(LAB_DIR / "challenge" / "text_shaken.png"))

    def measure(img):
        return (round(float(cv2.PSNR(original, img)), 2),
                round(float(structural_similarity(original, img, channel_axis=2, data_range=255)), 3))

    stages = [("damaged", damaged)]
    step1, frac = repair_impulses(damaged)
    stages.append((f"1 repair impulses ({frac:.1%} of pixels)", step1))
    step2 = bm3d(step1, 6)
    stages.append(("2 BM3D h=6", step2))
    est, fx, p = estimate_motion_length(step2)
    length = int(round(est))
    if length % 2 == 0:
        length += 1
    step3 = wiener_motion(step2, length, K)
    stages.append((f"3 Wiener, motion PSF {length} px, K={K:g}", step3))
    step4 = cv2.bilateralFilter(step3, 9, 40, 5)
    stages.append(("4 bilateral 9,40,5", step4))

    print(f"ความยาวของ motion blur ที่วัดจากหุบแรกของสเปกตรัม = {est:.2f} พิกเซล -> ใช้ {length}")
    rows = {}
    for name, img in stages:
        rows[name] = measure(img)
        print(f"   {name:<40} PSNR {rows[name][0]:.2f} dB  SSIM {rows[name][1]:.3f}")
    # ทางที่ง่ายกว่า: ใช้เฉพาะเครื่องมือของขั้นที่ 7 และ 9
    simple = cv2.bilateralFilter(wiener_motion(cv2.medianBlur(damaged, 3), length, K), 9, 60, 5)
    guided = cv2.bilateralFilter(cv2.medianBlur(damaged, 3), 9, 40, 5)
    rows["simple: median 3 -> Wiener motion -> bilateral 9,60,5"] = measure(simple)
    rows["step 7 pipeline: median 3 -> bilateral 9,40,5"] = measure(guided)
    for name in list(rows)[-2:]:
        print(f"   {name:<54} PSNR {rows[name][0]:.2f} dB  SSIM {rows[name][1]:.3f}")
    print("ลองความยาวอื่น (Wiener หลังขั้นที่ 2): " + "  ".join(
        f"{n}px {measure(wiener_motion(step2, n, K))[0]:.2f}" for n in (5, 7, 9, 11, 13)))
    final = rows["4 bilateral 9,40,5"]
    ok = final[0] >= TARGET[0] and final[1] >= TARGET[1]
    print(f"เป้าหมาย PSNR >= {TARGET[0]} dB และ SSIM >= {TARGET[1]} : {'ผ่าน' if ok else 'ไม่ผ่าน'}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "17_reference.json").write_text(json.dumps(
        {"target": TARGET, "motion_length_estimate": round(float(est), 3), "motion_length_used": length, "K": K,
         "rows": rows, "pass": bool(ok)}, indent=1), encoding="utf-8")

    fig, ax = plt.subplots(3, 2, figsize=(15, 7.2))
    for a, (name, img) in zip(ax.ravel(), [("original", original)] + stages):
        a.imshow(cv2.cvtColor(img[ZOOM], cv2.COLOR_BGR2RGB), interpolation="nearest")
        a.axis("off")
        a.set_title(name if img is original else f"{name}   PSNR {rows[name][0]:.2f} dB  SSIM {rows[name][1]:.3f}", fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "17_reference.jpg", dpi=100, facecolor="white")
    plt.close()

    fo, po = row_spectrum(original)
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.2))
    for a, (name, img) in zip(ax[:3], [("thai_text1.jpg (original)", original), ("text_shaken.png", damaged),
                                       ("after steps 1-2 (impulses and noise removed)", step2)]):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
        win = np.hanning(g.shape[0])[:, None] * np.hanning(g.shape[1])[None, :]
        spec = np.fft.fftshift(np.log10(np.abs(np.fft.fft2((g - g.mean()) * win)) ** 2 + 1))
        a.imshow(spec, cmap="magma", vmin=3, vmax=10, extent=(-0.5, 0.5, 0.5, -0.5))
        a.set_title(f"log spectrum: {name}", fontsize=10)
        a.set_xlabel("fx (cycles / pixel)")
        a.set_ylabel("fy")
    ax[3].semilogy(fo, po, label="original")
    ax[3].semilogy(fx, p, label="after steps 1-2")
    for k_ in range(1, 5):
        ax[3].axvline(k_ / 9, color="gray", ls=":", lw=0.8)
    ax[3].set_xlabel("horizontal frequency fx (cycles / pixel); dotted = k/9")
    ax[3].set_ylabel("mean power")
    ax[3].set_title(f"first dip at fx = {1 / est:.3f} -> length {est:.1f} px")
    ax[3].legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "17_spectrum.png", dpi=110, facecolor="white")
    plt.close()
    print("บันทึก results/17_reference.json  17_reference.jpg  17_spectrum.png")


if __name__ == "__main__":
    main()
