"""ขั้นที่ 15: ประมาณ sigma ของ Gaussian blur จากภาพเบลอภาพเดียวด้วย optimisation แล้วกู้ด้วย Wiener

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/blind_deblur.py <ภาพเบลอ> <ภาพต้นฉบับ>
ตัวอย่าง:
    python code/blind_deblur.py data/taj_blur.png ../../../images/Taj_Mahal.jpg
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from skimage.metrics import structural_similarity

LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
OUT_DIR = LAB_DIR / "results"
K_WIENER = 0.001
PAD = 32
SIGMA_BOUNDS = (0.5, 5.0)                    # ช่วงค้นหาของวิธีที่ 1
SWEEP = np.arange(0.5, 4.0 + 1e-9, 0.25)     # ไล่ sigma เพื่อพิมพ์ cost และ PSNR
F_RANGE = (0.02, 0.15)                       # ช่วงความถี่ (รอบต่อพิกเซล) ที่ใช้ fit สเปกตรัม


def find_file(text):
    """หาไฟล์จากที่อยู่ที่พิมพ์มา: ลองตามที่พิมพ์ก่อน แล้วลองใน 02_lab, 02_lab/data, และ images ของรีโป"""
    p = Path(text)
    candidates = [p, LAB_DIR / p, LAB_DIR / "data" / p.name, REPO_DIR / p, REPO_DIR / "images" / p.name]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"หาไฟล์ไม่เจอ: {text}")


def read_color(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)   # BGR uint8
    if img is None:
        raise ValueError(f"อ่านภาพไม่ได้: {path}")
    return img


def metrics(reference, img):
    psnr = cv2.PSNR(reference, img)
    ssim = structural_similarity(reference, img, channel_axis=2, data_range=255)
    return float(psnr), float(ssim)


def to_uint8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


class Wiener:
    """Wiener deconvolution แบบเดียวกับขั้นที่ 9  เตรียม DFT ของภาพ (เติมขอบสะท้อน 32 พิกเซล) ไว้ครั้งเดียว
    แล้วเรียกซ้ำด้วย sigma ต่าง ๆ ได้เร็ว"""

    def __init__(self, img, K=K_WIENER, pad=PAD):
        self.K, self.pad = K, pad
        padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT).astype(np.float64)
        self.F = [np.fft.fft2(padded[:, :, c]) for c in range(padded.shape[2])]
        fy = np.fft.fftfreq(padded.shape[0])[:, None]
        fx = np.fft.fftfreq(padded.shape[1])[None, :]
        self.f2 = fx ** 2 + fy ** 2

    def restore(self, sigma):
        """คืนภาพที่กู้แล้วเป็นทศนิยม ยังไม่ตัดค่าเข้า 0..255"""
        H = np.exp(-2.0 * np.pi ** 2 * sigma ** 2 * self.f2)
        G = H / (H ** 2 + self.K)
        p = self.pad
        chans = [np.real(np.fft.ifft2(F * G))[p:-p, p:-p] for F in self.F]
        return np.stack(chans, axis=2)


def sharpness_cost(restored):
    """cost = ผลรวมของขนาด gradient / รากของผลรวมกำลังสองของขนาด gradient  เฉลี่ย 3 ช่องสี
    (ภาพคมมี gradient กระจุกอยู่ที่ขอบไม่กี่แห่ง ค่านี้จึงต่ำ ภาพเบลอหรือภาพที่มีริ้วทั่วภาพค่านี้สูง)"""
    costs = []
    for c in range(restored.shape[2]):
        ch = restored[:, :, c]
        gx = ch[:-1, 1:] - ch[:-1, :-1]
        gy = ch[1:, :-1] - ch[:-1, :-1]
        mag = np.sqrt(gx ** 2 + gy ** 2)
        costs.append(mag.sum() / (np.sqrt((mag ** 2).sum()) + 1e-12))
    return float(np.mean(costs))


def estimate_sigma_sharpness(wiener):
    """วิธีที่ 1: หา sigma ที่ทำให้ cost ของภาพที่กู้แล้วต่ำสุด"""
    res = minimize_scalar(lambda s: sharpness_cost(wiener.restore(s)), bounds=SIGMA_BOUNDS, method="bounded")
    return float(res.x), float(res.fun), int(res.nfev)


def estimate_sigma_spectrum(img):
    """วิธีที่ 2: fit ln|F(f)| = a + b ln f + c f^2 ของภาพเทา (คูณ Hann window) ในช่วงความถี่ที่กำหนด
    แล้วคำนวณ sigma จาก c = -2 pi^2 sigma^2"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    mag = np.abs(np.fft.fft2(gray * window))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    sel = (f >= F_RANGE[0]) & (f <= F_RANGE[1])
    fs = f[sel]
    A = np.column_stack([np.ones_like(fs), np.log(fs), fs ** 2])
    coef, *_ = np.linalg.lstsq(A, np.log(mag[sel] + 1e-12), rcond=None)
    a, b, c = (float(v) for v in coef)
    sigma = float(np.sqrt(max(-c, 0.0) / (2.0 * np.pi ** 2)))     # ถ้า c ไม่ติดลบ ถือว่าไม่พบ blur (sigma 0)
    return sigma, {"a": a, "b": b, "c": c, "n_freqs": int(sel.sum())}


def main():
    parser = argparse.ArgumentParser(description="ประมาณ sigma ของ Gaussian blur แล้วกู้ด้วย Wiener")
    parser.add_argument("blurred", help="ไฟล์ภาพเบลอ")
    parser.add_argument("original", help="ไฟล์ภาพต้นฉบับ (ใช้เฉพาะตอนวัดผล)")
    args = parser.parse_args()

    blur_path = find_file(args.blurred)
    orig_path = find_file(args.original)
    blurred = read_color(blur_path)

    # ---------- ประมาณ sigma: ใช้ภาพเบลอเท่านั้น ----------
    wiener = Wiener(blurred)
    sigma1, cost1, n_eval = estimate_sigma_sharpness(wiener)
    sigma2, fit = estimate_sigma_spectrum(blurred)
    sweep_cost = [sharpness_cost(wiener.restore(s)) for s in SWEEP]
    out1 = to_uint8(wiener.restore(sigma1))
    out2 = to_uint8(wiener.restore(sigma2))

    # ---------- วัดผล: เปิดภาพต้นฉบับตรงนี้เป็นครั้งแรก ----------
    orig = read_color(orig_path)
    if blurred.shape != orig.shape:
        raise ValueError(f"ขนาดภาพไม่เท่ากัน: {blurred.shape} / {orig.shape}")
    m_before = metrics(orig, blurred)
    m1 = metrics(orig, out1)
    m2 = metrics(orig, out2)
    sweep_psnr = [float(cv2.PSNR(orig, to_uint8(wiener.restore(s)))) for s in SWEEP]
    i_cost = int(np.argmin(sweep_cost))
    i_psnr = int(np.argmax(sweep_psnr))

    print(f"ภาพเบลอ: {blur_path.name}   ภาพต้นฉบับ: {orig_path.name}   ขนาดภาพ {orig.shape}   Wiener K = {K_WIENER:g}")
    print(f"วิธีที่ 1 ค้นหาค่าความคม: sigma = {sigma1:.4f}   (cost {cost1:.4f}, คำนวณ cost {n_eval} ครั้ง)")
    print(f"วิธีที่ 2 fit สเปกตรัม:    sigma = {sigma2:.4f}   (a = {fit['a']:.4f}, b = {fit['b']:.4f}, c = {fit['c']:.4f}, "
          f"ใช้ {fit['n_freqs']} ความถี่)")
    print(f"\n{'ภาพ':<34}{'PSNR (dB)':>12}{'SSIM':>10}")
    print(f"{'ก่อนกู้':<34}{m_before[0]:>12.4f}{m_before[1]:>10.4f}")
    print(f"{f'Wiener sigma วิธีที่ 1 ({sigma1:.3f})':<34}{m1[0]:>12.4f}{m1[1]:>10.4f}")
    print(f"{f'Wiener sigma วิธีที่ 2 ({sigma2:.3f})':<34}{m2[0]:>12.4f}{m2[1]:>10.4f}")
    print(f"\n{'sigma':>7}{'cost':>12}{'PSNR (dB)':>12}")
    for s, c, p in zip(SWEEP, sweep_cost, sweep_psnr):
        mark = ("  <- cost ต่ำสุด" if s == SWEEP[i_cost] else "") + ("  <- PSNR สูงสุด" if s == SWEEP[i_psnr] else "")
        print(f"{s:>7.2f}{c:>12.4f}{p:>12.4f}{mark}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"15_{blur_path.stem}"
    info = {
        "blurred": blur_path.name,
        "original": orig_path.name,
        "K": K_WIENER,
        "pad": PAD,
        "sharpness": {"sigma": sigma1, "cost": cost1, "cost_evaluations": n_eval, "bounds": list(SIGMA_BOUNDS),
                      "psnr": m1[0], "ssim": m1[1]},
        "spectrum": {"sigma": sigma2, **fit, "f_range": list(F_RANGE), "psnr": m2[0], "ssim": m2[1]},
        "before": {"psnr": m_before[0], "ssim": m_before[1]},
        "sweep": [{"sigma": float(s), "cost": float(c), "psnr": float(p)}
                  for s, c, p in zip(SWEEP, sweep_cost, sweep_psnr)],
    }
    json_path = OUT_DIR / f"{tag}.json"
    json_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- ภาพ: กราฟ cost กับ PSNR ตาม sigma คู่กับภาพซูมกลางภาพ 200x200 ----------
    h, w = orig.shape[:2]
    size = 200
    r0, c0 = (h - size) // 2, (w - size) // 2

    def crop_rgb(x):
        return cv2.cvtColor(x[r0:r0 + size, c0:c0 + size], cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(SWEEP, sweep_cost, "o-", color="tab:blue", label="cost (sharpness)")
    ax.set_xlabel("assumed sigma")
    ax.set_ylabel("cost", color="tab:blue")
    ax.axvline(sigma1, color="tab:blue", ls="--", label=f"method 1: sigma {sigma1:.2f}")
    ax.axvline(sigma2, color="tab:green", ls=":", lw=2, label=f"method 2: sigma {sigma2:.2f}")
    ax2 = ax.twinx()
    ax2.plot(SWEEP, sweep_psnr, "s-", color="tab:red", label="PSNR")
    ax2.set_ylabel("PSNR (dB)", color="tab:red")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_title(f"{blur_path.name}: cost and PSNR of Wiener (K {K_WIENER:g}) vs assumed sigma")

    tiles = [("original", orig, None), ("blurred", blurred, m_before),
             (f"Wiener, method 1 sigma {sigma1:.2f}", out1, m1), (f"Wiener, method 2 sigma {sigma2:.2f}", out2, m2)]
    for j, (title, img, m) in enumerate(tiles):
        a = fig.add_subplot(gs[1, j])
        a.imshow(crop_rgb(img), interpolation="nearest")
        a.set_title(title if m is None else f"{title}\nPSNR {m[0]:.2f} dB  SSIM {m[1]:.4f}", fontsize=10)
        a.axis("off")
    fig.tight_layout()
    fig_path = OUT_DIR / f"{tag}.png"
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)

    print(f"\nบันทึก: {json_path}")
    print(f"บันทึก: {fig_path}")


if __name__ == "__main__":
    main()
