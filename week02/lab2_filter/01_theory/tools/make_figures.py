#!/usr/bin/env python3
"""สร้างภาพประกอบหัวข้อ "ทฤษฎีที่ต้องรู้" ของ LAB 2 จากภาพจริง (ทุกค่าบนภาพคำนวณจริง)

  python week02/lab2_filter/01_theory/tools/make_figures.py     # รันใน container → ได้ไฟล์ 01_theory/image/t*.png
  ต้องมีภาพใน 02_lab/data (02_lab/tools/make_data.py) · ภาพ t11, t12, t15-t17, t20, t22 อ่านตัวเลขจาก 02_lab/results/*.json (ไฟล์ที่โค้ดใน 02_lab/code_reference เขียนไว้)
"""
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity

HERE = os.path.dirname(os.path.abspath(__file__))
THEORY = os.path.join(HERE, "..")
LAB = os.path.join(THEORY, "..", "02_lab")
RES = os.path.join(LAB, "results")
IMG = os.path.join(THEORY, "..", "..", "..", "images")
OUT = os.path.join(THEORY, "image")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "figure.dpi": 130})

TAJ = cv2.imread(os.path.join(IMG, "Taj_Mahal.jpg"))
A = cv2.imread(os.path.join(LAB, "data", "taj_noisy_a.png"))
B = cv2.imread(os.path.join(LAB, "data", "taj_noisy_b.png"))
BLUR = cv2.imread(os.path.join(LAB, "data", "taj_blur.png"))
Z = (slice(300, 400), slice(350, 450))            # บริเวณซูม 100x100


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def metric(ref, img):
    return cv2.PSNR(ref, img), structural_similarity(ref, img, channel_axis=2)


def label(ref, img):
    p, s = metric(ref, img)
    return f"PSNR {p:.2f} dB   SSIM {s:.3f}"


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close()
    print("saved", name)


def grid(ax, m, title, fmt="{:.0f}", hi=None):
    ax.imshow(np.zeros_like(m, dtype=float), cmap="gray", vmin=-1, vmax=0)
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=11)
    ax.set_xticks(np.arange(-.5, m.shape[1])); ax.set_yticks(np.arange(-.5, m.shape[0]))
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.grid(color="gray", lw=0.8); ax.tick_params(length=0)
    if hi:
        ax.add_patch(plt.Rectangle((hi[1] - .5, hi[0] - .5), 3, 3, fill=False, ec="#d62728", lw=3))
    ax.set_title(title)


def t1_conv():
    gray = cv2.cvtColor(TAJ, cv2.COLOR_BGR2GRAY)
    patch = gray[300:305, 400:405].astype(float)
    box = np.full((3, 3), 1 / 9)
    sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float)
    win = patch[1:4, 1:4]
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
    grid(ax[0], patch, "gray[300:305, 400:405]\nred = 3x3 window around the centre", hi=(1, 1))
    grid(ax[1], box, f"box kernel (sum = 1)\noutput = {np.sum(win * box):.0f}", fmt="{:.3f}")
    grid(ax[2], sharp, f"sharpen kernel (sum = 1)\noutput = {np.sum(win * sharp):.0f}")
    edge = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], float)
    grid(ax[3], edge, f"edge kernel (sum = 0)\noutput = {np.sum(win * edge):.0f}")
    save("t1_conv.png")


def t2_noise():
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), gridspec_kw={"height_ratios": [1.25, 1]})
    for a, im, t in zip(ax[0], [TAJ, A, B], ["original (zoom 100x100)", "noisy a", "noisy b"]):
        a.imshow(rgb(im[Z]), interpolation="nearest"); a.set_title(t); a.axis("off")
    ax[1, 0].axis("off")
    for a, im, t in zip(ax[1, 1:], [A, B], ["a", "b"]):
        d = im.astype(int) - TAJ.astype(int)
        a.hist(d.ravel(), bins=np.arange(-255.5, 256.5, 3), color="#1f77b4")
        a.set_yscale("log"); a.set_xlabel("noisy - original"); a.set_ylabel("count (log scale)")
        same = (np.abs(d).sum(2) == 0).mean()
        a.set_title(f"difference of image {t}:  std = {d.std():.1f}" + chr(10) + f"unchanged pixels = {same:.1%}")
    ax[1, 0].text(0, 0.5, "a: every pixel changes a little\n    (bell-shaped difference)\n\nb: 95% of pixels are untouched,\n    5% jump to 0 or 255", fontsize=12, va="center")
    save("t2_noise.png")


def t3_metrics():
    items = [("noisy a (Gaussian, sigma 20)", A), ("noisy b (salt-and-pepper 5%)", B), ("blur (Gaussian, sigma 2)", BLUR)]
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.9))
    ax[0].imshow(rgb(TAJ[Z]), interpolation="nearest"); ax[0].set_title("original"); ax[0].axis("off")
    for a, (t, im) in zip(ax[1:], items):
        a.imshow(rgb(im[Z]), interpolation="nearest"); a.set_title(f"{t}\n{label(TAJ, im)}"); a.axis("off")
    save("t3_metrics.png")


def t4_linear():
    k = 9
    g1 = cv2.getGaussianKernel(k, 0); gk = g1 @ g1.T
    bk = np.full((k, k), 1 / k ** 2)
    fig, ax = plt.subplots(1, 5, figsize=(15, 3.5), gridspec_kw={"width_ratios": [1, 1, 1.3, 1.1, 1.1]})
    ax[0].imshow(bk, cmap="viridis", vmin=0, vmax=gk.max()); ax[0].set_title(f"box {k}x{k}\nevery weight = 1/{k * k}"); ax[0].axis("off")
    ax[1].imshow(gk, cmap="viridis", vmin=0, vmax=gk.max()); ax[1].set_title(f"Gaussian {k}x{k}\nsigma = {0.3 * ((k - 1) * 0.5 - 1) + 0.8:.1f}"); ax[1].axis("off")
    ax[2].plot(range(-4, 5), bk[k // 2], "o-", label="box"); ax[2].plot(range(-4, 5), gk[k // 2], "o-", label="Gaussian")
    ax[2].set_xlabel("distance from centre (pixels)"); ax[2].set_ylabel("weight"); ax[2].legend(); ax[2].set_title("weights along the middle row")
    for a, (t, im) in zip(ax[3:], [("box 9x9 on noisy a", cv2.blur(A, (9, 9))), ("Gaussian 9x9 on noisy a", cv2.GaussianBlur(A, (9, 9), 0))]):
        a.imshow(rgb(im[Z]), interpolation="nearest"); a.set_title(f"{t}\n{label(TAJ, im)}", fontsize=9); a.axis("off")
    save("t4_linear.png")


def t5_median():
    sig = np.array([100, 102, 101, 255, 100, 99, 0, 101, 100, 160, 162, 161, 160], float)   # ขั้นบันได + impulse 2 จุด
    mean = np.convolve(np.pad(sig, 1, mode="edge"), np.ones(3) / 3, "valid")
    med = np.array([np.median(np.pad(sig, 1, mode="edge")[i:i + 3]) for i in range(len(sig))])
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), gridspec_kw={"width_ratios": [1.7, 1, 1, 1]})
    ax[0].plot(sig, "o-", color="gray", label="input (2 impulses + 1 edge)")
    ax[0].plot(mean, "s--", color="#d62728", label="mean of 3")
    ax[0].plot(med, "^-", color="#1f77b4", label="median of 3")
    ax[0].legend(fontsize=9); ax[0].set_xlabel("pixel index"); ax[0].set_ylabel("value"); ax[0].set_title("one row of pixels")
    for a, (t, im) in zip(ax[1:], [("noisy b", B), ("Gaussian 3x3", cv2.GaussianBlur(B, (3, 3), 0)), ("median 3x3", cv2.medianBlur(B, 3))]):
        a.imshow(rgb(im[Z]), interpolation="nearest"); a.set_title(f"{t}\n{label(TAJ, im)}", fontsize=9); a.axis("off")
    save("t5_median.png")


def t6_bilateral():
    items = [("noisy a", A), ("a: Gaussian 9x9", cv2.GaussianBlur(A, (9, 9), 0)), ("a: bilateral 9, 50, 50", cv2.bilateralFilter(A, 9, 50, 50)),
             ("noisy b", B), ("b: bilateral 9, 50, 50", cv2.bilateralFilter(B, 9, 50, 50))]
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.7))
    for a, (t, im) in zip(ax, items):
        a.imshow(rgb(im[Z]), interpolation="nearest"); a.set_title(f"{t}\n{label(TAJ, im)}", fontsize=9); a.axis("off")
    save("t6_bilateral.png")


def t7_deriv():
    gray = cv2.cvtColor(TAJ, cv2.COLOR_BGR2GRAY)
    s8 = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
    s64 = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    row = np.r_[np.full(15, 60.0), np.full(15, 180.0), np.full(15, 60.0)]          # มืด -> สว่าง -> มืด
    d = cv2.Sobel(np.tile(row, (3, 1)), cv2.CV_64F, 1, 0, ksize=3)[1]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax[0].plot(row, "o-", ms=3, color="gray", label="pixel value along one row"); ax[0].plot(d / 4, "o-", ms=3, color="#d62728", label="Sobel x / 4")
    ax[0].axhline(0, color="black", lw=0.6); ax[0].legend(fontsize=9); ax[0].set_xlabel("pixel index")
    ax[0].set_title("dark->bright gives a positive derivative, bright->dark a negative one")
    crop = (slice(200, 500), slice(250, 550))
    ax[1].imshow(s8[crop], cmap="gray", vmin=0, vmax=255); ax[1].set_title(f"Sobel x, CV_8U\npixels > 50: {(s8 > 50).sum():,}"); ax[1].axis("off")
    ax[2].imshow(np.clip(np.abs(s64[crop]), 0, 255), cmap="gray", vmin=0, vmax=255); ax[2].set_title(f"|Sobel x|, CV_64F\npixels > 50: {(np.abs(s64) > 50).sum():,}"); ax[2].axis("off")
    save("t7_deriv.png")


def t8_unsharp():
    x = np.arange(60)
    edge = np.where(x < 30, 80.0, 180.0)
    soft = cv2.GaussianBlur(edge.reshape(1, -1), (0, 0), 2).ravel()             # ขอบที่เบลอแล้ว
    lo = cv2.GaussianBlur(soft.reshape(1, -1), (0, 0), 2).ravel()
    sharp = soft + 1.5 * (soft - lo)
    usm = lambda im, amt: cv2.addWeighted(im, 1 + amt, cv2.GaussianBlur(im, (0, 0), 2), -amt, 0)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.7), gridspec_kw={"width_ratios": [1.6, 1, 1, 1]})
    ax[0].plot(edge, ":", color="black", label="true edge"); ax[0].plot(soft, color="gray", label="blurred image")
    ax[0].plot(sharp, color="#d62728", label="unsharp mask, amount 1.5")
    ax[0].legend(fontsize=9); ax[0].set_xlabel("pixel index"); ax[0].set_title("steeper edge, but with overshoot on both sides")
    for a, (t, im) in zip(ax[1:], [("blurred image", BLUR), ("blur + unsharp 1.5", usm(BLUR, 1.5)), ("noisy a + unsharp 1.5", usm(A, 1.5))]):
        a.imshow(rgb(im[Z]), interpolation="nearest"); a.set_title(f"{t}\n{label(TAJ, im)}", fontsize=9); a.axis("off")
    save("t8_unsharp.png")


def t9_order():
    lisa = cv2.imread(os.path.join(IMG, "lisa.jpg"))
    mixed = cv2.imread(os.path.join(LAB, "data", "lisa_mixed.png"))
    z = (slice(380, 540), slice(300, 460))
    items = [("original", lisa), ("lisa_mixed.png", mixed),
             ("Gaussian 5x5 -> median 3", cv2.medianBlur(cv2.GaussianBlur(mixed, (5, 5), 0), 3)),
             ("median 3 -> Gaussian 5x5", cv2.GaussianBlur(cv2.medianBlur(mixed, 3), (5, 5), 0))]
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.1))
    for a, (t, im) in zip(ax, items):
        a.imshow(rgb(im[z]), interpolation="nearest"); a.axis("off")
        a.set_title(t if im is lisa else f"{t}\n{label(lisa, im)}", fontsize=10)
    save("t9_order.png")


# ======================= ข้อ 10-22 =======================
import json


def load(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def bm3d(img, h):
    return cv2.merge([cv2.xphoto.bm3dDenoising(img[:, :, c], h=float(h)) for c in range(3)])


def to_u8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def wiener(img, sigma, k, pad=32):
    p = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101).astype(np.float64)
    fy = np.fft.fftfreq(p.shape[0])[:, None]
    fx = np.fft.fftfreq(p.shape[1])[None, :]
    h = np.exp(-2 * np.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))
    out = [np.real(np.fft.ifft2(np.fft.fft2(p[:, :, c]) * h / (h ** 2 + k))) for c in range(3)]
    return to_u8(np.stack(out, 2)[pad:-pad, pad:-pad])


def t10_nonlocal():
    y, x = 330, 380                                             # พิกเซลอ้างอิงในบริเวณลวดลาย
    g = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY).astype(float)
    ref = g[y - 3:y + 4, x - 3:x + 4]
    dist = np.array([[np.mean((g[y + dy - 3:y + dy + 4, x + dx - 3:x + dx + 4] - ref) ** 2)
                      for dx in range(-10, 11)] for dy in range(-10, 11)])
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.8))
    ax[0].imshow(dist, cmap="viridis_r", extent=(-10.5, 10.5, 10.5, -10.5))
    ax[0].set_title("distance between 7x7 patches in the\n21x21 search window (bright = similar)", fontsize=9)
    ax[0].set_xlabel("dx")
    ax[0].set_ylabel("dy")
    items = [("noisy a", A), ("bilateral 9, 50, 50", cv2.bilateralFilter(A, 9, 50, 50)),
             ("non-local means h = 8", cv2.fastNlMeansDenoisingColored(A, None, 8, 8, 7, 21)), ("BM3D h = 20", bm3d(A, 20))]
    for a, (t, im) in zip(ax[1:], items):
        a.imshow(rgb(im[Z]), interpolation="nearest")
        a.set_title(f"{t}\n{label(TAJ, im)}", fontsize=9)
        a.axis("off")
    save("t10_nonlocal.png")


def t11_search():
    d = load("6_taj_noisy_a.json")
    rows = {f"d={r['d']} color={r['sigmaColor']} space={r['sigmaSpace']}": r["psnr"] for r in d["bilateral_grid"]}
    colors, spaces = (30, 50, 75, 100), (2, 5, 50)
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    for a, dd in zip(ax[:2], (5, 13)):
        m = np.array([[rows[f"d={dd} color={c} space={s}"] for s in spaces] for c in colors])
        a.imshow(m, cmap="viridis", vmin=24, vmax=30.5)
        for (i, j), v in np.ndenumerate(m):
            a.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v < 28.5 else "black")
        a.set_xticks(range(3))
        a.set_xticklabels(spaces)
        a.set_yticks(range(4))
        a.set_yticklabels(colors)
        a.set_xlabel("sigmaSpace")
        a.set_ylabel("sigmaColor")
        a.set_title(f"bilateral grid, d = {dd}: PSNR (dB)")
    b = d["bm3d"]
    hs = [float(r["h"]) for r in b]
    est = d["sigma_estimate"]["sigma"]
    ax[2].plot(hs, [r["psnr"] for r in b], "o-", label="BM3D: PSNR vs h (needs the clean image)")
    ax[2].axvline(est, color="#d62728", ls="--", label=f"sigma estimated from the sky patch = {est:.1f}")
    ax[2].set_xlabel("h")
    ax[2].set_ylabel("PSNR (dB)")
    ax[2].legend(fontsize=8)
    ax[2].set_title("a setting tied to a measurable quantity")
    save("t11_search.png")


def spectrum(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    win = np.hanning(g.shape[0])[:, None] * np.hanning(g.shape[1])[None, :]
    return np.abs(np.fft.fft2((g - g.mean()) * win)) ** 2


def t12_frequency():
    x = np.arange(64)
    fig, ax = plt.subplots(1, 5, figsize=(18, 3.7), gridspec_kw={"width_ratios": [1.2, 1, 1, 1, 1.2]})
    for f_, c in ((2 / 64, "#1f77b4"), (12 / 64, "#d62728")):
        ax[0].plot(x, np.cos(2 * np.pi * f_ * x), color=c, label=f"f = {f_:.3f} cycles/pixel")
    ax[0].legend(fontsize=8, loc="lower left")
    ax[0].set_xlabel("pixel index")
    ax[0].set_title("low and high frequency")
    for a, (t, im) in zip(ax[1:4], [("original", TAJ), ("noisy a", A), ("blur sigma 2", BLUR)]):
        a.imshow(np.fft.fftshift(np.log10(spectrum(im) + 1)), cmap="magma", vmin=3, vmax=11, extent=(-.5, .5, .5, -.5))
        a.set_title(f"log spectrum: {t}", fontsize=10)
        a.set_xlabel("fx")
    d = load("8_spectrum.json")
    f_ = np.linspace(0, 0.35, 100)
    ax[4].semilogy(f_, np.exp(-2 * np.pi ** 2 * 4 * f_ ** 2), label="H(f) = exp(-2 pi^2 sigma^2 f^2), sigma = 2")
    ax[4].semilogy([np.mean(b["band"]) for b in d["blur_attenuation"]], [b["measured"] for b in d["blur_attenuation"]], "o",
                   color="#d62728", label="measured: blur / original")
    ax[4].set_ylim(3e-4, 1.5)
    ax[4].set_xlabel("frequency (cycles / pixel)")
    ax[4].legend(fontsize=8)
    ax[4].set_title("blur multiplies the spectrum by H(f)")
    save("t12_frequency.png")


def t13_psf():
    g1 = cv2.getGaussianKernel(13, 2)
    gk = g1 @ g1.T
    mk = np.zeros((13, 13))
    mk[6, 2:11] = 1 / 9
    point = np.zeros((41, 41), np.float32)
    point[28, 20] = 255
    point[8:12, 8:30] = 255
    fig, ax = plt.subplots(1, 5, figsize=(18, 3.7), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.4]})
    ax[0].imshow(point, cmap="gray")
    ax[0].set_title("scene: one bar and one point")
    ax[1].imshow(cv2.filter2D(point, -1, gk), cmap="gray")
    ax[1].set_title("after a Gaussian PSF, sigma 2")
    ax[2].imshow(cv2.filter2D(point, -1, mk), cmap="gray")
    ax[2].set_title("after a horizontal motion PSF, 9 px")
    ax[3].imshow(np.hstack([gk / gk.max(), np.ones((13, 2)), mk / mk.max()]), cmap="gray")
    ax[3].set_title("the two PSFs (13x13)")
    for a in ax[:4]:
        a.axis("off")
    f_ = np.linspace(0.0005, 0.5, 300)
    ax[4].plot(f_, np.exp(-2 * np.pi ** 2 * 4 * f_ ** 2), label="|H(f)| Gaussian sigma 2")
    ax[4].plot(f_, np.abs(np.sin(np.pi * 9 * f_) / (9 * np.sin(np.pi * f_))), label="|H(fx)| motion 9 px: zeros at k/9")
    ax[4].set_xlabel("frequency (cycles / pixel)")
    ax[4].legend(fontsize=8)
    ax[4].set_title("how much of each frequency survives")
    save("t13_psf.png")


def t14_deconv():
    f_ = np.linspace(0, 0.5, 300)
    h = np.exp(-2 * np.pi ** 2 * 4 * f_ ** 2)
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.9), gridspec_kw={"width_ratios": [1.5, 1, 1, 1]})
    ax[0].semilogy(f_, 1 / np.maximum(h, 1e-12), "k:", label="inverse filter 1 / H")
    for k in (1e-4, 1e-3, 1e-2):
        ax[0].semilogy(f_, h / (h ** 2 + k), label=f"Wiener H / (H^2 + K), K = {k:g}  (max {1 / (2 * np.sqrt(k)):.1f})")
    ax[0].set_ylim(1e-3, 1e3)
    ax[0].set_xlabel("frequency (cycles / pixel)")
    ax[0].set_ylabel("gain")
    ax[0].legend(fontsize=7.5)
    ax[0].set_title("gain applied to each frequency")
    usm = cv2.addWeighted(BLUR, 4, cv2.GaussianBlur(BLUR, (0, 0), 2), -3, 0)
    for a, (t, im) in zip(ax[1:], [("blur sigma 2", BLUR), ("unsharp amount 3", usm), ("Wiener sigma 2, K = 0.001", wiener(BLUR, 2, 1e-3))]):
        a.imshow(rgb(im[Z]), interpolation="nearest")
        a.set_title(f"{t}\n{label(TAJ, im)}", fontsize=9)
        a.axis("off")
    save("t14_deconv.png")


def t15_ml_setup():
    train = cv2.imread(os.path.join(IMG, "coffee_view.jpeg"))
    rng = np.random.default_rng(3)
    noisy = np.clip(train + rng.normal(0, 20, train.shape), 0, 255).astype(np.uint8)
    y0, x0 = next((y, x) for y in range(600, 900, 7) for x in range(300, 700, 7)          # หาแพตช์ที่มีลวดลาย
                  if 25 < train[y - 1:y + 2, x - 1:x + 2, 1].std() < 60 and 40 < train[y, x, 1] < 215)
    patch = noisy[y0 - 1:y0 + 2, x0 - 1:x0 + 2, 1].astype(float)
    d = load("10_learn_kernel_k7.json")["denoise"]["taj_noisy_a.png"]["metrics"]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8), gridspec_kw={"width_ratios": [1, 2.2, 0.6, 1.5]})
    grid(ax[0], patch, "X: noisy 3x3 patch\n(from a training image)")
    grid(ax[1], patch.reshape(1, -1), "one row of X = the patch flattened\n(9 features here; the lab uses 7x7 = 49)")
    grid(ax[2], np.array([[float(train[y0, x0, 1])]]), "y: clean\ncentre pixel")
    names = ["gauss3", "ridge_s20", "ridge_leak"]
    vals = [d[n]["psnr"] for n in names]
    ax[3].bar(["Gaussian 3x3", "ridge kernel trained\non OTHER images", "ridge kernel trained\non the TEST image"], vals,
              color=["gray", "#1f77b4", "#d62728"])
    for i, v in enumerate(vals):
        ax[3].text(i, v + 0.03, f"{v:.2f}", ha="center")
    ax[3].set_ylim(26.8, 28.4)
    ax[3].set_ylabel("PSNR on Taj_Mahal (dB)")
    ax[3].set_title("leakage inflates the score")
    ax[3].tick_params(axis="x", labelsize=8)
    save("t15_ml_setup.png")


def t16_kernels():
    d = load("10_learn_kernel_k7.json")
    names = (("ridge, train sigma 10", "ridge_s10"), ("ridge, train sigma 20", "ridge_s20"), ("ridge, train sigma 40", "ridge_s40"),
             ("lasso, train sigma 20", "lasso_s20"), ("ridge, trained on blur + noise", "ridge_deblur"))
    items = [(n, np.array(d["kernels"][key]["weights"])) for n, key in names]
    fig, ax = plt.subplots(1, 5, figsize=(18, 3.9))
    for a, (n, k) in zip(ax, items):
        v = np.abs(k).max()
        a.imshow(k, cmap="RdBu_r", vmin=-v, vmax=v)
        for (i, j), w in np.ndenumerate(k):
            a.text(j, i, f"{w:.2f}", ha="center", va="center", fontsize=6)
        a.set_title(f"{n}\ncentre {k[3, 3]:.2f}   sum {k.sum():.2f}   min {k.min():.2f}", fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
    save("t16_kernels.png")


def t17_blindspot():
    files = [("sigma 10", "11_taj_noisy_s10.json"), ("sigma 20", "11_taj_noisy_a.json"),
             ("sigma 40", "11_taj_noisy_s40.json"), ("correlated noise", "11_taj_noisy_corr.json")]
    ds = [load(f) for _, f in files]
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.9), gridspec_kw={"width_ratios": [0.8, 1.6, 1]})
    m = np.ones((7, 7))
    m[3, 3] = 0
    ax[0].imshow(m, cmap="gray", vmin=-0.5, vmax=1.5)
    ax[0].text(3, 3, "?", color="white", ha="center", va="center", fontsize=16)
    ax[0].set_title("input: 48 neighbours\ntarget: the hidden centre (noisy)", fontsize=9)
    ax[0].set_xticks(np.arange(-.5, 7))
    ax[0].set_yticks(np.arange(-.5, 7))
    ax[0].set_xticklabels([])
    ax[0].set_yticklabels([])
    ax[0].grid(color="gray", lw=0.6)
    ax[0].tick_params(length=0)
    w = 0.27
    for i, (key, lab, c) in enumerate((("before", "before", "gray"), ("gauss5", "Gaussian 5x5", "#ff7f0e"),
                                       ("blind_spot", "blind-spot ridge 7x7", "#1f77b4"))):
        ax[1].bar(np.arange(4) + (i - 1) * w, [d["metrics"][key]["psnr"] for d in ds], w, label=lab, color=c)
    ax[1].set_xticks(range(4))
    ax[1].set_xticklabels([n for n, _ in files])
    ax[1].set_ylim(15, 31)
    ax[1].set_ylabel("PSNR (dB)")
    ax[1].legend(fontsize=8)
    ax[1].set_title("trained on the noisy image only")
    ax[2].bar([n for n, _ in files], [d["noise_corr_horizontal"] for d in ds], color=["#1f77b4"] * 3 + ["#d62728"])
    ax[2].set_title("correlation of the noise between\nneighbouring pixels", fontsize=9)
    ax[2].tick_params(axis="x", labelsize=8)
    save("t17_blindspot.png")


def t18_trees():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 10, 400))
    truth = np.where(x < 4, 60, np.where(x < 7, 180, 110)).astype(float)
    y = truth + rng.normal(0, 20, x.size)
    X = x[:, None]
    xs = np.linspace(0, 10, 500)[:, None]
    models = [("linear regression: one straight line", LinearRegression()),
              ("one tree, depth 2: 4 flat pieces", DecisionTreeRegressor(max_depth=2)),
              ("gradient boosting: 100 small trees added up", HistGradientBoostingRegressor(max_iter=100, max_depth=2, random_state=0))]
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
    for a, (t, m) in zip(ax, models):
        m.fit(X, y)
        rmse = np.sqrt(np.mean((m.predict(X) - truth) ** 2))
        a.plot(x, y, ".", color="lightgray", ms=4, label="noisy samples")
        a.plot(x, truth, "k:", label="truth")
        a.plot(xs, m.predict(xs), color="#d62728", label="prediction")
        a.set_title(f"{t}\nRMSE to truth = {rmse:.1f}", fontsize=9)
        a.legend(fontsize=7)
    save("t18_trees.png")


def t19_pca():
    from sklearn.decomposition import PCA
    parts = []
    for f in ("Karate01.jpg", "coffee_view.jpeg", "scan.jpeg", "house.jpg"):
        g = cv2.cvtColor(cv2.imread(os.path.join(IMG, f)), cv2.COLOR_BGR2GRAY)
        p = np.lib.stride_tricks.sliding_window_view(g, (8, 8))[::7, ::7].reshape(-1, 64).astype(np.float32)
        parts.append(p - p.mean(1, keepdims=True))
    pca = PCA(64).fit(np.vstack(parts))
    var = pca.explained_variance_
    fig = plt.figure(figsize=(17, 3.9))
    gs = fig.add_gridspec(2, 8, width_ratios=[1, 1, 1, 1, 0.3, 2.2, 0.3, 2.2])
    for i in range(8):
        a = fig.add_subplot(gs[i // 4, i % 4])
        a.imshow(pca.components_[i].reshape(8, 8), cmap="gray")
        a.axis("off")
        a.set_title(f"#{i + 1}: {pca.explained_variance_ratio_[i]:.1%}", fontsize=8)
    a = fig.add_subplot(gs[:, 5])
    a.plot(range(1, 65), np.cumsum(pca.explained_variance_ratio_), "o-", ms=3)
    a.set_xlabel("number of components")
    a.set_ylabel("share of patch variance")
    a.set_title("a few components describe most patches", fontsize=9)
    a = fig.add_subplot(gs[:, 7])
    for s in (10, 20, 40):
        a.semilogx(range(1, 65), var / (var + s ** 2), label=f"noise sigma {s}")
    a.set_xlabel("component")
    a.set_ylabel("shrink factor var / (var + sigma^2)")
    a.legend(fontsize=8)
    a.set_title("weak components are shrunk towards 0", fontsize=9)
    plt.savefig(os.path.join(OUT, "t19_pca.png"), bbox_inches="tight", facecolor="white")
    plt.close()
    print("saved t19_pca.png")


def t20_classification():
    d = load("13_noise_doctor.json")
    cm = np.array(d["confusion_matrix"])
    e = load("16_edges_n25.json")["test"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.3), gridspec_kw={"width_ratios": [1.1, 0.9, 1.5]})
    ax[0].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax[0].text(j, i, str(v), ha="center", va="center", color="white" if v > 100 else "black")
    ax[0].set_xticks(range(5))
    ax[0].set_yticks(range(5))
    ax[0].set_xticklabels(d["classes"], rotation=20, fontsize=8)
    ax[0].set_yticklabels(d["classes"], fontsize=8)
    ax[0].set_xlabel("predicted")
    ax[0].set_ylabel("true")
    ax[0].set_title(f"confusion matrix (accuracy {d['accuracy']:.3f})")
    ax[1].axis("off")
    ax[1].text(0, 0.5, "for one class (edge / not edge):\n\nTP = predicted edge, is edge\nFP = predicted edge, is not\n"
               "FN = missed edge\n\nprecision = TP / (TP + FP)\nrecall    = TP / (TP + FN)\nF1 = 2 P R / (P + R)",
               fontsize=11, va="center", family="monospace")
    names = list(e)
    short = ["Sobel,\nno blur", "Sobel after\nGaussian 1", "Sobel after\nGaussian 2", "logistic\nregression", "gradient\nboosting"]
    w = 0.27
    for i, (k, c) in enumerate((("precision", "#1f77b4"), ("recall", "#ff7f0e"), ("F1", "#2ca02c"))):
        ax[2].bar(np.arange(len(names)) + (i - 1) * w, [e[n][k.lower()] for n in names], w, label=k, color=c)
    ax[2].set_xticks(range(len(names)))
    ax[2].set_xticklabels(short, fontsize=8)
    ax[2].legend(fontsize=8)
    ax[2].set_title("edge detectors on noisy scenes (noise sigma 25)")
    save("t20_classification.png")


def t21_bayes():
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    def f(h):
        return cv2.PSNR(TAJ, cv2.fastNlMeansDenoisingColored(A, None, float(h), 15.0, 7, 21))

    xs = np.linspace(2, 40, 200)
    truth_x = np.linspace(2, 40, 39)
    truth = [f(h) for h in truth_x]
    obs = [2.0, 12.0, 21.0, 30.0, 40.0]
    fig, ax = plt.subplots(2, 2, figsize=(15, 6.2), gridspec_kw={"height_ratios": [2.4, 1]}, sharex=True)
    for col, extra in enumerate((0, 3)):
        for step in range(extra + 1):
            ys = [f(h) for h in obs]
            kernel = ConstantKernel(1.0) * Matern(0.3, nu=2.5) + WhiteKernel(1e-4, (1e-8, 1e-2))
            gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=3, random_state=0)
            gp.fit((np.array(obs)[:, None] - 2) / 38, ys)
            mu, sd = gp.predict((xs[:, None] - 2) / 38, return_std=True)
            z = (mu - max(ys)) / np.maximum(sd, 1e-9)
            ei = (mu - max(ys)) * norm.cdf(z) + sd * norm.pdf(z)
            nxt = float(xs[int(ei.argmax())])
            if step < extra:
                obs.append(nxt)
        a = ax[0, col]
        a.plot(truth_x, truth, "k:", label="true PSNR (unknown)")
        a.plot(xs, mu, color="#1f77b4", label="GP mean")
        a.fill_between(xs, mu - 2 * sd, mu + 2 * sd, color="#1f77b4", alpha=0.2, label="mean ± 2 std (uncertainty)")
        a.plot(obs, ys, "o", color="#d62728", label=f"{len(obs)} evaluations")
        a.axvline(nxt, color="green", ls="--")
        a.legend(fontsize=8)
        a.set_ylabel("PSNR (dB)")
        a.set_title(f"after {len(obs)} evaluations: best so far {max(ys):.2f} dB (true maximum {max(truth):.2f})", fontsize=10)
        ax[1, col].plot(xs, ei, color="green")
        ax[1, col].axvline(nxt, color="green", ls="--")
        ax[1, col].set_ylabel("expected\nimprovement")
        ax[1, col].set_xlabel("h of non-local means (hColor = 15); dashed = next point")
        print(f"   t21: after {len(obs)} evaluations best {max(ys):.2f}, next h = {nxt:.1f}, true max {max(truth):.2f}")
    save("t21_bayes.png")


def t22_blind():
    fig, ax = plt.subplots(1, 3, figsize=(17, 3.9))
    for a, (f, true) in zip(ax, (("15_taj_blur.json", 2), ("15_taj_blur_s3.json", 3), ("15_taj_blur_noise.json", 1))):
        d = load(f)
        grid_s = [r["sigma"] for r in d["sweep"]]
        a.plot(grid_s, [r["cost"] for r in d["sweep"]], "o-", color="#1f77b4")
        a.axvline(d["sharpness"]["sigma"], color="#1f77b4", ls="--")
        a.axvline(true, color="k", ls=":")
        a.set_xlabel("assumed PSF sigma")
        a.set_ylabel("sharpness cost L1 / L2 (blue)")
        b = a.twinx()
        b.plot(grid_s, [r["psnr"] for r in d["sweep"]], "s-", color="#d62728", ms=3)
        b.set_ylabel("PSNR (red)")
        a.set_title(f"{d['blurred']}: true sigma {true} (dotted), estimated {d['sharpness']['sigma']:.2f} (dashed)", fontsize=9)
    save("t22_blind.png")


FIGURES = (t1_conv, t2_noise, t3_metrics, t4_linear, t5_median, t6_bilateral, t7_deriv, t8_unsharp, t9_order,
           t10_nonlocal, t11_search, t12_frequency, t13_psf, t14_deconv, t15_ml_setup, t16_kernels, t17_blindspot,
           t18_trees, t19_pca, t20_classification, t21_bayes, t22_blind)

if __name__ == "__main__":
    import sys
    want = sys.argv[1:]                                         # ระบุชื่อบางภาพได้ เช่น t21_bayes · ไม่ระบุ = ทำทุกภาพ
    for fn in FIGURES:
        if not want or fn.__name__ in want:
            fn()

