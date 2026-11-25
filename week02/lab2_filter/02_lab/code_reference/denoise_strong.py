"""ขั้นที่ 6: ค้นหาค่าของ bilateral อัตโนมัติ และลอง non-local means / BM3D

วิธีรัน (ใน container deep_vision_5090_vllm ที่โฟลเดอร์ week02/lab2_filter/02_lab):
    python code/denoise_strong.py <ภาพที่มี noise> <ภาพต้นฉบับ>
ตัวอย่าง:
    python code/denoise_strong.py data/taj_noisy_a.png ../../../images/Taj_Mahal.jpg
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity

LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab2_filter/02_lab
REPO_DIR = Path(__file__).resolve().parents[4]     # โฟลเดอร์รีโป
OUT_DIR = LAB_DIR / "results"

# ---------- ค่าที่จะลอง ----------
BIL_D = [5, 9, 13]
BIL_SIGMA_COLOR = [30, 50, 75, 100]
BIL_SIGMA_SPACE = [2, 5, 50]
BIL_REFERENCE = (9, 50, 50)                        # bilateral ของขั้นที่ 3 (d, sigmaColor, sigmaSpace)
NLM_H = [4, 6, 8, 10, 12, 15, 20]
NLM_PATCH, NLM_SEARCH = 7, 21
BM3D_H = [10, 15, 20, 25, 30]
SKY = (slice(20, 80), slice(20, 120))              # บริเวณท้องฟ้า: แถว 20-79 คอลัมน์ 20-119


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


def bm3d_color(img, h):
    """BM3D ทีละช่องสี (cv2.xphoto.bm3dDenoising รับภาพช่องเดียว)"""
    channels = [cv2.xphoto.bm3dDenoising(ch, h=float(h)) for ch in cv2.split(img)]
    return cv2.merge(channels)


def label(img, text):
    bar = np.zeros((30, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, text, (4, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    parser = argparse.ArgumentParser(description="grid search bilateral + NLM + BM3D")
    parser.add_argument("noisy", help="ไฟล์ภาพที่มี noise")
    parser.add_argument("original", help="ไฟล์ภาพต้นฉบับ")
    args = parser.parse_args()

    noisy_path = find_file(args.noisy)
    orig_path = find_file(args.original)
    noisy = read_color(noisy_path)
    orig = read_color(orig_path)
    if noisy.shape != orig.shape:
        raise ValueError(f"ขนาดภาพไม่เท่ากัน: {noisy.shape} / {orig.shape}")

    outputs = {}                                    # เก็บภาพผลของทุกค่าที่ลอง (ไว้ทำภาพซูม)

    def run(method, params, func):
        """รันตัวกรอง 1 ครั้ง จับเวลา วัด PSNR / SSIM แล้วคืน dict ของผล"""
        t0 = time.perf_counter()
        out = func()
        seconds = time.perf_counter() - t0          # จับเฉพาะเวลาของตัวกรอง ไม่รวมเวลาวัดผล
        psnr = float(cv2.PSNR(orig, out))
        ssim = float(structural_similarity(orig, out, channel_axis=2, data_range=255))
        key = f"{method} " + " ".join(f"{k}={v}" for k, v in params.items())
        outputs[key] = out
        print(f"{key:<48} PSNR {psnr:8.4f} dB   SSIM {ssim:.4f}   {seconds:8.3f} s", flush=True)
        return {"method": method, **params, "psnr": round(psnr, 4), "ssim": round(ssim, 4),
                "seconds": round(seconds, 4), "key": key}

    psnr0 = float(cv2.PSNR(orig, noisy))
    ssim0 = float(structural_similarity(orig, noisy, channel_axis=2, data_range=255))
    print(f"ภาพ noise: {noisy_path.name}   ภาพต้นฉบับ: {orig_path.name}   ขนาดภาพ {orig.shape}")
    print(f"ก่อนกรอง: PSNR {psnr0:.4f} dB   SSIM {ssim0:.4f}")

    # ---------- 2) bilateral: จุดเทียบของขั้นที่ 3 + grid search 36 ชุด ----------
    print("\n--- bilateral: จุดเทียบของขั้นที่ 3 ---")
    d, sc, ss = BIL_REFERENCE
    bil_ref = run("bilateral_step3", {"d": d, "sigmaColor": sc, "sigmaSpace": ss},
                  lambda: cv2.bilateralFilter(noisy, d, sc, ss))

    print("\n--- bilateral: grid search 36 ชุด ---")
    bil_rows = []
    for d, sc, ss in itertools.product(BIL_D, BIL_SIGMA_COLOR, BIL_SIGMA_SPACE):
        bil_rows.append(run("bilateral", {"d": d, "sigmaColor": sc, "sigmaSpace": ss},
                            lambda d=d, sc=sc, ss=ss: cv2.bilateralFilter(noisy, d, sc, ss)))

    # ---------- 3) non-local means ----------
    print("\n--- non-local means (แพตช์ 7 หน้าต่างค้นหา 21) ---")
    nlm_rows = []
    for h in NLM_H:
        nlm_rows.append(run("nlm", {"h": h, "hColor": h},
                            lambda h=h: cv2.fastNlMeansDenoisingColored(noisy, None, h, h, NLM_PATCH, NLM_SEARCH)))

    # ---------- 4) BM3D ----------
    print("\n--- BM3D (ทีละช่องสี) ---")
    bm3d_rows = []
    for h in BM3D_H:
        bm3d_rows.append(run("bm3d", {"h": h}, lambda h=h: bm3d_color(noisy, h)))

    # ---------- 5) ประมาณ sigma จากท้องฟ้า (ไม่ใช้ภาพต้นฉบับ) แล้วใช้เป็น h ของ BM3D ----------
    sky = noisy[SKY]
    sky_std = [float(sky[:, :, c].std()) for c in range(3)]         # ลำดับ B, G, R
    sigma_est = float(np.mean(sky_std))
    print(f"\nบริเวณท้องฟ้า (แถว 20-79 คอลัมน์ 20-119): std ต่อช่อง B, G, R = "
          f"{sky_std[0]:.4f}, {sky_std[1]:.4f}, {sky_std[2]:.4f}   เฉลี่ย = {sigma_est:.4f}")
    print("--- BM3D ใช้ h = sigma ที่ประมาณได้ ---")
    bm3d_est = run("bm3d_sigma_est", {"h": round(sigma_est, 4)}, lambda: bm3d_color(noisy, sigma_est))

    # ---------- สรุปค่าที่ดีที่สุดของแต่ละวิธี (เลือกจาก PSNR สูงสุด) ----------
    best = {
        "bilateral": max(bil_rows, key=lambda r: r["psnr"]),
        "nlm": max(nlm_rows, key=lambda r: r["psnr"]),
        "bm3d": max(bm3d_rows, key=lambda r: r["psnr"]),
    }
    print("\n=== ค่าที่ดีที่สุดของแต่ละวิธี (PSNR สูงสุด) ===")
    print(f"{'ก่อนกรอง':<48} PSNR {psnr0:8.4f} dB   SSIM {ssim0:.4f}")
    for r in [bil_ref, best["bilateral"], best["nlm"], best["bm3d"], bm3d_est]:
        print(f"{r['key']:<48} PSNR {r['psnr']:8.4f} dB   SSIM {r['ssim']:.4f}   {r['seconds']:8.3f} s")

    # ---------- 6) เก็บผล ----------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = f"6_{noisy_path.stem}"

    # json ของทุกค่าที่ลอง
    result = {
        "noisy_image": noisy_path.name,
        "original_image": orig_path.name,
        "noisy": {"psnr": round(psnr0, 4), "ssim": round(ssim0, 4)},
        "bilateral_step3": bil_ref,
        "bilateral_grid": bil_rows,
        "nlm": nlm_rows,
        "bm3d": bm3d_rows,
        "sigma_estimate": {"region": "rows 20-79, cols 20-119", "std_bgr": [round(s, 4) for s in sky_std],
                           "sigma": round(sigma_est, 4)},
        "bm3d_sigma_est": bm3d_est,
        "best": best,
    }
    json_path = OUT_DIR / f"{base}.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # กราฟ PSNR ตามค่าที่ค้นหา
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    ax = axes[0]
    styles = {2: ":", 5: "--", 50: "-"}
    colors = {5: "tab:blue", 9: "tab:orange", 13: "tab:green"}
    for d, ss in itertools.product(BIL_D, BIL_SIGMA_SPACE):
        ys = [r["psnr"] for r in bil_rows if r["d"] == d and r["sigmaSpace"] == ss]
        ax.plot(BIL_SIGMA_COLOR, ys, marker="o", linestyle=styles[ss], color=colors[d],
                label=f"d={d}, sigmaSpace={ss}")
    ax.plot([BIL_REFERENCE[1]], [bil_ref["psnr"]], marker="*", markersize=16, color="red",
            linestyle="none", label="step 3 (d=9, 50, 50)")
    ax.set_title("bilateral: grid search (36 settings)")
    ax.set_xlabel("sigmaColor")
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1]
    ax.plot(NLM_H, [r["psnr"] for r in nlm_rows], marker="o", color="tab:purple")
    ax.set_title("non-local means (patch 7, search 21)")
    ax.set_xlabel("h = hColor")

    ax = axes[2]
    ax.plot(BM3D_H, [r["psnr"] for r in bm3d_rows], marker="o", color="tab:red", label="BM3D")
    ax.plot([sigma_est], [bm3d_est["psnr"]], marker="*", markersize=16, color="black",
            linestyle="none", label=f"h = estimated sigma ({sigma_est:.2f})")
    ax.set_title("BM3D (per channel)")
    ax.set_xlabel("h")
    ax.legend()

    for ax in axes:
        ax.axhline(psnr0, color="gray", linestyle="-.", linewidth=1)
        ax.set_ylabel("PSNR (dB)")
        ax.grid(alpha=0.3)
    fig.suptitle(f"{noisy_path.name}: PSNR vs. searched parameter (gray line = noisy input {psnr0:.2f} dB)")
    fig.tight_layout()
    plot_path = OUT_DIR / f"{base}_psnr.png"
    fig.savefig(plot_path, dpi=110)
    plt.close(fig)

    # ภาพซูมกลางภาพ 200x200 ของค่าที่ดีที่สุดของแต่ละวิธี
    h_img, w_img = orig.shape[:2]
    size = 200
    r0, c0 = (h_img - size) // 2, (w_img - size) // 2

    def crop(x):
        return x[r0:r0 + size, c0:c0 + size]

    b, n, m = best["bilateral"], best["nlm"], best["bm3d"]
    tiles = [
        label(crop(orig), "original"),
        label(crop(noisy), f"noisy {psnr0:.2f}dB"),
        label(crop(outputs[bil_ref["key"]]), f"bil step3 {bil_ref['psnr']:.2f}dB"),
        label(crop(outputs[b["key"]]), f"bil {b['d']},{b['sigmaColor']},{b['sigmaSpace']} {b['psnr']:.2f}dB"),
        label(crop(outputs[n["key"]]), f"NLM h={n['h']} {n['psnr']:.2f}dB"),
        label(crop(outputs[m["key"]]), f"BM3D h={m['h']} {m['psnr']:.2f}dB"),
        label(crop(outputs[bm3d_est["key"]]), f"BM3D h={sigma_est:.1f} {bm3d_est['psnr']:.2f}dB"),
        np.zeros((size + 30, size, 3), dtype=np.uint8),             # ช่องว่างให้ครบ 2 แถว x 4 คอลัมน์
    ]
    grid = np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8])])
    grid = cv2.resize(grid, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    zoom_path = OUT_DIR / f"{base}_zoom.jpg"
    cv2.imwrite(str(zoom_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"\nบันทึก: {json_path}")
    print(f"บันทึก: {plot_path}")
    print(f"บันทึก: {zoom_path}")


if __name__ == "__main__":
    main()
