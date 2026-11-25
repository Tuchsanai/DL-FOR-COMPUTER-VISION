#!/usr/bin/env python3
"""ตัวอย่างเฉลยของขั้นที่ 18 (โจทย์ท้าทาย): นับลูกบอลใต้ไฟ 2 ดวงคนละสี ด้วยโค้ดชุดเดียวที่ใช้ได้กับทุกภาพ

  python code_reference/count_balls_twolights.py challenge/game0_twolights.jpg game0.jpg data/game0_dim.jpg data/game0_warm.jpg data/game0_shadow.jpg data/game0_spot.jpg
  (รันใน container ที่โฟลเดอร์ week02/lab1_color/02_lab)

แนวคิด (เลขข้อ = หัวข้อทฤษฎีใน 01_theory/README.md)
  ข้อ 3   ค่าที่กล้องเห็น = สีของวัตถุ × แสง คิดแยกช่องสี → ถ้าสีของแสงต่างกันในแต่ละบริเวณ ต้องประมาณสนามแสง "แยกช่อง B, G, R"
  ข้อ 16  white patch: จุดแสงสะท้อนบนลูกบอลเป็นสีขาว ค่า B, G, R ของจุดนั้นคือสีของแสงในบริเวณนั้น
  ข้อ 17  Gaussian process ทำสนามแสงของแต่ละช่องสีให้เรียบจากตัวอย่างที่มี noise
  ข้อ 15  หลังหารสนามแสงแล้ว Hue กลับมาที่เดิม จึงจัดกลุ่มด้วย von Mises mixture และนับแบบขั้นที่ 9 ได้
ต่างจากขั้นที่ 9 สามจุด: ประมาณสนามแสง 3 ช่องแทน V ช่องเดียว · ใช้ช่อง 160×160 กับเปอร์เซ็นไทล์ 99.9 เพื่อให้ตัวอย่างมาจากจุดแสงสะท้อนจริง ๆ
แม้ในช่องสีที่ลูกบอลสีนั้นมีค่าต่ำ · เกณฑ์ V ของพิกเซลลูกบอลเป็น 120 เพราะพื้นหลังสีน้ำเงินเข้มสว่างขึ้นหลังหาร
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.special import i0e
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

LAB_DIR = Path(__file__).resolve().parent.parent
IMAGES = LAB_DIR.parent.parent.parent / "images"
NAMES = ["red", "yellow", "green", "cyan", "blue", "purple"]
ANSWER = {"red": 33, "yellow": 40, "green": 18, "cyan": 14, "blue": 26, "purple": 19}
CELL, PERCENTILE, V_MIN, WINDOW, MIN_DIST = 160, 99.9, 120, 61, 8
THETA = (np.arange(180) + 0.5) * 2 * np.pi / 180


def gp_field(channel):
    H, W = channel.shape
    s = np.array([(x + CELL / 2, y + CELL / 2, np.percentile(channel[y:y + CELL, x:x + CELL], PERCENTILE)) for y in range(0, H, CELL) for x in range(0, W, CELL)])
    gp = GaussianProcessRegressor(ConstantKernel(1.0) * RBF(0.3, (0.2, 5.0)) + WhiteKernel(0.01), normalize_y=True, random_state=0).fit(s[:, :2] / 1000, s[:, 2] / 255)
    gy, gx = np.mgrid[0:H:8, 0:W:8]
    f = cv2.resize(gp.predict(np.c_[gx.ravel(), gy.ravel()] / 1000).reshape(gy.shape).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(f, 0.02, None)


def vm_logpdf(theta, mu, kappa):
    return kappa * np.cos(theta - mu) - np.log(2 * np.pi) - (np.log(i0e(kappa)) + kappa)


def von_mises_mixture(hist, k=6, iters=200):
    h, mu = hist.copy(), []
    for _ in range(k):
        j = int(np.argmax(h)); mu.append(THETA[j])
        h[np.abs(np.angle(np.exp(1j * (THETA - THETA[j])))) < 0.35] = 0
    mu, kappa, pi = np.array(mu), np.full(k, 20.0), np.full(k, 1 / k)
    for _ in range(iters):
        logp = np.log(pi)[None] + vm_logpdf(THETA[:, None], mu[None], kappa[None])
        r = np.exp(logp - logp.max(1, keepdims=True)); r = r / r.sum(1, keepdims=True) * hist[:, None]
        nk = r.sum(0) + 1e-9
        C, S = (r * np.cos(THETA)[:, None]).sum(0), (r * np.sin(THETA)[:, None]).sum(0)
        mu = np.arctan2(S, C); rbar = np.clip(np.hypot(C, S) / nk, 1e-6, 0.9999)
        kappa = np.clip(rbar * (2 - rbar ** 2) / (1 - rbar ** 2), 0.5, 500); pi = nk / nk.sum()
    lut = (np.log(pi)[None] + vm_logpdf(THETA[:, None], mu[None], kappa[None])).argmax(1)
    return mu % (2 * np.pi) * 180 / (2 * np.pi), lut


def count(path):
    panel = cv2.GaussianBlur(cv2.imread(str(path))[:800], (5, 5), 0)
    flat = np.dstack([panel[..., c] / gp_field(panel[..., c]) for c in range(3)])        # หารสนามแสงแยกช่อง B, G, R = แก้ทั้งความสว่างและสีของแสง
    hsv = cv2.cvtColor(np.clip(flat, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    ball = (hsv[..., 1] >= 90) & (hsv[..., 2] >= V_MIN)
    hue, lut = von_mises_mixture(np.bincount(hsv[..., 0][ball], minlength=180).astype(float))
    red = int(np.argmin(np.minimum(hue, 180 - hue)))
    order = sorted(range(6), key=lambda i: -1 if i == red else (hue[i] - hue[red]) % 180)
    counts = {}
    for name, g in zip(NAMES, order):
        mask = ((lut[hsv[..., 0]] == g) & ball).astype(np.uint8)
        dist = cv2.GaussianBlur(cv2.distanceTransform(mask, cv2.DIST_L2, 5), (0, 0), 2)
        peak = (cv2.dilate(dist, np.ones((WINDOW, WINDOW), np.uint8)) == dist) & (dist > MIN_DIST)
        counts[name] = cv2.connectedComponents(peak.astype(np.uint8))[0] - 1
    return counts, np.round(hue[order]).astype(int).tolist()


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        path = Path(arg) if Path(arg).is_file() else IMAGES / arg
        counts, hues = count(path)
        print(f"{path.name:22s} รวม {sum(counts.values())}  {'ตรงเฉลยทุกสี' if counts == ANSWER else 'ไม่ตรง ' + str(counts)}  Hue ของ 6 กลุ่ม {hues}")
