#!/usr/bin/env python3
"""ตารางสรุปท้ายส่วน C: ตัวนับลูกบอลทุกแบบของ LAB บนภาพลูกบอล 6 ภาพ เทียบกันด้วยโค้ดชุดเดียว

  python tools/compare_counters.py        # รันใน container ที่โฟลเดอร์ week02/lab1_color/02_lab → results/summary_counters.json

สคริปต์นี้เรียกฟังก์ชันจากโค้ดของการรันจริงใน code_reference/ โดยตรง (ขั้นที่ 4, 5, 8, 9, 11) ค่าทุกค่าจึงเท่ากับที่ใช้ในแต่ละขั้น
ขั้นที่ 3 (erosion) และขั้นที่ 10 (ปรับเทียบสี) เขียนย่อไว้ในไฟล์นี้ เพราะสคริปต์ของ 2 ขั้นนั้นไม่ได้แยกเป็นฟังก์ชันที่เรียกใช้ซ้ำได้
แถว "เฉลยของขั้นที่ 18" ใช้ code_reference/count_balls_twolights.py ซึ่งเป็นโค้ดของผู้สอน
วัด: ผลรวม · จำนวนสีที่นับถูก (จาก 6) · เวลาเฉลี่ยต่อภาพ
k-means และ Gaussian mixture ไม่ตั้งชื่อสี จึงเทียบจำนวนที่เรียงแล้วกับเฉลยที่เรียงแล้ว
การปรับเทียบสี (ขั้นที่ 10) ต้องมีแผ่นสีในภาพ จึงวัดกับ data/game0_chart.png ภาพเดียว
"""
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

LAB_DIR = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True                                                         # ไม่ทิ้ง __pycache__ ไว้ใน code_reference
sys.path.insert(0, str(LAB_DIR / "code_reference"))
import cluster_colors as cc                                                            # ขั้นที่ 5
import count_balls_dt as dt                                                            # ขั้นที่ 4: COLORS, color_mask, find_peaks
import count_balls_twolights as two                                                    # เฉลยของโจทย์ท้าทาย (โค้ดของผู้สอน)
import hue_mixture as hm                                                               # ขั้นที่ 9
import illumination_gp as ig                                                           # ขั้นที่ 8
import synth_train as st                                                               # ขั้นที่ 11

NAMES = list(dt.TRUTH)
ANSWER = dt.TRUTH
REAL = st.REAL_IMAGES


def read(name):
    return cv2.imread(str(st.find_real_image(name)), cv2.IMREAD_COLOR)


def hue_masks(panel):
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    return {name: dt.color_mask(hsv, cfg["h"]) for name, cfg in dt.COLORS.items()}


def fixed_erosion(name):                                                              # ขั้นที่ 3 (kernel 25) เขียนย่อ
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    return {n: cv2.connectedComponents(cv2.erode(m, kernel), connectivity=8)[0] - 1 for n, m in hue_masks(read(name)[:dt.PANEL_ROWS]).items()}


def fixed_dt(name):                                                                   # ขั้นที่ 4 (หน้าต่าง 61 บนภาพที่ไม่เบลอ)
    return {n: len(dt.find_peaks(m, 61)[2]) for n, m in hue_masks(read(name)[:dt.PANEL_ROWS]).items()}


def cluster(name, kind):                                                              # ขั้นที่ 5 (ระนาบ a*–b* K = 6)
    panel = cv2.GaussianBlur(read(name)[:cc.PANEL_ROWS], (5, 5), 0)
    h, w = panel.shape[:2]
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    ball_idx = np.flatnonzero(((hsv[:, :, 1] >= cc.S_MIN) & (hsv[:, :, 2] >= cc.V_MIN)).ravel())
    if len(ball_idx) < cc.N_SAMPLE:
        return [0] * 6
    ab = cv2.cvtColor(panel.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab).reshape(-1, 3)[ball_idx][:, 1:].astype(np.float64)
    sample = np.random.default_rng(cc.SEED).choice(len(ball_idx), size=cc.N_SAMPLE, replace=False)
    model = (KMeans(n_clusters=6, n_init=10, random_state=cc.SEED) if kind == "kmeans"
             else GaussianMixture(n_components=6, covariance_type="full", n_init=3, random_state=cc.SEED)).fit(ab[sample])
    return sorted(cc.count_balls_per_cluster(model.predict(ab), ball_idx, (h, w), 6)[0])


def gp_fixed(name):                                                                   # ขั้นที่ 8: หารสนามแสงของ GP แล้วนับด้วยช่วง HSV ตายตัว
    panel = cv2.GaussianBlur(read(name), (ig.BLUR, ig.BLUR), 0)[:ig.PANEL_ROWS]
    v = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)[:, :, 2]
    points, values = ig.sample_light(v)
    return ig.count_balls(ig.divide_light(panel, ig.fit_gp(points, values, v.shape)[0]))


def gp_von_mises(name):                                                               # ขั้นที่ 9: ทั้งขั้นอยู่ใน process_image
    with contextlib.redirect_stdout(io.StringIO()):
        return hm.process_image(st.find_real_image(name))["von_mises"]["counts"]


def challenge(name):
    return two.count(st.find_real_image(name))[0]


def summarise(counts):
    if isinstance(counts, dict):
        right = sum(counts[n] == ANSWER[n] for n in NAMES); total = sum(counts.values())
    else:
        right = sum(a == b for a, b in zip(counts, sorted(ANSWER.values()))); total = sum(counts)
    return {"total": int(total), "colours_right": int(right)}


def main():
    panels = st.load_real_panels()
    X, y, _ = st.sample_scenes(st.TRAIN_SCENES, st.SEED)
    t = time.time(); model = st.make_models()["extra_trees"].fit(X, y); train_seconds = time.time() - t

    def synth_model(name):                                                            # ขั้นที่ 11 (เวลารวมการคำนวณ feature ของภาพด้วย เพื่อเทียบกับวิธีอื่นได้)
        return st.count_class_map(st.predict_class_map(model, st.compute_features(panels[name][0])))[0]

    methods = {"3 · fixed HSV + erosion 25": fixed_erosion, "4 · fixed HSV + distance transform": fixed_dt,
               "5 · k-means (a*, b*) + distance transform": lambda n: cluster(n, "kmeans"), "5 · Gaussian mixture (a*, b*) + distance transform": lambda n: cluster(n, "gmm"),
               "8 · GP flat-field + fixed HSV": gp_fixed, "9 · GP flat-field + von Mises mixture": gp_von_mises,
               "challenge solution · per-channel GP flat-field + von Mises": challenge, "11 · ExtraTrees trained on synthetic scenes": synth_model}
    report = {"images": list(REAL), "synthetic_training_seconds": round(train_seconds, 2), "methods": {}}
    for label, fn in methods.items():
        rows, seconds = {}, []
        for image in REAL:
            t = time.time()
            counts = fn(image)
            seconds.append(time.time() - t)
            rows[image] = {**summarise(counts), "counts": counts if isinstance(counts, list) else {k: int(v) for k, v in counts.items()}}
        report["methods"][label] = {"images": rows, "images_all_right": sum(r["colours_right"] == 6 for r in rows.values()), "mean_seconds": round(float(np.mean(seconds)), 2)}
        print(f"{label:58s} " + " ".join(f"{r['total']:3d}({r['colours_right']}/6)" for r in rows.values()) + f"   ถูกทุกสี {report['methods'][label]['images_all_right']}/6 ภาพ · {np.mean(seconds):.2f} วินาทีต่อภาพ")

    # ขั้นที่ 10: ปรับเทียบสีด้วย polynomial ดีกรี 3 แล้วนับด้วยช่วง HSV ตายตัว (ภาพที่มีแผ่นสีภาพเดียว) เขียนย่อ
    chart = cv2.imread(str(LAB_DIR / "data" / "game0_chart.png"))
    patches = json.loads((LAB_DIR / "data" / "chart.json").read_text())["patches"]
    t = time.time()
    seen = np.array([chart[p["row"] + 8:p["row"] + p["size"] - 8, p["col"] + 8:p["col"] + p["size"] - 8].reshape(-1, 3).mean(0) for p in patches]) / 255
    true = np.array([p["bgr"] for p in patches]) / 255.0
    train = np.arange(24) % 4 != 3
    poly = make_pipeline(PolynomialFeatures(3), LinearRegression()).fit(seen[train], true[train])
    fixed = np.clip(poly.predict(chart[:800].reshape(-1, 3) / 255.0) * 255, 0, 255).astype(np.uint8).reshape(800, -1, 3)

    def count_fixed(panel):
        return {n: len(dt.find_peaks(m, 61)[2]) for n, m in hue_masks(panel).items()}

    report["calibration_chart_image"] = {**summarise(count_fixed(fixed)), "seconds": round(time.time() - t, 2), "uncorrected": summarise(count_fixed(chart[:800]))}
    print("10 · colour calibration (polynomial 3) + fixed HSV บน game0_chart.png:", report["calibration_chart_image"])
    (LAB_DIR / "results" / "summary_counters.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
