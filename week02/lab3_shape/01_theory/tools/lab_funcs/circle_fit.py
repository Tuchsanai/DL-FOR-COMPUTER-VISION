# ฟังก์ชันของผู้สอนที่ make_figures.py ใช้สร้างภาพประกอบทฤษฎี (เดิมอยู่ที่ 02_lab/code_reference) · โค้ดที่ AI เขียนในรอบจริงของ LAB อยู่ที่ 02_lab/code_reference
"""ขั้นที่ 14 — fit วงกลมจากจุดขอบที่มี outlier: least squares เทียบกับ RANSAC

วิธีรัน (จากโฟลเดอร์ week02/lab3_shape/02_lab · ต้องมี results/7_coins_color.csv จากขั้นที่ 7):
    python code/circle_fit.py --threshold 2
"""
import argparse
import csv
import json
import os
import warnings

import cv2
import numpy as np
from skimage.measure import CircleModel, ransac

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..", "..", "..", "02_lab")
RESULTS = os.path.join(LAB, "results")


def fit_ls(pts):
    """least squares: ใช้ทุกจุดเท่ากัน · คืน (cx, cy, r)"""
    m = CircleModel()
    m.estimate(pts)
    return tuple(float(v) for v in m.params)


def fit_ransac(pts, threshold, seed=0):
    """RANSAC: สุ่ม 3 จุด → วงกลม → นับจุดที่ห่างจากวงไม่เกิน threshold (inlier) ทำซ้ำ 500 รอบ เก็บวงที่มี inlier มากที่สุด แล้ว fit ใหม่ด้วย inlier"""
    model, inliers = ransac(pts, CircleModel, min_samples=3, residual_threshold=threshold, max_trials=500, rng=seed)
    return tuple(float(v) for v in model.params), inliers


def synthetic(outlier_fraction, rng, n=300):
    """จุดบนวงกลมที่รู้คำตอบ (ศูนย์กลาง 300, 260 รัศมี 90) มี noise sigma 1 · ส่วนที่เป็น outlier อยู่บนวงกลมข้างเคียงที่แตะกัน (รัศมี 60)"""
    n_out = int(n * outlier_fraction)
    t = rng.uniform(0, 2 * np.pi, n - n_out)
    good = np.c_[300 + 90 * np.cos(t), 260 + 90 * np.sin(t)] + rng.normal(0, 1, (n - n_out, 2))
    t2 = rng.uniform(np.pi * 0.5, np.pi * 1.5, n_out)                        # ครึ่งวงของเหรียญข้างเคียงที่หันเข้าหา
    bad = np.c_[450 + 60 * np.cos(t2), 260 + 60 * np.sin(t2)] + rng.normal(0, 1, (n_out, 2))
    return np.vstack([good, bad])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=2.0, help="ระยะสูงสุดจากวงกลมที่ยังนับเป็น inlier (พิกเซล)")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    report = {"threshold": args.threshold, "synthetic": [], "coins": []}

    # 1) ข้อมูลสังเคราะห์ที่รู้คำตอบ
    print("ข้อมูลสังเคราะห์ (จริง: ศูนย์กลาง 300, 260 รัศมี 90)  สัดส่วน outlier · ความผิดของรัศมี LS · RANSAC · สัดส่วน inlier ที่ RANSAC พบ")
    rng = np.random.default_rng(0)
    for frac in (0.0, 0.2, 0.4, 0.6):
        pts = synthetic(frac, rng)
        ls = fit_ls(pts)
        rs, inl = fit_ransac(pts, args.threshold)
        e_ls = (abs(ls[2] - 90), float(np.hypot(ls[0] - 300, ls[1] - 260)))
        e_rs = (abs(rs[2] - 90), float(np.hypot(rs[0] - 300, rs[1] - 260)))
        report["synthetic"].append({"outliers": frac, "ls_radius_err": round(e_ls[0], 2), "ls_center_err": round(e_ls[1], 2),
                                    "ransac_radius_err": round(e_rs[0], 2), "ransac_center_err": round(e_rs[1], 2), "inlier_fraction": round(float(inl.mean()), 3)})
        print(f"  {frac:.1f}   LS รัศมีผิด {e_ls[0]:6.2f} ศูนย์กลางผิด {e_ls[1]:6.2f}   RANSAC รัศมีผิด {e_rs[0]:5.2f} ศูนย์กลางผิด {e_rs[1]:5.2f}   inlier {inl.mean():.2f}")

    # 2) เหรียญจริง: จุดขอบของ Canny ในวงแหวนรอบจุดกลางของเหรียญแต่ละเหรียญ
    img = cv2.imread(os.path.join(LAB, "challenge", "coins.jpg"))
    gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5)
    edges = cv2.Canny(gray, 50, 150)
    ey, ex = np.nonzero(edges)
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "7_coins_color.csv"), encoding="utf-8")))
    out = img.copy()
    print("\nเหรียญจริง  id · r_eq · LS · RANSAC · สัดส่วน inlier · จำนวนจุดขอบ")
    for row in rows:
        cx, cy, r_eq = float(row["x"]), float(row["y"]), float(row["r_eq"])
        d = np.hypot(ex - cx, ey - cy)
        sel = (d > 0.75 * r_eq) & (d < 1.25 * r_eq)                           # วงแหวน: มีขอบของเหรียญนี้ ลายนูนใกล้ขอบ และขอบของเหรียญข้างเคียง
        pts = np.c_[ex[sel], ey[sel]].astype(np.float64)
        ls = fit_ls(pts)
        rs, inl = fit_ransac(pts, args.threshold)
        report["coins"].append({"id": int(row["id"]), "r_eq": r_eq, "r_dist": float(row["r_dist"]), "r_ls": round(ls[2], 1), "r_ransac": round(rs[2], 1),
                                "inlier_fraction": round(float(inl.mean()), 3), "points": int(len(pts))})
        print(f"  {int(row['id']):2d} {r_eq:6.1f} {ls[2]:6.1f} {rs[2]:6.1f}   {inl.mean():.2f}  {len(pts)}")
        cv2.circle(out, (int(round(ls[0])), int(round(ls[1]))), int(round(ls[2])), (0, 0, 255), 3)          # แดง = least squares
        cv2.circle(out, (int(round(rs[0])), int(round(rs[1]))), int(round(rs[2])), (0, 255, 0), 3)          # เขียว = RANSAC
    c = report["coins"]
    d_ls = np.array([abs(v["r_ls"] - v["r_eq"]) for v in c]); d_rs = np.array([abs(v["r_ransac"] - v["r_eq"]) for v in c])
    d_dt = np.array([abs(v["r_dist"] - v["r_eq"]) for v in c])
    report["summary"] = {"ls_median_diff": round(float(np.median(d_ls)), 1), "ls_max_diff": round(float(d_ls.max()), 1),
                         "ransac_median_diff": round(float(np.median(d_rs)), 1), "ransac_max_diff": round(float(d_rs.max()), 1),
                         "dist_median_diff": round(float(np.median(d_dt)), 1), "dist_max_diff": round(float(d_dt.max()), 1),
                         "ls_within_3px": int((d_ls <= 3).sum()), "ransac_within_3px": int((d_rs <= 3).sum())}
    print(f"\nต่างจาก r_eq: LS มัธยฐาน {np.median(d_ls):.1f} สูงสุด {d_ls.max():.1f} · RANSAC มัธยฐาน {np.median(d_rs):.1f} สูงสุด {d_rs.max():.1f}"
          f" · r_dist มัธยฐาน {np.median(d_dt):.1f} สูงสุด {d_dt.max():.1f} พิกเซล")
    print(f"จำนวนเหรียญที่ต่างจาก r_eq ไม่เกิน 3 พิกเซล: LS {(d_ls <= 3).sum()} · RANSAC {(d_rs <= 3).sum()} จาก {len(c)}")
    tag = f"14_circle_fit_t{args.threshold:g}"
    cv2.putText(out, "red = least squares   green = RANSAC", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    cv2.imwrite(os.path.join(RESULTS, tag + ".jpg"), cv2.resize(out, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    with open(os.path.join(RESULTS, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"บันทึก results/{tag}.jpg และ .json")


if __name__ == "__main__":
    main()
