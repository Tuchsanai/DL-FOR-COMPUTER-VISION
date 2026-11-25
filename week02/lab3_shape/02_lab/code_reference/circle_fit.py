"""circle_fit.py - fit วงกลมจากจุดขอบที่มี outlier: least squares เทียบกับ RANSAC ของ scikit-image

วิธีรัน (รันจากโฟลเดอร์ 02_lab ใน container):
    python code/circle_fit.py --thresh 2
        --thresh  ระยะสูงสุดจากวงกลมที่ยังนับเป็น inlier (พิกเซล)

ผลที่ได้ (โฟลเดอร์ results/):
    14_circle_fit_t<thresh>.jpg   วงกลมของ least squares (แดง) และ RANSAC (เขียว) ทับภาพเหรียญ
    14_circle_fit_t<thresh>.json  ตัวเลขทั้งหมด
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
from skimage.measure import CircleModel, ransac

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
RESULTS_DIR = os.path.join(LAB_DIR, "results")
COINS_IMG = os.path.join(LAB_DIR, "challenge", "coins.jpg")
COINS_CSV = os.path.join(RESULTS_DIR, "7_coins_color.csv")

SEED = 0
TRIALS = 500
TRUE_CENTER, TRUE_R = (300.0, 260.0), 90.0     # วงกลมจริงของข้อมูลสังเคราะห์
OUT_CENTER, OUT_R = (450.0, 260.0), 60.0       # วงกลมของ outlier (ใช้ครึ่งซ้าย)
N_POINTS = 300
FRACTIONS = [0.0, 0.2, 0.4, 0.6]


def parse_args():
    p = argparse.ArgumentParser(description="least squares vs RANSAC circle fit")
    p.add_argument("--thresh", type=float, default=2.0,
                   help="ระยะสูงสุดจากวงกลมที่ยังนับเป็น inlier (พิกเซล)")
    return p.parse_args()


# ---------------------------------------------------------------- fit 2 วิธี
def model_params(model):
    """(cx, cy, r) ของ CircleModel (รองรับทั้ง scikit-image รุ่นใหม่และรุ่นเก่า)"""
    if hasattr(model, "center") and hasattr(model, "radius"):
        cx, cy = model.center
        return float(cx), float(cy), float(model.radius)
    cx, cy, r = model.params
    return float(cx), float(cy), float(r)


def fit_least_squares(pts):
    """fit CircleModel ด้วยทุกจุด คืน (cx, cy, r) หรือ None"""
    if len(pts) < 3:
        return None
    if hasattr(CircleModel, "from_estimate"):          # scikit-image >= 0.26
        model = CircleModel.from_estimate(pts)
        if not model:
            return None
    else:
        model = CircleModel()
        if not model.estimate(pts):
            return None
    return model_params(model)


def fit_ransac(pts, thresh):
    """RANSAC: สุ่มครั้งละ 3 จุด 500 รอบ แล้ว fit ใหม่จาก inlier คืน ((cx, cy, r), mask ของ inlier) หรือ (None, None)"""
    if len(pts) < 3:
        return None, None
    try:
        model, inliers = ransac(pts, CircleModel, min_samples=3, residual_threshold=thresh,
                                max_trials=TRIALS, rng=SEED)
    except TypeError:                                   # รุ่นเก่าใช้ชื่อ random_state
        model, inliers = ransac(pts, CircleModel, min_samples=3, residual_threshold=thresh,
                                max_trials=TRIALS, random_state=SEED)
    if model is None or inliers is None or int(np.sum(inliers)) < 3:
        return None, None
    refit = fit_least_squares(pts[inliers])
    return (refit if refit is not None else model_params(model)), np.asarray(inliers, dtype=bool)


# ---------------------------------------------------------------- ข้อมูลสังเคราะห์
def synthetic_points(outlier_frac):
    rng = np.random.default_rng(SEED)
    n_out = int(round(N_POINTS * outlier_frac))
    n_good = N_POINTS - n_out
    t = rng.uniform(0, 2 * np.pi, n_good)
    good = np.column_stack([TRUE_CENTER[0] + TRUE_R * np.cos(t), TRUE_CENTER[1] + TRUE_R * np.sin(t)])
    t = rng.uniform(np.pi / 2, 3 * np.pi / 2, n_out)          # ครึ่งซ้ายของวงกลม outlier
    bad = np.column_stack([OUT_CENTER[0] + OUT_R * np.cos(t), OUT_CENTER[1] + OUT_R * np.sin(t)])
    pts = np.vstack([good, bad]) + rng.normal(0, 1.0, (N_POINTS, 2))
    return pts, n_good


def errors(params):
    cx, cy, r = params
    return abs(r - TRUE_R), float(np.hypot(cx - TRUE_CENTER[0], cy - TRUE_CENTER[1]))


def run_synthetic(thresh, report):
    print("== ข้อมูลสังเคราะห์ %d จุด: วงกลมจริงศูนย์กลาง (300, 260) รัศมี 90, inlier <= %g พิกเซล ==" % (N_POINTS, thresh))
    print("%-9s | %-21s | %-21s | %s" % ("outlier", "least squares", "RANSAC", "สัดส่วน inlier"))
    print("%-9s | %10s %10s | %10s %10s | %s" % ("", "ผิด r", "ผิดศูนย์กลาง", "ผิด r", "ผิดศูนย์กลาง", "ที่ RANSAC พบ"))
    report["synthetic"] = []
    for frac in FRACTIONS:
        pts, n_good = synthetic_points(frac)
        ls = fit_least_squares(pts)
        rs, inl = fit_ransac(pts, thresh)
        ls_r, ls_c = errors(ls)
        row = {"outlier_frac": frac, "true_inlier_frac": round(n_good / float(N_POINTS), 4),
               "ls_radius_err": round(ls_r, 3), "ls_center_err": round(ls_c, 3)}
        if rs is None:
            row.update({"ransac_radius_err": None, "ransac_center_err": None, "ransac_inlier_frac": None})
            print("%-9.1f | %10.3f %10.3f | %21s |" % (frac, ls_r, ls_c, "RANSAC ไม่สำเร็จ"))
        else:
            rs_r, rs_c = errors(rs)
            fi = float(inl.mean())
            row.update({"ransac_radius_err": round(rs_r, 3), "ransac_center_err": round(rs_c, 3),
                        "ransac_inlier_frac": round(fi, 4)})
            print("%-9.1f | %10.3f %10.3f | %10.3f %10.3f | %.3f (จุดดีจริง %.3f)"
                  % (frac, ls_r, ls_c, rs_r, rs_c, fi, n_good / float(N_POINTS)))
        report["synthetic"].append(row)


# ---------------------------------------------------------------- เหรียญจริง
def run_coins(thresh, report):
    bgr = cv2.imread(COINS_IMG, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % COINS_IMG)
    if not os.path.exists(COINS_CSV):
        raise SystemExit("ไม่พบตารางเหรียญของขั้นที่ 7: %s" % COINS_CSV)
    with open(COINS_CSV, newline="", encoding="utf-8-sig") as f:
        coins = list(csv.DictReader(f))

    gray = cv2.medianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 5)
    edges = cv2.Canny(gray, 50, 150)
    ys, xs = np.nonzero(edges)
    edge_pts = np.column_stack([xs, ys]).astype(np.float64)       # (x, y)
    print()
    print("== เหรียญจริง %s (%dx%d) จุดขอบทั้งภาพ %d จุด ==" % (os.path.basename(COINS_IMG), bgr.shape[1], bgr.shape[0], len(edge_pts)))
    print("%3s %8s %8s %8s %8s %8s %8s" % ("id", "r_eq", "r_dist", "r LS", "r RANSAC", "inlier", "จุดขอบ"))

    vis = bgr.copy()
    rows = []
    for c in coins:
        cx, cy, r_eq, r_dist = float(c["x"]), float(c["y"]), float(c["r_eq"]), float(c["r_dist"])
        d = np.hypot(edge_pts[:, 0] - cx, edge_pts[:, 1] - cy)
        pts = edge_pts[(d >= 0.75 * r_eq) & (d <= 1.25 * r_eq)]
        ls = fit_least_squares(pts)
        rs, inl = fit_ransac(pts, thresh)
        row = {"id": c["id"], "r_eq": r_eq, "r_dist": r_dist, "n_points": int(len(pts)),
               "r_ls": round(ls[2], 2) if ls else None,
               "r_ransac": round(rs[2], 2) if rs else None,
               "inlier_frac": round(float(inl.mean()), 4) if rs else None}
        rows.append(row)
        print("%3s %8.2f %8.2f %8s %8s %8s %8d"
              % (c["id"], r_eq, r_dist,
                 "%.2f" % ls[2] if ls else "-", "%.2f" % rs[2] if rs else "-",
                 "%.3f" % inl.mean() if rs else "-", len(pts)))
        if ls:
            cv2.circle(vis, (int(round(ls[0])), int(round(ls[1]))), int(round(ls[2])), (0, 0, 255), 2, cv2.LINE_AA)
        if rs:
            cv2.circle(vis, (int(round(rs[0])), int(round(rs[1]))), int(round(rs[2])), (0, 200, 0), 2, cv2.LINE_AA)
        cv2.putText(vis, str(c["id"]), (int(cx) - 8, int(cy) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, str(c["id"]), (int(cx) - 8, int(cy) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    report["coins"] = rows

    # สรุปค่าต่างจาก r_eq
    print()
    print("== ค่าต่างจาก r_eq (พิกเซล) ==")
    print("%-14s %10s %10s %22s" % ("วิธี", "มัธยฐาน", "สูงสุด", "ต่างไม่เกิน 3 พิกเซล"))
    report["summary"] = {}
    for name, key in (("least squares", "r_ls"), ("RANSAC", "r_ransac"), ("r_dist", "r_dist")):
        diff = np.array([abs(r[key] - r["r_eq"]) for r in rows if r[key] is not None])
        if len(diff) == 0:
            print("%-14s %10s" % (name, "ไม่มีผล"))
            continue
        within = int((diff <= 3.0).sum())
        report["summary"][name] = {"median": round(float(np.median(diff)), 2), "max": round(float(diff.max()), 2),
                                   "within_3px": within, "n": int(len(diff))}
        print("%-14s %10.2f %10.2f %15d จาก %d" % (name, np.median(diff), diff.max(), within, len(diff)))

    out = os.path.join(RESULTS_DIR, "14_circle_fit_t%g.jpg" % thresh)
    cv2.imwrite(out, vis)
    print("บันทึก", out)


def main():
    args = parse_args()
    if args.thresh <= 0:
        raise SystemExit("--thresh ต้องมากกว่า 0")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    report = {"thresh": args.thresh, "trials": TRIALS}
    run_synthetic(args.thresh, report)
    run_coins(args.thresh, report)
    out = os.path.join(RESULTS_DIR, "14_circle_fit_t%g.json" % args.thresh)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("บันทึก", out)


if __name__ == "__main__":
    main()
