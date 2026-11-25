# ฟังก์ชันของผู้สอนที่ make_figures.py ใช้สร้างภาพประกอบทฤษฎี (เดิมอยู่ที่ 02_lab/code_reference) · โค้ดที่ AI เขียนในรอบจริงของ LAB อยู่ที่ 02_lab/code_reference
"""ขั้นที่ 7 — แบ่งพื้นที่ของเหรียญที่ติดกันด้วย marker-based watershed แล้ววัดเหรียญทีละเหรียญ

วิธีรัน (จากโฟลเดอร์ week02/lab3_shape/02_lab):
    python code/coins_watershed.py --surface distance --mask gray
    python code/coins_watershed.py --surface color --mask gray
    python code/coins_watershed.py --surface distance --mask color
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
from skimage.segmentation import watershed

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..", "..", "..", "02_lab")
RESULTS = os.path.join(LAB, "results")


def ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def coin_mask(img, kind="gray"):
    """mask ของเหรียญแบบขั้นที่ 6 (ภาพเทา + Otsu) · kind = "color" ตัดพิกเซลสีน้ำเงินของผ้าออกเพิ่ม (H 95-135 และ S ≥ 60)"""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, mask = cv2.threshold(cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse(9))
    if kind == "color":
        cloth = cv2.inRange(cv2.cvtColor(blur, cv2.COLOR_BGR2HSV), (95, 60, 0), (135, 255, 255))
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(cloth))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse(15))


def peak_markers(mask, window=41, min_radius=30):
    """marker 1 จุดต่อ 1 เหรียญ จากยอดของ distance transform (ขั้นที่ 6) · คืนภาพ marker (0 = ยังไม่รู้) และ distance transform"""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    smooth = cv2.GaussianBlur(dist, (0, 0), 3)
    is_peak = (smooth >= cv2.dilate(smooth, ellipse(window)) - 1e-6) & (dist > min_radius)
    n, markers = cv2.connectedComponents(cv2.dilate(is_peak.astype(np.uint8), np.ones((9, 9), np.uint8)))
    return markers.astype(np.int32), n - 1, dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surface", choices=["distance", "color"], default="distance",
                    help="ผิวที่ให้น้ำท่วม: distance = distance transform กลับเครื่องหมาย (ทศนิยม) · color = ภาพสี (cv2.watershed)")
    ap.add_argument("--mask", choices=["gray", "color"], default="gray", help="gray = mask ของขั้นที่ 6 · color = ตัดสีของผ้าออกเพิ่ม")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    img = cv2.imread(os.path.join(LAB, "challenge", "coins.jpg"))
    mask = coin_mask(img, args.mask)
    markers, n, dist = peak_markers(mask)
    print(f"marker {n} จุด · mask {cv2.connectedComponents(mask)[0] - 1} ชิ้น")

    if args.surface == "distance":
        # น้ำเริ่มจาก marker (จุดต่ำสุดของ −distance) แล้วท่วมขึ้นพร้อมกัน เส้นที่น้ำจาก 2 marker มาชนกันคือรอยต่อของเหรียญ
        labels = watershed(-dist, markers, mask=mask > 0)
    else:
        m = markers.copy()
        m[m > 0] += 1                                                       # เหรียญ = 2..n+1
        m[cv2.dilate(mask, ellipse(15)) == 0] = 1                           # พื้นหลังที่แน่ใจ = 1
        cv2.watershed(img, m)                                               # ท่วมบนภาพสี: เส้นแบ่งวิ่งตามขอบสีที่แรงที่สุด
        labels = np.where(m > 1, m - 1, 0)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    rows, out = [], img.copy()
    rng = np.random.default_rng(3)
    for k in range(1, n + 1):
        region = (labels == k).astype(np.uint8)
        area = int(region.sum())
        if area == 0:
            continue
        cs, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        peri = cv2.arcLength(c, True)
        circ = 4 * np.pi * cv2.contourArea(c) / peri ** 2
        ys, xs = np.nonzero(region)
        cx, cy = float(xs.mean()), float(ys.mean())
        r_dist = float(dist[markers == k].max())                             # รัศมีจาก distance transform ที่ยอด
        r_eq = float(np.sqrt(area / np.pi))                                  # รัศมีของวงกลมที่มีพื้นที่เท่ากับชิ้นนี้
        inner = cv2.erode(region, ellipse(9)) > 0                            # สีเฉลี่ยวัดด้านในของเหรียญ ไม่เอาขอบ
        h, s, v = hsv[inner].mean(0)
        L, a, b = lab[inner].mean(0)
        rows.append({"id": k, "x": round(cx, 1), "y": round(cy, 1), "r_dist": round(r_dist, 1), "area": area, "r_eq": round(r_eq, 1),
                     "circularity": round(float(circ), 3), "H": round(float(h), 1), "S": round(float(s), 1), "V": round(float(v), 1),
                     "L": round(float(L), 1), "a": round(float(a), 1), "b": round(float(b), 1)})
        color = tuple(int(v) for v in rng.integers(60, 255, 3))
        out[region > 0] = (0.45 * out[region > 0] + 0.55 * np.array(color)).astype(np.uint8)
        cv2.drawContours(out, [c], -1, (255, 255, 255), 2)
        cv2.putText(out, str(k), (int(cx) - 14, int(cy) + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)

    circs = np.array([r["circularity"] for r in rows])
    diff = np.array([abs(r["r_eq"] - r["r_dist"]) for r in rows])
    round_ok = int((circs >= 0.85).sum())
    print(f"ผิว {args.surface} · mask {args.mask}: ได้ {len(rows)} ชิ้น · ชิ้นที่ circularity ≥ 0.85 = {round_ok} · circularity ต่ำสุด {circs.min():.3f} มัธยฐาน {np.median(circs):.3f}")
    print(f"  รัศมีจากพื้นที่ (r_eq) เทียบกับรัศมีจาก distance transform (r_dist): ต่างกันมัธยฐาน {np.median(diff):.1f} สูงสุด {diff.max():.1f} พิกเซล")
    print("  id  x     y     r_dist r_eq  circ   H     S     V")
    for r in sorted(rows, key=lambda r: r["r_eq"]):
        print(f"  {r['id']:2d} {r['x']:6.0f} {r['y']:5.0f} {r['r_dist']:6.1f} {r['r_eq']:5.1f} {r['circularity']:.3f} {r['H']:5.1f} {r['S']:5.1f} {r['V']:5.1f}")
    tag = f"7_watershed_{args.surface}_{args.mask}"
    cv2.imwrite(os.path.join(RESULTS, tag + ".jpg"), cv2.resize(out, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    with open(os.path.join(RESULTS, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump({"surface": args.surface, "mask": args.mask, "pieces": int(cv2.connectedComponents(mask)[0] - 1), "markers": n, "regions": len(rows), "round_regions": round_ok, "min_circularity": round(float(circs.min()), 3),
                   "median_circularity": round(float(np.median(circs)), 3), "median_radius_diff": round(float(np.median(diff)), 1),
                   "max_radius_diff": round(float(diff.max()), 1)}, f, ensure_ascii=False, indent=1)
    if args.surface == "distance":                                          # ตารางของเหรียญทุกเหรียญ ใช้ต่อในขั้นที่ 13
        with open(os.path.join(RESULTS, f"7_coins_{args.mask}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"บันทึก results/7_coins_{args.mask}.csv")
    print(f"บันทึก results/{tag}.jpg และ .json")


if __name__ == "__main__":
    main()
