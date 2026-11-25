#!/usr/bin/env python3
"""สร้างภาพประกอบของ 01_theory/README.md (t1-t25) จากภาพและข้อมูลจริงของ LAB 3 · ทุกค่าบนภาพคำนวณจริง

  python tools/make_figures.py            # รันใน container ที่โฟลเดอร์ week02/lab3_shape/01_theory → ได้ไฟล์ image/t*.png
  python tools/make_figures.py t10 t11    # สร้างเฉพาะบางภาพ
  (ต้องรัน 02_lab/tools/make_data.py ก่อน · ภาพ t10-t25 ใช้ฟังก์ชันของผู้สอนใน tools/lab_funcs · ภาพ t20 และ t24 อ่าน 02_lab/results/7_coins_color.csv ที่ได้จากขั้นที่ 7 ของ LAB)
"""
import os
import sys
import warnings
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
THEORY = os.path.join(HERE, "..")
LAB = os.path.join(THEORY, "..", "02_lab")
IMG = os.path.join(THEORY, "..", "..", "..", "images")
OUT = os.path.join(THEORY, "image")
sys.path.insert(0, os.path.join(HERE, "lab_funcs"))
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "figure.dpi": 130})

PAGE = cv2.imread(os.path.join(LAB, "data", "page_shaded.png"), 0)
GT = cv2.imread(os.path.join(LAB, "data", "page_gt.png"), 0)
TEXT = GT == 0


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def iou(text_mask):
    return (text_mask & TEXT).sum() / (text_mask | TEXT).sum()


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close()
    print("saved", name)


def t1_otsu():
    t, otsu = cv2.threshold(PAGE, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1.2, 1.3, 1.2]})
    ax[0].imshow(PAGE, cmap="gray", vmin=0, vmax=255); ax[0].set_title("page_shaded.png: light falls off toward bottom-right"); ax[0].axis("off")
    ax[1].hist(PAGE[~TEXT].ravel(), bins=128, range=(0, 255), color="#bbbbbb", label="paper pixels")
    ax[1].hist(PAGE[TEXT].ravel(), bins=128, range=(0, 255), color="#222222", label="text pixels")
    ax[1].axvline(t, color="#d62728", lw=2, label=f"Otsu threshold = {t:.0f}"); ax[1].axvline(127, color="#1f77b4", ls="--", label="global 127")
    ax[1].set_xlabel("gray value"); ax[1].set_ylabel("pixels"); ax[1].legend(fontsize=8.5); ax[1].set_title("paper in the dark corner is darker than text in the bright corner")
    ax[2].imshow(otsu, cmap="gray"); ax[2].set_title(f"Otsu result: IoU = {iou(otsu == 0):.3f}"); ax[2].axis("off")
    save("t1_otsu.png")


def t2_adaptive():
    row = 55                                                                    # แถวที่ผ่านกลางบรรทัดแรก
    line = PAGE[row].astype(float)
    local = cv2.GaussianBlur(PAGE.astype(np.float32), (31, 31), 0)[row]
    adapt = cv2.adaptiveThreshold(PAGE, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 20)
    fig, ax = plt.subplots(1, 2, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1.7, 1]})
    ax[0].plot(line, color="gray", lw=0.8, label=f"gray value along row {row}")
    ax[0].axhline(127, color="#1f77b4", ls="--", label="global threshold 127")
    ax[0].plot(local - 20, color="#d62728", lw=1.6, label="adaptive threshold = local mean (31x31) - 20")
    ax[0].set_xlabel("column"); ax[0].set_ylabel("gray value"); ax[0].legend(fontsize=9, loc="upper right")
    ax[0].set_title("the adaptive threshold follows the lighting; one fixed line cannot")
    ax[1].imshow(adapt, cmap="gray"); ax[1].set_title(f"adaptive (blockSize 31, C 20): IoU = {iou(adapt == 0):.3f}"); ax[1].axis("off")
    save("t2_adaptive.png")


def t3_morph():
    raw = cv2.adaptiveThreshold(PAGE, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)   # ตัวหนังสือขาว
    n, lab, st, _ = cv2.connectedComponentsWithStats(raw)
    keep = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 15]).astype(np.uint8) * 255
    items = [("ground truth", (TEXT * 255).astype(np.uint8)), ("adaptive 31, C 10 (before)", raw),
             ("opening 3x3", cv2.morphologyEx(raw, cv2.MORPH_OPEN, ellipse(3))), ("opening 5x5", cv2.morphologyEx(raw, cv2.MORPH_OPEN, ellipse(5))),
             ("remove components < 15 px", keep)]
    z = (slice(20, 140), slice(30, 330))
    fig, ax = plt.subplots(1, 5, figsize=(17, 2.6))
    for a, (t, m) in zip(ax, items):
        c = cv2.connectedComponents(m)[0] - 1
        a.imshow(255 - m[z], cmap="gray", interpolation="nearest"); a.axis("off")
        a.set_title(f"{t}\nIoU {iou(m > 0):.3f} · components {c:,}", fontsize=9.5)
    save("t3_morph.png")


def egg_parts():
    img = cv2.imread(os.path.join(IMG, "cegg.jpg"))
    gray = cv2.bilateralFilter(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 9, 50, 50)
    return img, gray


def t4_canny():
    img, gray = egg_parts()
    z = (slice(150, 300), slice(230, 410))
    gx, gy = cv2.Sobel(gray, cv2.CV_64F, 1, 0), cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.3))
    ax[0].imshow(rgb(img[z])); ax[0].set_title("cegg.jpg (zoom on the crack)")
    ax[1].imshow(np.clip(mag[z], 0, 255), cmap="gray"); ax[1].set_title("gradient magnitude: thick, graded edges")
    for a, (lo, hi) in zip(ax[2:], [(20, 60), (50, 150), (100, 200)]):
        e = cv2.Canny(gray, lo, hi)
        a.imshow(e[z], cmap="gray"); a.set_title(f"Canny low {lo}, high {hi}\nedge pixels in this crop: {int((e[z] > 0).sum())}")
    for a in ax: a.axis("off")
    save("t4_canny.png")


def t5_contours():
    img = cv2.imread(os.path.join(IMG, "house.jpg"))
    _, b = cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ext, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tree, hier = cv2.findContours(b, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    hier = hier.reshape(-1, 4)
    cols = [(0, 0, 255), (0, 160, 0), (255, 0, 0), (0, 160, 255), (200, 0, 200)]
    a_img, b_img = img.copy(), img.copy()
    cv2.drawContours(a_img, ext, -1, (0, 0, 255), 5)
    for i, c in enumerate(tree):
        if cv2.contourArea(c) < 500: continue
        cv2.drawContours(b_img, [c], -1, cols[i % 5], 5)
        x, y, w, h = cv2.boundingRect(c)
        pos = (x + w + 15, y + 40) if hier[i][3] == -1 else (x + w // 2 - 95, y + h // 2 + 10)      # ชั้นนอกสุด: วางนอกรูป · ชั้นใน: วางกลางรูป
        cv2.putText(b_img, f"#{i} parent {hier[i][3]}", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.9, cols[i % 5], 3)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.1))
    ax[0].imshow(b, cmap="gray"); ax[0].set_title("binary image: the drawn lines are white")
    ax[1].imshow(rgb(a_img)); ax[1].set_title(f"RETR_EXTERNAL: {len(ext)} contour")
    ax[2].imshow(rgb(b_img)); ax[2].set_title(f"RETR_TREE: {sum(cv2.contourArea(c) >= 500 for c in tree)} contours with area >= 500 (parent -1 = outermost)")
    for a in ax: a.axis("off")
    save("t5_contours.png")


def t6_shape():
    img = cv2.imread(os.path.join(IMG, "bunchofshapes.jpg"))
    _, b = cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = sorted([c for c in cs if cv2.contourArea(c) > 100], key=lambda c: cv2.boundingRect(c)[0])
    fig, ax = plt.subplots(1, 3, figsize=(17, 2.9))
    for a, eps in zip(ax, [0.005, 0.02, 0.15]):
        out = img.copy()
        for c in cs:
            area, per = cv2.contourArea(c), cv2.arcLength(c, True)
            poly = cv2.approxPolyDP(c, eps * per, True)
            cv2.polylines(out, [poly], True, (0, 0, 0), 5)
            for p in poly.reshape(-1, 2): cv2.circle(out, tuple(int(v) for v in p), 11, (0, 255, 255), -1)
            x, y, w, h = cv2.boundingRect(c)
            cv2.putText(out, f"{len(poly)} pts", (x, y - 46), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
            cv2.putText(out, f"circ {4 * np.pi * area / per ** 2:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (90, 90, 90), 3)
        a.imshow(rgb(out[140:600, 60:1500])); a.set_title(f"approxPolyDP, epsilon = {eps} x perimeter"); a.axis("off")
    save("t6_shape.png")


def t7_hull():
    img = cv2.imread(os.path.join(IMG, "hand.jpg"))
    _, b = cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    hull_pts = cv2.convexHull(c)
    defects = cv2.convexityDefects(c, cv2.convexHull(c, returnPoints=False)).reshape(-1, 4)
    pts = c.reshape(-1, 2)
    out = img.copy()
    cv2.drawContours(out, [hull_pts], -1, (0, 160, 0), 2)
    for s, e, f, d in defects:
        depth = d / 256.0
        if depth < 5: continue
        a, bb, cc = np.linalg.norm(pts[s] - pts[f]), np.linalg.norm(pts[e] - pts[f]), np.linalg.norm(pts[s] - pts[e])
        ang = np.degrees(np.arccos((a * a + bb * bb - cc * cc) / (2 * a * bb)))
        col = (0, 0, 255) if ang < 90 else (255, 0, 0)
        cv2.line(out, tuple(int(v) for v in pts[s]), tuple(int(v) for v in pts[f]), col, 1)
        cv2.line(out, tuple(int(v) for v in pts[e]), tuple(int(v) for v in pts[f]), col, 1)
        cv2.circle(out, tuple(int(v) for v in pts[f]), 6, col, -1)
        cv2.putText(out, f"{depth:.0f}px {ang:.0f}deg", (int(pts[f][0]) - 40, int(pts[f][1]) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
    sol = cv2.contourArea(c) / cv2.contourArea(hull_pts)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
    ax[0].imshow(rgb(img)); ax[0].set_title("hand.jpg")
    ax[1].imshow(rgb(out)); ax[1].set_title(f"green = convex hull · solidity = {sol:.3f}\nred = defect with angle < 90 deg (finger valley) · blue = other defects deeper than 5 px")
    for a in ax: a.axis("off")
    save("t7_hull.png")


def coin_mask():
    img = cv2.imread(os.path.join(LAB, "challenge", "coins.jpg"))
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return img, cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, ellipse(9)), cv2.MORPH_OPEN, ellipse(15))


def t8_dist():
    img, mask = coin_mask()
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    row = 330                                                                    # แถวที่ตัดผ่านเหรียญ 3 เหรียญที่ติดกัน
    fig, ax = plt.subplots(1, 4, figsize=(17, 4), gridspec_kw={"width_ratios": [1, 1, 1, 1.4]})
    ax[0].imshow(rgb(img)); ax[0].axhline(row, color="yellow", lw=1.2); ax[0].set_title("challenge/coins.jpg")
    ax[1].imshow(mask, cmap="gray"); ax[1].set_title(f"mask: {cv2.connectedComponents(mask)[0] - 1} pieces for 23 coins")
    im = ax[2].imshow(dist, cmap="magma"); ax[2].set_title("distance transform (pixels to background)")
    plt.colorbar(im, ax=ax[2], fraction=0.046)
    for a in ax[:3]: a.axis("off")
    ax[3].plot(dist[row], color="#d62728"); ax[3].set_xlabel("column"); ax[3].set_ylabel("distance")
    ax[3].set_title(f"distance along row {row}: one hill per coin, height = radius")
    save("t8_dist.png")


def t9_peaks():
    img, mask = coin_mask()
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    smooth = cv2.GaussianBlur(dist, (0, 0), 3)
    peaks = ((smooth >= cv2.dilate(smooth, ellipse(41)) - 1e-6) & (dist > 30)).astype(np.uint8)
    n, _, _, cen = cv2.connectedComponentsWithStats(cv2.dilate(peaks, np.ones((9, 9), np.uint8)))
    out = img.copy()
    for x, y in cen[1:]:
        r = float(dist[int(y), int(x)])
        cv2.circle(out, (int(x), int(y)), int(r), (0, 255, 0), 4)
        cv2.circle(out, (int(x), int(y)), 7, (0, 0, 255), -1)
        cv2.putText(out, f"{r:.0f}", (int(x) - 24, int(y) - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
    counts = {k: cv2.connectedComponents(cv2.erode(mask, ellipse(k)))[0] - 1 for k in (15, 45, 75, 105, 165)}
    fig, ax = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    ax[0].imshow(cv2.erode(mask, ellipse(105)), cmap="gray"); ax[0].set_title(f"erosion 105: {counts[105]} pieces\nsmall coins vanish before the large ones separate"); ax[0].axis("off")
    ax[1].imshow(rgb(out)); ax[1].set_title(f"local maxima of the distance transform: {n - 1} peaks\nred dot = centre, number = radius"); ax[1].axis("off")
    ax[2].bar([str(k) for k in counts], list(counts.values()), color="#1f77b4"); ax[2].axhline(23, color="#d62728", ls="--", label="answer = 23")
    for i, v in enumerate(counts.values()): ax[2].text(i, v + 0.4, str(v), ha="center")
    ax[2].set_xlabel("erosion kernel size"); ax[2].set_ylabel("pieces counted"); ax[2].legend(); ax[2].set_title("count by erosion depends on the kernel")
    save("t9_peaks.png")



# ---------------------------------------------------------------------------------------------------------------
# ข้อ 10-25: ใช้ฟังก์ชันของผู้สอนใน tools/lab_funcs (ชุดที่ใช้ออกแบบ LAB · ค่าตั้งเดียวกับพรอมต์ของ 02_lab)
# ---------------------------------------------------------------------------------------------------------------
CLASS_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def shape_data():
    """feature ของรูปทรงทุกชุด (คำนวณครั้งเดียว)"""
    if not hasattr(shape_data, "cache"):
        import shapes_ml as sm
        d = np.load(os.path.join(LAB, "data", "shapes.npz"))
        shape_data.cache = (sm, d, sm.featurize(d["X_train"]), sm.featurize(d["X_test"]), sm.featurize(d["X_rough"]))
    return shape_data.cache


def crack_data(p=16):
    """feature ของแพตช์ผิวปกติและแพตช์ทดสอบ (มาตรฐานด้วยค่าของชุดฝึก) พร้อมป้าย"""
    import crack_ml as cm
    from sklearn.preprocessing import StandardScaler
    D = os.path.join(LAB, "data", "crack")
    Xn = np.vstack([cm.patch_features(cv2.imread(os.path.join(D, f"normal_{k}.png"), 0), p)[0] for k in range(1, 5)])
    Xt, yt, tests = [], [], []
    for k in range(1, 5):
        g = cv2.imread(os.path.join(D, f"test_{k}.png"), 0); gt = cv2.imread(os.path.join(D, f"test_{k}_gt.png"), 0)
        F, pos = cm.patch_features(g, p)
        Xt.append(F); tests.append(g)
        yt += [(gt[r * p:(r + 1) * p, c * p:(c + 1) * p] > 0).sum() >= 3 for r, c in pos]
    sc = StandardScaler().fit(Xn)
    return cm, sc.transform(Xn), sc.transform(np.vstack(Xt)), np.array(yt), tests


def t10_hough():
    import ocr
    label = cv2.imread(os.path.join(LAB, "challenge", "label_tilted.png"), 0)
    b = ocr.binarize(label)
    n, _, st, cen = cv2.connectedComponentsWithStats(b, connectivity=8)
    pts = np.array([[st[i, 0] + st[i, 2] / 2, st[i, 1] + st[i, 3]] for i in range(1, n)])        # จุดกลางขอบล่างของแต่ละชิ้น
    thetas = np.deg2rad(np.arange(60, 120.01, 0.5))                                                # ทิศของเส้นตั้งฉาก: 90 องศา = เส้นแนวนอน
    rho = pts[:, 0:1] * np.cos(thetas) + pts[:, 1:2] * np.sin(thetas)
    rho_bins = np.arange(0, 1300, 4)
    acc = np.array([np.histogram(rho[:, j], bins=rho_bins)[0] for j in range(len(thetas))]).T      # accumulator (rho, theta)
    votes = acc.max(axis=0)
    best = int(np.argmax(votes))
    angle = 90 - np.rad2deg(thetas[best])                                                          # มุมเอียงของบรรทัด (บวก = ทวนเข็ม)
    coins = cv2.imread(os.path.join(LAB, "challenge", "coins.jpg"))
    g = cv2.medianBlur(cv2.cvtColor(coins, cv2.COLOR_BGR2GRAY), 7)
    p2s = list(range(20, 85, 5))
    counts = []
    for p2 in p2s:
        hc = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.5, minDist=80, param1=150, param2=p2, minRadius=35, maxRadius=130)
        counts.append(0 if hc is None else hc.shape[1])
    hc = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.5, minDist=80, param1=150, param2=60, minRadius=35, maxRadius=130).reshape(-1, 3)
    out = coins.copy()
    for x, y, r in hc:
        cv2.circle(out, (int(x), int(y)), int(r), (255, 0, 255), 5)
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.3), gridspec_kw={"width_ratios": [1.25, 1.1, 0.9, 1.1]})
    ax[0].imshow(label, cmap="gray"); ax[0].scatter(pts[:, 0], pts[:, 1], s=8, color="red")
    ax[0].set_title(f"label_tilted.png: one point per glyph (bottom centre)\n{len(pts)} points"); ax[0].axis("off")
    ax[1].imshow(acc, aspect="auto", cmap="magma", extent=[60, 120, rho_bins[-1], 0])
    ax[1].axvline(np.rad2deg(thetas[best]), color="cyan", lw=0.8, ls="--")
    ax[1].set_xlabel("theta (deg)"); ax[1].set_ylabel("rho (px)")
    ax[1].set_title(f"accumulator: votes for each line (rho, theta)\nbest theta = {np.rad2deg(thetas[best]):.1f} deg -> text tilted {angle:.1f} deg")
    ax[2].imshow(rgb(out)); ax[2].set_title(f"HoughCircles, param2 = 60: {len(hc)} circles"); ax[2].axis("off")
    ax[3].plot(p2s, counts, "o-"); ax[3].axhline(23, color="#d62728", ls="--", label="23 coins")
    ax[3].set_xlabel("param2 (minimum votes for a centre)"); ax[3].set_ylabel("circles found"); ax[3].legend()
    ax[3].set_title("too few votes required -> false circles")
    save("t10_hough.png")
    print("  t10: skew from Hough =", round(float(angle), 2), "counts by param2", dict(zip(p2s, counts)))


def t11_watershed():
    import coins_watershed as cw
    from skimage.segmentation import watershed
    img = cv2.imread(os.path.join(LAB, "challenge", "coins.jpg"))
    mask = cw.coin_mask(img, "color")
    markers, n, dist = cw.peak_markers(mask)
    lab_d = watershed(-dist, markers, mask=mask > 0)
    m = markers.copy(); m[m > 0] += 1; m[cv2.dilate(mask, ellipse(15)) == 0] = 1
    cv2.watershed(img, m)
    lab_c = np.where(m > 1, m - 1, 0)
    row = 330
    prof = -dist[row]
    edges = np.flatnonzero(np.diff(lab_d[row]) != 0)
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4), gridspec_kw={"width_ratios": [1.5, 1, 1, 1]})
    ax[0].plot(prof, color="#333333"); ax[0].fill_between(np.arange(len(prof)), prof, prof.min() - 5, color="#9ecae1", alpha=0.5)
    for e in edges:
        ax[0].axvline(e, color="#d62728", lw=1)
    ax[0].set_xlabel("column"); ax[0].set_ylabel("- distance"); ax[0].set_xlim(0, 520)
    ax[0].set_title(f"row {row} of -distance: one basin per coin\nred = where floods from two markers meet")
    ax[1].imshow(dist, cmap="magma"); ys, xs = np.nonzero(markers); ax[1].scatter(xs, ys, s=3, color="cyan"); ax[1].axhline(row, color="white", lw=0.8)
    ax[1].set_title(f"{n} markers = peaks of the distance transform")
    rng = np.random.default_rng(3); pal = np.vstack([[0, 0, 0], rng.integers(60, 255, (n, 3))]).astype(np.uint8)
    def circ(labels):
        v = []
        for k in range(1, n + 1):
            cs, _ = cv2.findContours((labels == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(cs, key=cv2.contourArea); v.append(4 * np.pi * cv2.contourArea(c) / cv2.arcLength(c, True) ** 2)
        return np.array(v)
    cd, cc = circ(lab_d), circ(lab_c)
    ax[2].imshow(pal[lab_d]); ax[2].set_title(f"flood on -distance (float)\n{(cd >= 0.85).sum()} of {n} regions with circularity >= 0.85")
    ax[3].imshow(pal[lab_c]); ax[3].set_title(f"flood on the colour image (cv2.watershed)\n{(cc >= 0.85).sum()} of {n} regions with circularity >= 0.85")
    for a in ax[1:]:
        a.axis("off")
    save("t11_watershed.png")
    print("  t11: round regions distance/colour", int((cd >= 0.85).sum()), int((cc >= 0.85).sum()))


def t12_sauvola():
    from skimage.filters import threshold_niblack, threshold_sauvola
    hard = cv2.imread(os.path.join(LAB, "data", "page_hard.png"), 0)
    gt = cv2.imread(os.path.join(LAB, "data", "page_hard_gt.png"), 0) == 0
    row, c0, c1 = 250, 300, 620                                              # แถวว่างระหว่างบรรทัดที่ 3 กับ 4 ตัดผ่านขอบเงา
    g = hard.astype(np.float64)
    t_ad = cv2.GaussianBlur(hard.astype(np.float32), (31, 31), 0) - 20
    t_ni = threshold_niblack(hard, window_size=31, k=0.2)
    t_sa = threshold_sauvola(hard, window_size=31, k=0.2)
    res = {"adaptive 31/20": cv2.adaptiveThreshold(hard, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 20) == 0, "Niblack 31/0.2": hard < t_ni, "Sauvola 31/0.2": hard < t_sa}
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2), gridspec_kw={"width_ratios": [1.5, 1, 1, 1]})
    x = np.arange(c0, c1)
    ax[0].plot(x, g[row, c0:c1], color="#999999", lw=1, label="gray value (paper only, no ink on this row)")
    ax[0].plot(x, t_ad[row, c0:c1], color="#1f77b4", label="adaptive: local mean - 20")
    ax[0].plot(x, t_ni[row, c0:c1], color="#2ca02c", label="Niblack: m - 0.2 s")
    ax[0].plot(x, t_sa[row, c0:c1], color="#d62728", label="Sauvola: m (1 + 0.2 (s/128 - 1))")
    ax[0].set_xlabel("column"); ax[0].set_ylabel("gray value"); ax[0].legend(fontsize=8)
    ax[0].set_title(f"page_hard.png row {row}: thresholds across the shadow edge\npixels below a curve are called ink")
    for a, (k, v) in zip(ax[1:], res.items()):
        a.imshow(~v[150:330, 380:620], cmap="gray"); a.axis("off")
        a.set_title(f"{k}\nIoU {(v & gt).sum() / (v | gt).sum():.4f} · false ink {(v & ~gt).sum()} px")
    save("t12_sauvola.png")


def t13_features():
    import binarize_ml as bm
    im = cv2.imread(os.path.join(LAB, "data", "train_pages", "train_6.png"), 0)
    text = (cv2.imread(os.path.join(LAB, "data", "train_pages", "train_6_gt.png"), 0) == 0).ravel()
    F = bm.features(im)
    rng = np.random.default_rng(0)
    idx = np.r_[rng.choice(np.flatnonzero(text), 1500, replace=False), rng.choice(np.flatnonzero(~text), 1500, replace=False)]
    y = text[idx]
    i_diff, i_std = bm.FEATURES.index("diff_31"), bm.FEATURES.index("std_15")
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax[0].imshow(im, cmap="gray", vmin=0, vmax=255); ax[0].set_title("train_6.png: every pixel is one sample\nlabel (ink / paper) comes from train_6_gt.png"); ax[0].axis("off")
    ax[1].hist(F[idx][~y, 0], bins=60, range=(0, 255), color="#bbbbbb", label="paper"); ax[1].hist(F[idx][y, 0], bins=60, range=(0, 255), color="#222222", alpha=0.8, label="ink")
    ax[1].set_xlabel("feature 'gray' (raw pixel value)"); ax[1].set_ylabel("pixels"); ax[1].legend(); ax[1].set_title("one raw feature: the two classes overlap")
    ax[2].scatter(F[idx][~y, i_diff], F[idx][~y, i_std], s=4, color="#bbbbbb", label="paper"); ax[2].scatter(F[idx][y, i_diff], F[idx][y, i_std], s=4, color="#222222", label="ink")
    ax[2].set_xlabel("feature 'diff_31' = gray - local mean (31x31)"); ax[2].set_ylabel("feature 'std_15' = local std (15x15)"); ax[2].legend()
    ax[2].set_title("two engineered features: the classes separate")
    save("t13_features.png")
    lo, hi = F[idx][y, 0].min(), F[idx][~y, 0].min()
    print("  t13: overlap gray: ink max", F[idx][y, 0].max(), "paper min", hi)


def t14_validation():
    from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_score
    from sklearn.tree import DecisionTreeClassifier
    import ocr
    g = np.load(os.path.join(LAB, "data", "glyphs.npz"))
    F = ocr.glyph_features(g["X"], g["meta"], "hog")
    depths = [1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25]
    tr, cvs = [], []
    for dep in depths:
        clf = DecisionTreeClassifier(max_depth=dep, random_state=0)
        cvs.append(cross_val_score(clf, F, g["y"], cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=5).mean())
        tr.append(clf.fit(F, g["y"]).score(F, g["y"]))
    a_rand = cross_val_score(ocr.build_model("svm"), F, g["y"], cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=5).mean()
    per_font = cross_val_score(ocr.build_model("svm"), F, g["y"], groups=g["font"], cv=GroupKFold(6), n_jobs=6)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2), gridspec_kw={"width_ratios": [1, 1.25, 1]})
    ax[0].axis("off"); ax[0].set_xlim(0, 10); ax[0].set_ylim(0, 6.2)
    for r in range(5):
        for c in range(5):
            ax[0].add_patch(plt.Rectangle((c * 1.5 + 0.2, 4.6 - r * 0.8), 1.4, 0.6, color="#d62728" if c == r else "#9ecae1"))
        ax[0].text(8.0, 4.9 - r * 0.8, f"fold {r + 1}", va="center")
    ax[0].add_patch(plt.Rectangle((0.2, 0.3), 7.4, 0.6, color="#2ca02c"))
    ax[0].text(3.9, 0.6, "test set: never used until the end", ha="center", va="center", color="white")
    ax[0].set_title("5-fold cross-validation on the training set\nblue = fit · red = validate · green = held-out test")
    ax[1].plot(depths, tr, "o-", label="training accuracy"); ax[1].plot(depths, cvs, "s-", label="5-fold CV accuracy")
    ax[1].set_xlabel("decision tree max_depth (model complexity)"); ax[1].set_ylabel("accuracy"); ax[1].legend(); ax[1].grid(alpha=0.3)
    ax[1].set_title(f"glyphs, one decision tree: training accuracy reaches {tr[-1]:.2f},\nvalidation accuracy stops near {max(cvs):.2f} -> overfitting")
    names = ["random\n5-fold"] + [f"hold out\nfont {i + 1}" for i in range(6)]
    ax[2].bar(names, [a_rand] + per_font.tolist(), color=["#1f77b4"] + ["#ff7f0e"] * 6)
    ax[2].axhline(per_font.mean(), color="#ff7f0e", ls="--", label=f"mean of font folds {per_font.mean():.3f}")
    ax[2].set_ylim(0.8, 1.0); ax[2].tick_params(axis="x", labelsize=8); ax[2].legend(fontsize=9)
    ax[2].set_title(f"glyph classifier (HOG + SVM): random split {a_rand:.3f}\nvs fonts never seen in training")
    save("t14_validation.png")
    print("  t14: depth/train/cv", [(dd, round(a, 3), round(float(b), 3)) for dd, a, b in zip(depths, tr, cvs)], "glyph", round(a_rand, 4), per_font.round(3))


def t15_metrics():
    from sklearn.metrics import precision_recall_curve, average_precision_score
    cm, Zn, Zt, yt, tests = crack_data()
    s = cm.fit_model("knn", Zn)(Zt)
    f1, pr, rc, th = cm.best_f1(yt, s)
    pred = s >= th
    tp, fp, fn, tn = int((pred & yt).sum()), int((pred & ~yt).sum()), int((~pred & yt).sum()), int((~pred & ~yt).sum())
    P, R, _ = precision_recall_curve(yt, s)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
    bins = np.linspace(0, np.percentile(s, 99.8), 70)
    ax[0].hist(s[~yt], bins=bins, color="#bbbbbb", label=f"normal patches ({(~yt).sum()})"); ax[0].hist(s[yt], bins=bins, color="#d62728", alpha=0.8, label=f"crack patches ({yt.sum()})")
    ax[0].axvline(th, color="k", ls="--", label=f"threshold {th:.2f}"); ax[0].set_yscale("log"); ax[0].set_xlabel("anomaly score (kNN distance)"); ax[0].set_ylabel("patches (log scale)"); ax[0].legend(fontsize=9)
    ax[0].set_title("every threshold trades missed cracks for false alarms")
    m = np.array([[tp, fn], [fp, tn]])
    ax[1].imshow(m, cmap="Blues", norm=matplotlib.colors.LogNorm())
    for (i, j), v in np.ndenumerate(m):
        ax[1].text(j, i, f"{['TP', 'FN', 'FP', 'TN'][i * 2 + j]} = {v}", ha="center", va="center", fontsize=13, color="white" if v > 500 else "black")
    ax[1].set_xticks([0, 1], ["predicted crack", "predicted normal"]); ax[1].set_yticks([0, 1], ["true crack", "true normal"])
    acc = (tp + tn) / len(yt)
    ax[1].set_title(f"precision {tp}/({tp}+{fp}) = {pr:.3f} · recall {tp}/({tp}+{fn}) = {rc:.3f}\nF1 = {f1:.3f} · accuracy = {acc:.3f} (all-normal gets {1 - yt.mean():.3f})")
    ax[2].plot(R, P, color="#1f77b4"); ax[2].scatter([rc], [pr], color="k", zorder=5, label=f"best F1 = {f1:.3f}")
    ax[2].fill_between(R, P, alpha=0.15); ax[2].set_xlabel("recall"); ax[2].set_ylabel("precision"); ax[2].legend(); ax[2].grid(alpha=0.3)
    ax[2].set_title(f"precision-recall curve: one point per threshold\narea under it = average precision = {average_precision_score(yt, s):.3f}")
    save("t15_metrics.png")
    print("  t15: tp fp fn tn", tp, fp, fn, tn, "acc", round(acc, 4))


def decision_panels(models, name, extra=None):
    """ขอบเขตการตัดสินใจบน feature 2 ตัว (circularity, solidity) ของรูปทรง 5 คลาส"""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sm, d, Ftr, Fte, Fro = shape_data()
    cols = [7, 8]
    Xtr, Xro = Ftr[:, cols], Fro[:, cols]
    classes = [str(c) for c in d["classes"]]
    xx, yy = np.meshgrid(np.linspace(0.15, 1.0, 400), np.linspace(0.35, 1.02, 400))
    cmap = matplotlib.colors.ListedColormap(CLASS_COLORS)
    n = len(models) + (1 if extra else 0)
    fig, ax = plt.subplots(1, n, figsize=(5.6 * n, 4.6))
    out = {}
    for a, (title, model) in zip(ax, models):
        clf = make_pipeline(StandardScaler(), model).fit(Xtr, d["y_train"])
        Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        a.contourf(xx, yy, Z, levels=np.arange(-0.5, 5), cmap=cmap, alpha=0.28)
        for i, c in enumerate(classes):
            a.scatter(*Xtr[d["y_train"] == i].T, s=7, color=CLASS_COLORS[i], label=c)
        acc_tr, acc_te = clf.score(Xtr, d["y_train"]), clf.score(Fte[:, cols], d["y_test"])
        out[title] = (round(acc_tr, 3), round(acc_te, 3), clf)
        a.set_title(f"{title}\naccuracy: train {acc_tr:.3f} · test {acc_te:.3f}"); a.set_xlabel("circularity"); a.set_ylabel("solidity")
    ax[0].legend(fontsize=8, loc="lower left")
    if extra:
        extra(ax[-1], out)
    save(name)
    print(" ", name, {k: v[:2] for k, v in out.items()})
    return out


def t16_knn():
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    decision_panels([("kNN, k = 1", KNeighborsClassifier(1)), ("kNN, k = 15", KNeighborsClassifier(15)),
                     ("logistic regression", LogisticRegression(max_iter=2000))], "t16_knn.png")


def t17_trees():
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier

    def importance(a, out):
        sm, d, Ftr, Fte, Fro = shape_data()
        rf = RandomForestClassifier(200, random_state=0, n_jobs=-1).fit(Ftr, d["y_train"])
        order = np.argsort(rf.feature_importances_)[::-1][:10][::-1]
        a.barh([sm.NAMES[i] for i in order], rf.feature_importances_[order], color="#1f77b4")
        a.set_title(f"random forest on all 27 features\ntop 10 feature importances (rough test {rf.score(Fro, d['y_rough']):.3f})")
        print("  t17 top features", [(sm.NAMES[i], round(float(rf.feature_importances_[i]), 3)) for i in order[::-1][:5]])
    decision_panels([("decision tree, max_depth = 2", DecisionTreeClassifier(max_depth=2, random_state=0)),
                     ("decision tree, no depth limit", DecisionTreeClassifier(random_state=0)),
                     ("random forest, 200 trees", RandomForestClassifier(200, random_state=0, n_jobs=-1))], "t17_trees.png", importance)


def t18_svm():
    from sklearn.svm import SVC
    out = decision_panels([("SVM, linear kernel", SVC(kernel="linear", C=10)), ("SVM, RBF kernel, gamma = 1", SVC(kernel="rbf", C=10, gamma=1)),
                           ("SVM, RBF kernel, gamma = 300", SVC(kernel="rbf", C=10, gamma=300))], "t18_svm.png")
    print("  t18 support vectors", {k: int(v[2][-1].n_support_.sum()) for k, v in out.items()})


def t19_descriptors():
    from skimage.feature import hog
    sm, d, Ftr, Fte, Fro = shape_data()
    star = d["X_train"][np.flatnonzero(d["y_train"] == 4)[2]]
    c = sm.largest_contour(star).reshape(-1, 2).astype(np.float64)
    seg = np.hypot(*np.diff(np.vstack([c, c[:1]]), axis=0).T); s = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, s[-1], 128, endpoint=False)
    z = np.interp(t, s, np.r_[c[:, 0], c[0, 0]]) + 1j * np.interp(t, s, np.r_[c[:, 1], c[0, 1]])
    F = np.fft.fft(z)
    fig = plt.figure(figsize=(18, 7.2))
    for i, h in enumerate((1, 2, 4, 8, 16)):
        keep = np.zeros_like(F); keep[0] = F[0]
        keep[1:h + 1] = F[1:h + 1]; keep[-h:] = F[-h:]
        rec = np.fft.ifft(keep)
        a = fig.add_subplot(2, 5, i + 1)
        a.plot(np.r_[z.real, z.real[0]], np.r_[z.imag, z.imag[0]], color="#bbbbbb", lw=3, label="contour")
        a.plot(np.r_[rec.real, rec.real[0]], np.r_[rec.imag, rec.imag[0]], color="#d62728", lw=1.6, label="reconstruction")
        a.set_aspect("equal"); a.invert_yaxis(); a.axis("off"); a.set_title(f"harmonics up to ±{h}  ({2 * h + 1} numbers)")
        if i == 0:
            a.legend(fontsize=8, loc="upper right")
    a = fig.add_subplot(2, 5, (6, 7))
    variants = {"original": star, "rotated 40 deg": cv2.warpAffine(star, cv2.getRotationMatrix2D((64, 64), 40, 1.0), (128, 128)),
                "scaled x 0.6": cv2.warpAffine(star, cv2.getRotationMatrix2D((64, 64), 0, 0.6), (128, 128))}
    w = 0.27
    for k, (nm, im) in enumerate(variants.items()):
        f = sm.shape_features(sm.largest_contour((im > 127).astype(np.uint8) * 255))
        a.bar(np.arange(4) + (k - 1) * w, f[:4], w, label=nm)
    circ = sm.shape_features(sm.largest_contour(d["X_train"][np.flatnonzero(d["y_train"] == 3)[0]]))
    a.plot(np.arange(4), circ[:4], "k_", ms=22, mew=2, label="a circle (for contrast)")
    a.set_xticks(range(4), ["hu1", "hu2", "hu3", "hu4"]); a.set_ylabel("-sign(h) log10 |h|"); a.legend(fontsize=8)
    a.set_title("Hu moments of the same star: rotation and scale barely change them")
    g = np.load(os.path.join(LAB, "data", "glyphs.npz"))
    glyph = g["X"][np.flatnonzero(g["y"] == list(g["chars"]).index("R"))[0]]
    _, vis = hog(glyph, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
    a = fig.add_subplot(2, 5, 8); a.imshow(glyph, cmap="gray"); a.set_title("glyph 'R' (32x32)")
    for q in range(8, 32, 8):
        a.axhline(q - 0.5, color="yellow", lw=0.5); a.axvline(q - 0.5, color="yellow", lw=0.5)
    a.axis("off")
    a = fig.add_subplot(2, 5, 9); a.imshow(vis, cmap="gray"); a.axis("off"); a.set_title("HOG: edge directions per 8x8 cell")
    a = fig.add_subplot(2, 5, 10)
    fd = sm.fourier_descriptor(sm.largest_contour(star))
    idx = list(range(-sm.N_FD, 0)) + list(range(2, sm.N_FD + 1))
    a.bar([str(k) for k in idx], fd, color="#1f77b4"); a.tick_params(axis="x", labelsize=7)
    a.set_title("Fourier descriptor of the star\n|F_k| / |F_1| (15 features)"); a.set_xlabel("harmonic k")
    save("t19_descriptors.png")


def t20_cluster():
    import csv
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture
    x = PAGE.reshape(-1, 1).astype(np.float64)[::7]
    t_otsu, _ = cv2.threshold(PAGE, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    km = KMeans(2, n_init=10, random_state=0).fit(x)
    gm = GaussianMixture(2, random_state=0).fit(x)
    lv = np.arange(256).reshape(-1, 1).astype(float)
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.3))
    ax[0].hist(x.ravel(), bins=128, range=(0, 255), density=True, color="#cccccc")
    for k in range(2):
        ax[0].plot(lv, gm.weights_[k] * np.exp(-(lv - gm.means_[k]) ** 2 / (2 * gm.covariances_[k].ravel())) / np.sqrt(2 * np.pi * gm.covariances_[k].ravel()), lw=2, label=f"GMM component {k + 1}: mean {gm.means_[k, 0]:.0f}")
    ax[0].axvline(t_otsu, color="#d62728", label=f"Otsu {t_otsu:.0f}"); ax[0].axvline(km.cluster_centers_.mean(), color="#1f77b4", ls="--", label=f"k-means midpoint {km.cluster_centers_.mean():.1f}")
    ax[0].set_xlabel("gray value of page_shaded.png"); ax[0].legend(fontsize=8.5); ax[0].set_title("thresholding = clustering gray values into 2 groups")
    rows = list(csv.DictReader(open(os.path.join(LAB, "results", "7_coins_color.csv"), encoding="utf-8")))
    r = np.array([float(v["r_eq"]) for v in rows]).reshape(-1, 1)
    ks = range(1, 7)
    tied = [GaussianMixture(k, covariance_type="tied", n_init=5, reg_covar=1e-3, random_state=0).fit(r) for k in ks]
    free = [GaussianMixture(k, covariance_type="diag", n_init=5, reg_covar=1e-3, random_state=0).fit(r) for k in ks]
    g3 = tied[2]; grid = np.linspace(45, 140, 500).reshape(-1, 1)
    ax[1].hist(r.ravel(), bins=40, range=(45, 140), color="#cccccc")
    resp = g3.predict_proba(grid) * np.exp(g3.score_samples(grid))[:, None]
    for k in np.argsort(g3.means_.ravel()):
        ax[1].plot(grid, resp[:, k] / resp.max() * 3, lw=2, label=f"mean {g3.means_[k, 0]:.1f} px")
    ax[1].set_xlabel("coin radius r_eq (px)"); ax[1].set_ylabel("coins"); ax[1].legend(fontsize=9)
    ax[1].set_title(f"GMM with 3 components on the 23 radii (shared sd {np.sqrt(g3.covariances_.ravel()[0]):.1f} px)")
    ax[2].plot(list(ks), [m.bic(r) for m in tied], "o-", label="shared variance (tied)"); ax[2].plot(list(ks), [m.bic(r) for m in free], "s-", label="one variance per component")
    ax[2].set_xlabel("number of components k"); ax[2].set_ylabel("BIC (lower is better)"); ax[2].legend(); ax[2].grid(alpha=0.3)
    ax[2].set_title("BIC picks k: 3 with a shared variance,\n5 when each tiny group may shrink its own variance")
    save("t20_cluster.png")


def t21_pca():
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    sm, d, Ftr, Fte, Fro = shape_data()
    classes = [str(c) for c in d["classes"]]
    sc = StandardScaler().fit(Ftr)
    A = np.vstack([sc.transform(Ftr), sc.transform(Fro)])
    y = np.r_[d["y_train"], d["y_rough"]]; rough = np.r_[np.zeros(len(Ftr), bool), np.ones(len(Fro), bool)]
    pca = PCA(random_state=0).fit(sc.transform(Ftr))
    Zp = pca.transform(A)[:, :2]
    Zt = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(A)
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"width_ratios": [0.8, 1, 1]})
    ev = pca.explained_variance_ratio_
    ax[0].bar(range(1, 11), ev[:10], color="#1f77b4"); ax[0].plot(range(1, 11), np.cumsum(ev)[:10], "o-", color="#d62728", label="cumulative")
    ax[0].set_xlabel("principal component"); ax[0].set_ylabel("share of variance"); ax[0].legend()
    ax[0].set_title(f"27 standardised features: 2 components keep {ev[:2].sum():.2f}")
    for a, Z, nm in ((ax[1], Zp, "PCA (linear projection)"), (ax[2], Zt, "t-SNE (keeps neighbours, not distances)")):
        for i, c in enumerate(classes):
            a.scatter(*Z[(y == i) & ~rough].T, s=8, color=CLASS_COLORS[i], label=c)
            a.scatter(*Z[(y == i) & rough].T, s=16, color=CLASS_COLORS[i], marker="x", alpha=0.7)
        a.set_title(f"{nm}\ndot = training set · x = rough test set"); a.set_xticks([]); a.set_yticks([])
    ax[1].legend(fontsize=8)
    save("t21_pca.png")
    print("  t21: explained 2 comps", round(float(ev[:2].sum()), 3))


def t22_dbscan():
    import layout
    from sklearn.cluster import DBSCAN
    b = layout.binarize(PAGE)
    n, _, st, cen = cv2.connectedComponentsWithStats(b, connectivity=8)
    cen = cen[1:]
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.2), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
    for a, eps in zip(ax, (8, 20, 45)):
        lab = DBSCAN(eps=eps, min_samples=3).fit_predict(cen[:, 1:2])
        a.imshow(PAGE, cmap="gray", alpha=0.35)
        a.scatter(cen[lab >= 0, 0], cen[lab >= 0, 1], c=lab[lab >= 0], cmap="tab20", s=9)
        a.scatter(cen[lab < 0, 0], cen[lab < 0, 1], color="k", marker="x", s=30)
        a.set_title(f"eps = {eps}: {lab.max() + 1} clusters, {(lab < 0).sum()} noise points (x)"); a.axis("off")
    ys = np.sort(cen[:, 1]); gaps = np.sort(np.diff(ys))[::-1][:25]
    ax[3].bar(range(1, 26), gaps, color="#1f77b4")
    for eps, c in ((8, "#2ca02c"), (20, "#d62728"), (45, "#9467bd")):
        ax[3].axhline(eps, color=c, ls="--", label=f"eps = {eps}")
    ax[3].set_xlabel("rank"); ax[3].set_ylabel("gap between neighbouring y values (px)"); ax[3].legend(fontsize=9)
    ax[3].set_title("25 largest gaps of the sorted y coordinates:\n7 gaps between lines, then gaps inside lines")
    save("t22_dbscan.png")


def t23_anomaly():
    from sklearn.metrics import average_precision_score
    from sklearn.neighbors import NearestNeighbors
    cm, Zn, Zt, yt, tests = crack_data()
    i, j = cm.FEATURES.index("blackhat_mean"), cm.FEATURES.index("coherence")
    nn = NearestNeighbors(n_neighbors=5).fit(Zn[:, [i, j]])
    xx, yy = np.meshgrid(np.linspace(-2.5, 12, 250), np.linspace(-2.5, 6, 250))
    D = nn.kneighbors(np.c_[xx.ravel(), yy.ravel()])[0].mean(1).reshape(xx.shape)
    aps = {m: average_precision_score(yt, cm.fit_model(m, Zn)(Zt)) for m in cm.MODELS}
    s = cm.fit_model("knn", Zn)(Zt)
    n1 = (512 // 16) ** 2
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.5), gridspec_kw={"width_ratios": [1.25, 1, 1, 0.9]})
    cf = ax[0].contourf(xx, yy, D, levels=[0, 0.1, 0.25, 0.5, 1, 2, 4, 12], cmap="YlOrRd", alpha=0.6)
    plt.colorbar(cf, ax=ax[0], fraction=0.046, label="distance to 5 nearest normal patches")
    ax[0].scatter(Zn[:, i], Zn[:, j], s=3, color="#555555", label="normal patches (training)")
    ax[0].scatter(Zt[yt, i], Zt[yt, j], s=10, color="#1f77b4", marker="x", label="crack patches (test)")
    ax[0].set_xlim(-2.5, 12); ax[0].set_ylim(-2.5, 6); ax[0].set_xlabel("blackhat_mean (standardised)"); ax[0].set_ylabel("coherence (standardised)"); ax[0].legend(fontsize=8)
    ax[0].set_title("learn only what normal looks like;\nfar from every normal patch = anomaly")
    ax[1].imshow(tests[0], cmap="gray", vmin=0, vmax=255); ax[1].set_title("test_1.png"); ax[1].axis("off")
    ax[2].imshow(s[:n1].reshape(32, 32), cmap="magma"); ax[2].set_title("kNN anomaly score per 16x16 patch (8 features)"); ax[2].axis("off")
    ax[3].bar(list(aps), list(aps.values()), color="#1f77b4")
    for k, v in enumerate(aps.values()):
        ax[3].text(k, v + 0.01, f"{v:.3f}", ha="center")
    ax[3].set_ylim(0, 1.05); ax[3].set_title("average precision of four detectors"); ax[3].set_ylabel("AP")
    save("t23_anomaly.png")


def t24_ransac():
    import csv
    import circle_fit as cf
    rng = np.random.default_rng(0)
    fr = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    e_ls, e_rs = [], []
    keep = None
    for f in fr:
        pts = cf.synthetic(f, rng)
        ls = cf.fit_ls(pts); rs, inl = cf.fit_ransac(pts, 2.0)
        e_ls.append(abs(ls[2] - 90)); e_rs.append(abs(rs[2] - 90))
        if abs(f - 0.4) < 1e-9:
            keep = (pts, ls, rs, inl)
    pts, ls, rs, inl = keep
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ax[0].scatter(*pts[inl].T, s=6, color="#2ca02c", label=f"inliers ({inl.sum()})"); ax[0].scatter(*pts[~inl].T, s=6, color="#999999", label=f"outliers ({(~inl).sum()})")
    th = np.linspace(0, 2 * np.pi, 300)
    ax[0].plot(300 + 90 * np.cos(th), 260 + 90 * np.sin(th), "k--", lw=1, label="true circle r = 90")
    ax[0].plot(ls[0] + ls[2] * np.cos(th), ls[1] + ls[2] * np.sin(th), color="#d62728", label=f"least squares r = {ls[2]:.1f}")
    ax[0].plot(rs[0] + rs[2] * np.cos(th), rs[1] + rs[2] * np.sin(th), color="#2ca02c", label=f"RANSAC r = {rs[2]:.1f}")
    ax[0].set_aspect("equal"); ax[0].invert_yaxis(); ax[0].legend(fontsize=8, loc="lower right"); ax[0].set_title("40% of the points lie on a neighbouring circle")
    ax[1].plot(fr, e_ls, "o-", color="#d62728", label="least squares"); ax[1].plot(fr, e_rs, "s-", color="#2ca02c", label="RANSAC (threshold 2 px)")
    ax[1].set_xlabel("fraction of outliers"); ax[1].set_ylabel("radius error (px)"); ax[1].legend(); ax[1].grid(alpha=0.3)
    ax[1].set_title("RANSAC holds until outliers become the majority")
    img = cv2.imread(os.path.join(LAB, "challenge", "coins.jpg"))
    rows = {int(r["id"]): r for r in csv.DictReader(open(os.path.join(LAB, "results", "7_coins_color.csv"), encoding="utf-8"))}
    row = rows[6]; cx, cy, r_eq = float(row["x"]), float(row["y"]), float(row["r_eq"])
    edges = cv2.Canny(cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5), 50, 150)
    ey, ex = np.nonzero(edges); dd = np.hypot(ex - cx, ey - cy); sel = (dd > 0.75 * r_eq) & (dd < 1.25 * r_eq)
    p = np.c_[ex[sel], ey[sel]].astype(float); l2 = cf.fit_ls(p); r2, in2 = cf.fit_ransac(p, 2.0)
    x0, x1, y0, y1 = int(cx - 175), int(cx + 175), int(cy - 175), int(cy + 175)
    ax[2].imshow(rgb(img)[y0:y1, x0:x1], alpha=0.55, extent=[x0, x1, y1, y0])
    ax[2].scatter(*p[~in2].T, s=1.5, color="#ffffff"); ax[2].scatter(*p[in2].T, s=2.5, color="#00ff00")
    ax[2].plot(l2[0] + l2[2] * np.cos(th), l2[1] + l2[2] * np.sin(th), color="#d62728", lw=2); ax[2].plot(r2[0] + r2[2] * np.cos(th), r2[1] + r2[2] * np.sin(th), color="#2ca02c", lw=2)
    ax[2].set_xlim(x0, x1); ax[2].set_ylim(y1, y0); ax[2].axis("off")
    ax[2].set_title(f"coin 6: {len(p)} edge points in a ring, {in2.mean() * 100:.0f}% inliers\nLS r = {l2[2]:.1f} · RANSAC r = {r2[2]:.1f} · r_eq = {r_eq:.1f}")
    save("t24_ransac.png")
    print("  t24: err ls/ransac by frac", [(f, round(a, 2), round(b, 2)) for f, a, b in zip(fr, e_ls, e_rs)])


def t25_gap():
    import binarize_ml as bm
    sm, d, Ftr, Fte, Fro = shape_data()
    scan = cv2.imread(os.path.join(IMG, "scan.jpeg"), 0)
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.3), gridspec_kw={"width_ratios": [1.1, 1, 1, 1]})
    a = PAGE[36:76, 42:122].astype(np.float32); b = scan[897:937, 100:180].astype(np.float32)
    stretch = lambda v: (255 * (v - v.min()) / (v.max() - v.min())).astype(np.uint8)
    ax[0].imshow(np.vstack([stretch(a), np.full((3, 80), 255, np.uint8), stretch(b)]), cmap="gray", interpolation="nearest"); ax[0].axis("off")
    ax[0].set_title("zoom, 40x80 px: page_shaded.png (top) vs scan.jpeg (bottom)\nscript-made ink has sharp edges; a photo has blur and in-between values")
    rng = np.random.default_rng(0); Xs, ys = [], []
    for k in range(1, 7):
        im = cv2.imread(os.path.join(LAB, "data", "train_pages", f"train_{k}.png"), 0)
        text = (cv2.imread(os.path.join(LAB, "data", "train_pages", f"train_{k}_gt.png"), 0) == 0).ravel()
        F = bm.features(im); idx = np.r_[rng.choice(np.flatnonzero(text), 10000, replace=False), rng.choice(np.flatnonzero(~text), 10000, replace=False)]
        Xs.append(F[idx]); ys.append(text[idx])
    clf = bm.build_model("rf").fit(np.vstack(Xs), np.concatenate(ys))
    crop = scan[860:960, 60:360]
    pred = clf.predict(bm.features(scan)).reshape(scan.shape)[860:960, 60:360]
    adap = cv2.adaptiveThreshold(scan, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 20)[860:960, 60:360]
    ax[1].imshow(np.vstack([crop, adap, (~pred).astype(np.uint8) * 255]), cmap="gray"); ax[1].axis("off")
    ax[1].set_title("scan.jpeg · adaptive 31/20 · pixel classifier\n(trained only on script-made pages: thinner strokes)")
    rect = Ftr[d["y_train"] == 1, 1]
    real = {name: sm.shape_features(c)[1] for name, _, c in sm.real_contours()[:3:2]}
    ax[2].hist(rect, bins=30, color="#ff7f0e", label="120 training rectangles")
    for (nm, v), col in zip(real.items(), ("#d62728", "#1f77b4")):
        ax[2].axvline(v, color=col, lw=2, label=f"{nm} (real image): {v:.1f}")
    ax[2].set_xlabel("feature hu2 (after log scaling)"); ax[2].set_ylabel("shapes"); ax[2].legend(fontsize=8)
    ax[2].set_title("a perfect real square lies outside\nthe range the generator ever produced")
    g = np.load(os.path.join(LAB, "data", "glyphs.npz"))
    tile = np.vstack([np.hstack([g["X"][np.flatnonzero((g["y"] == list(g["chars"]).index(ch)) & (g["font"] == f))[0]] for f in range(6)]) for ch in "aQ4"])
    ax[3].imshow(tile, cmap="gray"); ax[3].axis("off")
    ax[3].set_title("closing the gap: randomise what may vary\n(6 fonts, size, tilt, blur, stroke width)")
    save("t25_gap.png")
    print("  t25: hu2 real", {k: round(float(v), 2) for k, v in real.items()}, "train range", round(float(rect.min()), 2), round(float(rect.max()), 2))


if __name__ == "__main__":
    funcs = [t1_otsu, t2_adaptive, t3_morph, t4_canny, t5_contours, t6_shape, t7_hull, t8_dist, t9_peaks, t10_hough, t11_watershed,
             t12_sauvola, t13_features, t14_validation, t15_metrics, t16_knn, t17_trees, t18_svm, t19_descriptors, t20_cluster,
             t21_pca, t22_dbscan, t23_anomaly, t24_ransac, t25_gap]
    want = sys.argv[1:]
    for f in funcs:
        if not want or f.__name__.split("_")[0] in want:
            f()
