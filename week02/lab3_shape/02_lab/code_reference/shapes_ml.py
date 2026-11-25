"""shapes_ml.py - จำแนกรูปทรงด้วย feature ของ contour + ตัวจำแนกของ scikit-learn เทียบกับกฎที่เขียนมือ

วิธีรัน (รันจากโฟลเดอร์ 02_lab ใน container):
    python code/shapes_ml.py --feat all --clf svm
        --feat  ชุด feature: hu | geom | fourier | all
        --clf   ตัวจำแนก:   knn | svm | rf

ผลที่ได้ (โฟลเดอร์ results/):
    9_cm_<feat>_<clf>.png        confusion matrix: กฎบน rough · ตัวจำแนกบน test และ rough
    9_pca_<feat>_<clf>.png       แผนที่ 2 มิติของ feature ด้วย PCA
    9_shapesml_<feat>_<clf>.json ตัวเลขทั้งหมด
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.normpath(os.path.join(HERE, ".."))
REPO_DIR = os.path.normpath(os.path.join(LAB_DIR, "..", "..", ".."))
DATA_PATH = os.path.join(LAB_DIR, "data", "shapes.npz")
RESULTS_DIR = os.path.join(LAB_DIR, "results")
SHAPES_IMG = os.path.join(REPO_DIR, "images", "bunchofshapes.jpg")
STAR_IMG = os.path.join(REPO_DIR, "images", "4star.jpg")

SEED = 0
EPS = 0.02               # epsilon ของ approxPolyDP (สัดส่วนของเส้นรอบรูป)
CIRCULARITY_MIN = 0.80   # เกณฑ์วงกลมของกฎที่เขียนมือ
N_POINTS = 128           # จำนวนจุดบนเส้นรอบรูปของ Fourier descriptor
FOURIER_K = list(range(-8, 0)) + list(range(2, 9))   # -8..-1 และ 2..8 = 15 ตัว

HU_NAMES = ["hu%d" % i for i in range(1, 8)]
GEOM_NAMES = ["circularity", "solidity", "extent", "aspect", "corners"]
FOURIER_NAMES = ["fd%+d" % k for k in FOURIER_K]
ALL_NAMES = HU_NAMES + GEOM_NAMES + FOURIER_NAMES            # 7 + 5 + 15 = 27
FEATURE_SETS = {"hu": slice(0, 7), "geom": slice(7, 12), "fourier": slice(12, 27),
                "all": slice(0, 27)}
CLF_NAMES = ["knn", "svm", "rf"]


def parse_args():
    p = argparse.ArgumentParser(description="จำแนกรูปทรง: feature ของ contour + scikit-learn")
    p.add_argument("--feat", choices=list(FEATURE_SETS), default="all", help="ชุด feature")
    p.add_argument("--clf", choices=CLF_NAMES, default="svm", help="ตัวจำแนก")
    return p.parse_args()


# ---------------------------------------------------------------- feature ของ contour
def largest_contour(binary):
    """contour ชั้นนอกที่ใหญ่ที่สุดของภาพขาวดำ (วัตถุ = ขาว) เก็บทุกจุดบนเส้นรอบรูป"""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(contours) == 0:
        return None
    return max(contours, key=cv2.contourArea)


def hu_features(contour):
    h = np.asarray(cv2.HuMoments(cv2.moments(contour))).ravel()
    return -np.sign(h) * np.log10(np.abs(h) + 1e-30)


def geom_values(contour, eps=EPS):
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    circularity = 4.0 * math.pi * area / perimeter ** 2 if perimeter > 0 else 0.0
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = area / hull_area if hull_area > 0 else 0.0
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    extent = area / (w * h) if w * h > 0 else 0.0
    aspect = min(w, h) / max(w, h) if max(w, h) > 0 else 0.0
    corners = len(cv2.approxPolyDP(contour, eps * perimeter, True))
    return np.array([circularity, solidity, extent, aspect, float(corners)])


def fourier_features(contour):
    pts = np.asarray(contour).reshape(-1, 2).astype(np.float64)
    closed = np.vstack([pts, pts[:1]])
    seg = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0:
        return np.zeros(len(FOURIER_K))
    s = np.linspace(0.0, cum[-1], N_POINTS, endpoint=False)  # 128 จุดห่างเท่ากันตามเส้นรอบรูป
    z = np.interp(s, cum, closed[:, 0]) + 1j * np.interp(s, cum, closed[:, 1])
    F = np.fft.fft(z)
    mag = np.abs(F)
    if mag[-1] > mag[1]:
        # contour ถูกเดินกลับทิศ: พลังงานหลักไปอยู่ที่ตัว -1 จึงกลับลำดับจุดให้ตัวที่ 1 เป็นตัวหลักเสมอ
        mag = np.abs(np.fft.fft(z[::-1]))
    if mag[1] <= 0:
        return np.zeros(len(FOURIER_K))
    return np.array([mag[k] for k in FOURIER_K]) / mag[1]


def contour_features(contour, eps=EPS):
    """feature 27 ตัวเรียงตาม ALL_NAMES (ถ้าไม่มี contour คืนศูนย์ทั้งหมด)"""
    if contour is None or len(contour) < 3:
        return np.zeros(len(ALL_NAMES))
    return np.concatenate([hu_features(contour), geom_values(contour, eps),
                           fourier_features(contour)])


def to_binary(img):
    img = np.asarray(img)
    if img.ndim == 3:
        img = img[..., 0]
    return np.where(img > img.max() / 2.0, 255, 0).astype(np.uint8)


def features_of_images(images):
    return np.array([contour_features(largest_contour(to_binary(im))) for im in images])


# ---------------------------------------------------------------- กฎที่เขียนมือ
def rule_name(corners, circularity):
    if corners == 3:
        return "triangle"
    if corners == 4:
        return "rectangle"
    if corners == 5:
        return "pentagon"
    return "circle" if circularity >= CIRCULARITY_MIN else "star"


def rule_predict(F, classes):
    """ทำนายด้วยกฎจากคอลัมน์ circularity และ corners ของตาราง feature 27 ตัว"""
    names = [rule_name(int(round(c)), circ) for circ, c in zip(F[:, 7], F[:, 11])]
    return np.array([classes.index(n) if n in classes else -1 for n in names])


# ---------------------------------------------------------------- ตัวจำแนก
def make_classifier(kind):
    if kind == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, random_state=SEED))
    return RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=4)


# ---------------------------------------------------------------- รูปทรงจริง 5 ชิ้น
def real_shapes():
    """คืน list ของ (ชื่อ, คลาสจริง, contour): 4 ชิ้นของ bunchofshapes (ช่อง S + Otsu) และดาวของ 4star"""
    out = []
    bgr = cv2.imread(SHAPES_IMG, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % SHAPES_IMG)
    s = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1])
    _, binary = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if cv2.contourArea(c) >= 100]
    contours.sort(key=lambda c: cv2.boundingRect(c)[0])   # ซ้ายไปขวา (ลำดับเดียวกับขั้นที่ 4)
    labels = [("red_square", "rectangle"), ("yellow_triangle", "triangle"),
              ("blue_square", "rectangle"), ("purple_circle", "circle")]
    if len(contours) != 4:
        print("คำเตือน: bunchofshapes.jpg ได้ %d ชิ้น (คาดไว้ 4)" % len(contours))
    for (name, truth), c in zip(labels, contours):
        out.append((name, truth, c))

    gray = cv2.imread(STAR_IMG, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit("อ่านภาพไม่ได้: %s" % STAR_IMG)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    if np.mean(border > 0) > 0.5:      # พื้นหลังขาว -> กลับสีให้วัตถุเป็นขาว
        binary = cv2.bitwise_not(binary)
    out.append(("star_4star", "star", largest_contour(binary)))
    return out


def main():
    args = parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    tag = "%s_%s" % (args.feat, args.clf)
    t0 = time.time()

    # ---------- ข้อมูล
    d = np.load(DATA_PATH, allow_pickle=True)
    classes = [str(c) for c in d["classes"]]

    def labels_of(y):
        y = np.asarray(y)
        if y.dtype.kind in "iu":
            return y.astype(int)
        return np.array([classes.index(str(v)) for v in y])

    y_train, y_test, y_rough = labels_of(d["y_train"]), labels_of(d["y_test"]), labels_of(d["y_rough"])
    F_train = features_of_images(d["X_train"])
    F_test = features_of_images(d["X_test"])
    F_rough = features_of_images(d["X_rough"])
    print("คลาส:", classes)
    print("train %d  test %d  rough %d ภาพ  feature %d ตัว (คิด feature %.1f วินาที)"
          % (len(y_train), len(y_test), len(y_rough), F_train.shape[1], time.time() - t0))
    report = {"feat": args.feat, "clf": args.clf, "classes": classes}

    # ---------- ตารางทุกชุด feature x ทุกตัวจำแนก
    print()
    print("== accuracy ของทุกชุด feature กับทุกตัวจำแนก ==")
    print("%-8s %-4s %8s %8s %8s" % ("feature", "clf", "CV-5", "test", "rough"))
    report["grid"] = []
    for feat, sl in FEATURE_SETS.items():
        for kind in CLF_NAMES:
            clf = make_classifier(kind)
            cv = float(cross_val_score(clf, F_train[:, sl], y_train, cv=5).mean())
            clf.fit(F_train[:, sl], y_train)
            a_test = float(clf.score(F_test[:, sl], y_test))
            a_rough = float(clf.score(F_rough[:, sl], y_rough))
            report["grid"].append({"feat": feat, "clf": kind, "cv5": round(cv, 4),
                                   "test": round(a_test, 4), "rough": round(a_rough, 4)})
            print("%-8s %-4s %8.4f %8.4f %8.4f" % (feat, kind, cv, a_test, a_rough))
    rule_test = rule_predict(F_test, classes)
    rule_rough = rule_predict(F_rough, classes)
    report["rule"] = {"test": round(float(accuracy_score(y_test, rule_test)), 4),
                      "rough": round(float(accuracy_score(y_rough, rule_rough)), 4)}
    print("%-8s %-4s %8s %8.4f %8.4f" % ("กฎเขียนมือ", "-", "-", report["rule"]["test"], report["rule"]["rough"]))

    # ---------- ชุดที่เลือก: confusion matrix และ macro-F1
    sl = FEATURE_SETS[args.feat]
    clf = make_classifier(args.clf).fit(F_train[:, sl], y_train)
    idx = list(range(len(classes)))
    pred_test, pred_rough = clf.predict(F_test[:, sl]), clf.predict(F_rough[:, sl])
    cm_test = confusion_matrix(y_test, pred_test, labels=idx)
    cm_rough = confusion_matrix(y_rough, pred_rough, labels=idx)
    cm_rule = confusion_matrix(y_rough, rule_rough, labels=idx)
    report["selected"] = {
        "test": {"accuracy": round(float(accuracy_score(y_test, pred_test)), 4),
                 "macro_f1": round(float(f1_score(y_test, pred_test, average="macro")), 4),
                 "confusion": cm_test.tolist()},
        "rough": {"accuracy": round(float(accuracy_score(y_rough, pred_rough)), 4),
                  "macro_f1": round(float(f1_score(y_rough, pred_rough, average="macro")), 4),
                  "confusion": cm_rough.tolist()},
        "rule_rough_confusion": cm_rule.tolist(),
        "rule_rough_macro_f1": round(float(f1_score(y_rough, rule_rough, labels=idx,
                                                     average="macro", zero_division=0)), 4),
    }
    print()
    print("== ชุดที่เลือก: feature=%s clf=%s (แถว = คลาสจริง, คอลัมน์ = ที่ทำนาย, ลำดับ %s) =="
          % (args.feat, args.clf, classes))
    for name in ("test", "rough"):
        r = report["selected"][name]
        print("%s: accuracy %.4f  macro-F1 %.4f" % (name, r["accuracy"], r["macro_f1"]))
        print(np.array(r["confusion"]))
    print("กฎเขียนมือบน rough: macro-F1 %.4f" % report["selected"]["rule_rough_macro_f1"])
    print(cm_rule)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, cm, title in ((axes[0], cm_rule, "hand rule on rough (acc %.3f)" % report["rule"]["rough"]),
                          (axes[1], cm_test, "%s on test (acc %.3f)" % (tag, report["selected"]["test"]["accuracy"])),
                          (axes[2], cm_rough, "%s on rough (acc %.3f)" % (tag, report["selected"]["rough"]["accuracy"]))):
        ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "9_cm_%s.png" % tag)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("บันทึก", out)

    # ---------- รูปทรงจริง 5 ชิ้น ด้วยทุกชุด feature (ตัวจำแนกที่เลือก)
    shapes = real_shapes()
    F_real = np.array([contour_features(c) for _, _, c in shapes])
    models = {f: make_classifier(args.clf).fit(F_train[:, s], y_train) for f, s in FEATURE_SETS.items()}
    print()
    print("== รูปทรงจริง 5 ชิ้น (ตัวจำแนก %s) ==" % args.clf)
    print("%-16s %-10s %-10s %-10s %-10s %-10s %-10s  %s"
          % ("ชิ้น", "จริง", "กฎ", "hu", "geom", "fourier", "all", "circ/มุม"))
    report["real"] = []
    for i, (name, truth, _) in enumerate(shapes):
        row = {"name": name, "truth": truth,
               "circularity": round(float(F_real[i, 7]), 4), "corners": int(F_real[i, 11]),
               "rule": rule_name(int(F_real[i, 11]), F_real[i, 7])}
        for f, s in FEATURE_SETS.items():
            row[f] = classes[int(models[f].predict(F_real[i:i + 1, s])[0])]
        report["real"].append(row)
        print("%-16s %-10s %-10s %-10s %-10s %-10s %-10s  %.3f/%d"
              % (name, truth, row["rule"], row["hu"], row["geom"], row["fourier"], row["all"],
                 row["circularity"], row["corners"]))

    # ---------- วงกลมสีม่วงเมื่อนับมุมที่ epsilon 0.15
    circle_c = shapes[3][2]
    f15 = contour_features(circle_c, eps=0.15)
    row = {"corners_eps015": int(f15[11]), "circularity": round(float(f15[7]), 4),
           "rule": rule_name(int(f15[11]), f15[7])}
    for f, s in FEATURE_SETS.items():
        row[f] = classes[int(models[f].predict(f15[None, s])[0])]
    report["purple_circle_eps015"] = row
    print()
    print("== วงกลมสีม่วง นับมุมที่ epsilon 0.15 ==")
    print("จำนวนมุม %d  circularity %.3f  ->  กฎ: %s | %s: hu=%s geom=%s fourier=%s all=%s"
          % (row["corners_eps015"], row["circularity"], row["rule"], args.clf,
             row["hu"], row["geom"], row["fourier"], row["all"]))

    # ---------- Hu moments ของสี่เหลี่ยมสีฟ้า เทียบกับช่วงของ rectangle ในชุดฝึก
    print()
    print("== Hu moments (หลังแปลง log) ของสี่เหลี่ยมสีฟ้า เทียบกับช่วงของ rectangle ในชุดฝึก ==")
    report["blue_square_hu"] = []
    if "rectangle" in classes:
        rect = F_train[y_train == classes.index("rectangle")][:, 0:7]
        blue = F_real[2, 0:7]
        print("%-4s %10s %10s %10s  %s" % ("hu", "สีฟ้า", "ต่ำสุด", "สูงสุด", "อยู่ในช่วง"))
        for j in range(7):
            lo, hi = float(rect[:, j].min()), float(rect[:, j].max())
            inside = bool(lo <= blue[j] <= hi)
            report["blue_square_hu"].append({"hu": j + 1, "blue": round(float(blue[j]), 3),
                                             "train_min": round(lo, 3), "train_max": round(hi, 3),
                                             "inside": inside})
            print("hu%-2d %10.3f %10.3f %10.3f  %s" % (j + 1, blue[j], lo, hi, "ใช่" if inside else "ไม่"))
    else:
        print("ไม่มีคลาสชื่อ rectangle ในข้อมูล")

    # ---------- แผนที่ 2 มิติของ feature ด้วย PCA
    scaler = StandardScaler().fit(F_train[:, sl])
    pca = PCA(n_components=2, random_state=SEED).fit(scaler.transform(F_train[:, sl]))
    P_train = pca.transform(scaler.transform(F_train[:, sl]))
    P_rough = pca.transform(scaler.transform(F_rough[:, sl]))
    P_real = pca.transform(scaler.transform(F_real[:, sl]))
    report["pca_explained_variance"] = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    colors = plt.cm.tab10(np.arange(len(classes)))
    fig, ax = plt.subplots(figsize=(10, 8))
    for k, cname in enumerate(classes):
        m = y_train == k
        ax.scatter(P_train[m, 0], P_train[m, 1], s=14, color=colors[k], alpha=0.6, label="train " + cname)
        m = y_rough == k
        ax.scatter(P_rough[m, 0], P_rough[m, 1], s=22, facecolors="none", edgecolors=colors[k],
                   marker="s", linewidths=0.8, label="rough " + cname)
    for i, (name, _, _) in enumerate(shapes):
        ax.scatter(P_real[i, 0], P_real[i, 1], s=220, marker="*", color="black")
        ax.annotate(name, (P_real[i, 0], P_real[i, 1]), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xlabel("PC1 (%.1f%%)" % (100 * pca.explained_variance_ratio_[0]))
    ax.set_ylabel("PC2 (%.1f%%)" % (100 * pca.explained_variance_ratio_[1]))
    ax.set_title("PCA of '%s' features (dots = train, squares = rough, stars = real shapes)" % args.feat)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "9_pca_%s.png" % tag)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print()
    print("บันทึก", out)

    report["total_seconds"] = round(time.time() - t0, 1)
    out = os.path.join(RESULTS_DIR, "9_shapesml_%s.json" % tag)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("บันทึก", out)
    print("เวลารวม %.1f วินาที" % report["total_seconds"])


if __name__ == "__main__":
    main()
