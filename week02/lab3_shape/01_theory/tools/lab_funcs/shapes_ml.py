# ฟังก์ชันของผู้สอนที่ make_figures.py ใช้สร้างภาพประกอบทฤษฎี (เดิมอยู่ที่ 02_lab/code_reference) · โค้ดที่ AI เขียนในรอบจริงของ LAB อยู่ที่ 02_lab/code_reference
"""ขั้นที่ 9 — จำแนกรูปทรงด้วย feature ของ contour และตัวจำแนกของ scikit-learn เทียบกับกฎที่เขียนมือ

วิธีรัน (จากโฟลเดอร์ week02/lab3_shape/02_lab):
    python code/shapes_ml.py --features all --model svm
    python code/shapes_ml.py --features hu --model knn
"""
import argparse
import json
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..", "..", "..", "02_lab")
IMAGES = os.path.join(LAB, "..", "..", "..", "images")
RESULTS = os.path.join(LAB, "results")
N_FD = 8                                                       # จำนวนฮาร์มอนิกของ Fourier descriptor ต่อด้าน
GROUPS = {"hu": slice(0, 7), "geom": slice(7, 12), "fourier": slice(12, 12 + 2 * N_FD - 1), "all": slice(0, None)}
NAMES = ([f"hu{i}" for i in range(1, 8)] + ["circularity", "solidity", "extent", "aspect", "vertices"]
         + [f"fd{k}" for k in list(range(-N_FD, 0)) + list(range(2, N_FD + 1))])


def largest_contour(binary):
    cs, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cs, key=cv2.contourArea)


def fourier_descriptor(c, n=128):
    """Fourier descriptor: สุ่มจุด n จุดห่างเท่ากันตามเส้นรอบรูป มองเป็นจำนวนเชิงซ้อน x+iy แล้วทำ FFT
    ตัดสัมประสิทธิ์ตัวที่ 0 (ตำแหน่ง) · ใช้เฉพาะขนาด (ไม่ขึ้นกับมุมหมุนและจุดเริ่ม) · หารด้วยขนาดของตัวที่ 1 (ไม่ขึ้นกับขนาดรูป)"""
    p = c.reshape(-1, 2).astype(np.float64)
    seg = np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, s[-1], n, endpoint=False)
    x = np.interp(t, s, np.r_[p[:, 0], p[0, 0]])
    y = np.interp(t, s, np.r_[p[:, 1], p[0, 1]])
    F = np.fft.fft(x + 1j * y) / n
    mag = np.abs(F)
    big = max(mag[1], mag[-1])                                 # ฮาร์มอนิกหลัก (ทิศการเดินรอบรูปอาจกลับกัน)
    if mag[-1] > mag[1]:
        mag = np.r_[mag[0], mag[:0:-1]]
    idx = list(range(-N_FD, 0)) + list(range(2, N_FD + 1))
    return mag[idx] / big


def shape_features(c, eps=0.02):
    """feature 27 ตัวของ contour 1 เส้น: Hu moments 7 · ค่าวัดรูปทรง 5 · Fourier descriptor 15"""
    area, peri = cv2.contourArea(c), cv2.arcLength(c, True)
    hu = cv2.HuMoments(cv2.moments(c)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)           # log scaling: ค่าดิบต่างกันหลายสิบเท่าตัว
    hull_area = cv2.contourArea(cv2.convexHull(c))
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    geom = [4 * np.pi * area / peri ** 2, area / hull_area, area / (rw * rh), max(rw, rh) / min(rw, rh),
            len(cv2.approxPolyDP(c, eps * peri, True))]
    return np.r_[hu, geom, fourier_descriptor(c)]


def rule_classify(f):
    """กฎที่เขียนมือแบบขั้นที่ 4: จำนวนมุมที่ epsilon 0.02 และ circularity"""
    v, circ = int(f[11]), f[7]
    if v == 3:
        return 0
    if v == 4:
        return 1
    if v == 5:
        return 2
    return 3 if circ >= 0.80 else 4


def featurize(X):
    return np.array([shape_features(largest_contour(im)) for im in X])


def build_model(name):
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(5))
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale"))
    return RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)


def real_contours():
    """รูปทรงจากภาพจริง: 4 ชิ้นของ bunchofshapes.jpg (ช่อง S + Otsu ซ้ายไปขวา) และดาวของ 4star.jpg"""
    out = []
    img = cv2.imread(os.path.join(IMAGES, "bunchofshapes.jpg"))
    s = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    _, b = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = sorted([c for c in cs if cv2.contourArea(c) >= 100], key=lambda c: cv2.boundingRect(c)[0])
    truth = ["rectangle", "triangle", "rectangle", "circle"]
    names = ["red square", "yellow triangle", "blue square", "purple circle"]
    out += list(zip(names, truth, cs))
    star = cv2.imread(os.path.join(IMAGES, "4star.jpg"), 0)
    _, b = cv2.threshold(star, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    out.append(("4star.jpg", "star", largest_contour(b)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=list(GROUPS), default="all")
    ap.add_argument("--model", choices=["knn", "svm", "rf"], default="svm")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    d = np.load(os.path.join(LAB, "data", "shapes.npz"))
    classes = [str(c) for c in d["classes"]]
    Ftr, Fte, Fro = featurize(d["X_train"]), featurize(d["X_test"]), featurize(d["X_rough"])
    ytr, yte, yro = d["y_train"], d["y_test"], d["y_rough"]
    report = {"features": args.features, "model": args.model}

    # 1) กฎที่เขียนมือ
    rule_te = np.array([rule_classify(f) for f in Fte]); rule_ro = np.array([rule_classify(f) for f in Fro])
    report["rule"] = {"test": round(float((rule_te == yte).mean()), 4), "rough": round(float((rule_ro == yro).mean()), 4)}
    print(f"กฎที่เขียนมือ: ชุดทดสอบ {report['rule']['test']:.3f} · ชุดขอบขรุขระ {report['rule']['rough']:.3f}")
    print("  จำนวนมุมเฉลี่ยของแต่ละคลาส (ชุดทดสอบ → ชุดขอบขรุขระ):",
          {c: f"{Fte[yte == i, 11].mean():.1f} → {Fro[yro == i, 11].mean():.1f}" for i, c in enumerate(classes)})

    # 2) ตาราง feature x ตัวจำแนก: cross-validation 5 พับบนชุดฝึก · accuracy บนชุดทดสอบ · บนชุดขอบขรุขระ
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    report["grid"] = {}
    print("\nfeature   model  CV(5 พับ)  test   rough  (accuracy)")
    for g, sl in GROUPS.items():
        for m in ("knn", "svm", "rf"):
            cvs = cross_val_score(build_model(m), Ftr[:, sl], ytr, cv=cv).mean()
            clf = build_model(m).fit(Ftr[:, sl], ytr)
            a_te, a_ro = clf.score(Fte[:, sl], yte), clf.score(Fro[:, sl], yro)
            report["grid"][f"{g}/{m}"] = {"cv": round(float(cvs), 4), "test": round(float(a_te), 4), "rough": round(float(a_ro), 4)}
            print(f"{g:8s}  {m:4s}   {cvs:.3f}      {a_te:.3f}  {a_ro:.3f}")

    # 3) รายละเอียดของชุดที่เลือก: confusion matrix และ macro-F1
    sl = GROUPS[args.features]
    clf = build_model(args.model).fit(Ftr[:, sl], ytr)
    pred_te, pred_ro = clf.predict(Fte[:, sl]), clf.predict(Fro[:, sl])
    cms = {"rule / rough": confusion_matrix(yro, rule_ro), f"{args.model} / test": confusion_matrix(yte, pred_te),
           f"{args.model} / rough": confusion_matrix(yro, pred_ro)}
    report["macro_f1"] = {"rule_rough": round(float(f1_score(yro, rule_ro, average="macro")), 4),
                          "model_test": round(float(f1_score(yte, pred_te, average="macro")), 4),
                          "model_rough": round(float(f1_score(yro, pred_ro, average="macro")), 4)}
    report["confusion"] = {k: v.tolist() for k, v in cms.items()}
    print(f"\n{args.features}/{args.model} macro-F1: test {report['macro_f1']['model_test']:.3f} · rough {report['macro_f1']['model_rough']:.3f}"
          f" · กฎ บน rough {report['macro_f1']['rule_rough']:.3f}")
    for k, cm in cms.items():
        print(f"confusion matrix [{k}] (แถว = คลาสจริง · คอลัมน์ = คลาสที่ทำนาย · ลำดับ {classes})\n{cm}")

    # 4) ภาพจริง
    report["real"] = []
    print("\nภาพจริง: ชิ้น · จริง · กฎ · ตัวจำแนก · circularity · จำนวนมุม")
    for name, truth, c in real_contours():
        f = shape_features(c)
        r, p = classes[rule_classify(f)], classes[int(clf.predict(f[sl].reshape(1, -1))[0])]
        report["real"].append({"shape": name, "truth": truth, "rule": r, "model": p, "circularity": round(float(f[7]), 3), "vertices": int(f[11])})
        print(f"  {name:16s} {truth:10s} {r:10s} {p:10s} {f[7]:.3f} {int(f[11])}")
    report["real_by_features"] = {}
    print(f"  ภาพจริงเมื่อเปลี่ยนชุด feature (ตัวจำแนก {args.model}):")
    for g, gsl in GROUPS.items():
        gclf = build_model(args.model).fit(Ftr[:, gsl], ytr)
        got = [classes[int(gclf.predict(shape_features(c)[gsl].reshape(1, -1))[0])] for _, _, c in real_contours()]
        ok = sum(a == t for a, (_, t, _) in zip(got, real_contours()))
        report["real_by_features"][g] = {"pred": got, "correct": ok}
        print(f"    {g:8s} ถูก {ok}/5  {got}")
    sq = shape_features(real_contours()[2][2])
    print("  Hu moments (หลัง log) ของสี่เหลี่ยมสีฟ้า:", sq[:7].round(1), "· ช่วงของชุดฝึกคลาส rectangle:",
          Ftr[ytr == 1, :7].min(0).round(1), "ถึง", Ftr[ytr == 1, :7].max(0).round(1))
    report["blue_square_hu"] = sq[:7].round(2).tolist()
    report["train_rect_hu_min"] = Ftr[ytr == 1, :7].min(0).round(2).tolist()
    report["train_rect_hu_max"] = Ftr[ytr == 1, :7].max(0).round(2).tolist()
    # วงกลมสีม่วงเมื่อ epsilon ใหญ่ (กฎพังที่ 0.15 ในขั้นที่ 4)
    circle = real_contours()[3][2]
    for eps in (0.02, 0.15):
        f = shape_features(circle, eps)
        print(f"  วงกลมสีม่วงที่ epsilon {eps}: มุม {int(f[11])} → กฎ {classes[rule_classify(f)]} · ตัวจำแนก {classes[int(clf.predict(f[sl].reshape(1, -1))[0])]}")
        report[f"circle_eps_{eps}"] = {"vertices": int(f[11]), "rule": classes[rule_classify(f)], "model": classes[int(clf.predict(f[sl].reshape(1, -1))[0])]}

    # 5) ภาพ: confusion matrix 3 แบบ และแผนที่ 2 มิติของ feature (PCA)
    fig, ax = plt.subplots(1, 4, figsize=(22, 5))
    for a, (k, cm) in zip(ax, cms.items()):
        a.imshow(cm, cmap="Blues", vmin=0, vmax=50)
        for i in range(5):
            for j in range(5):
                a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > 25 else "black", fontsize=11)
        a.set_xticks(range(5), classes, rotation=30); a.set_yticks(range(5), classes)
        a.set_title(f"{k}  acc {np.trace(cm) / cm.sum():.3f}"); a.set_xlabel("predicted"); a.set_ylabel("true")
    scaler = StandardScaler().fit(Ftr[:, sl])
    pca = PCA(2, random_state=0).fit(scaler.transform(Ftr[:, sl]))
    Z, Zr = pca.transform(scaler.transform(Ftr[:, sl])), pca.transform(scaler.transform(Fro[:, sl]))
    for i, c in enumerate(classes):
        ax[3].scatter(*Z[ytr == i].T, s=10, color=f"C{i}", label=c)
        ax[3].scatter(*Zr[yro == i].T, s=14, color=f"C{i}", marker="x", alpha=0.6)
    ax[3].set_title(f"PCA of '{args.features}' features (dot = train, x = rough)  var {pca.explained_variance_ratio_.sum():.2f}")
    ax[3].legend(fontsize=8); ax[3].set_xlabel("PC1"); ax[3].set_ylabel("PC2")
    report["pca_variance"] = round(float(pca.explained_variance_ratio_.sum()), 3)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, f"9_shapes_{args.features}_{args.model}.png"), dpi=90); plt.close(fig)
    with open(os.path.join(RESULTS, f"9_shapes_{args.features}_{args.model}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("บันทึก results/9_shapes_*")


if __name__ == "__main__":
    main()
