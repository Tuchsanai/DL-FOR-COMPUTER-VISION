"""ขั้นที่ 7: เปลี่ยนแผนที่คลาสสี results/6_classmap.png ให้เป็น mask ของลูกโป่งทีละลูกครบ 7 ลูก

รัน (จากโฟลเดอร์ week02/lab1_color/02_lab ใน container):
    python code/balloon_instances.py
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# ---------- 1) ค่าที่กำหนด ----------
LAB_DIR = Path(__file__).resolve().parents[1]      # .../week02/lab1_color/02_lab
REPO_DIR = LAB_DIR.parents[2]
IMAGE_PATH = REPO_DIR / "images" / "balloon.jpg"
REF_PATH = LAB_DIR / "data" / "balloon_ref.png"
RESULT_DIR = LAB_DIR / "results"
CLASSMAP_PATH = RESULT_DIR / "6_classmap.png"

SEED = 0
CLASS_NAMES = ["wall", "orange", "red", "yellow_green", "purple", "cyan"]          # คลาส 0-5 ในแผนที่คลาส
RED_CLASS = 2
# ป้ายในเฉลย 1-7 -> ชื่อลูกโป่ง
REF_NAMES = {1: "orange_left", 2: "orange_right", 3: "red_round", 4: "yellow_green",
             5: "red_heart", 6: "purple", 7: "cyan"}
REF_ROUND, REF_HEART = 3, 5
# สีที่ใช้วาดเส้นขอบของแต่ละลูก (BGR)
DRAW_BGR = {"orange_left": (0, 140, 255), "orange_right": (0, 200, 255), "red_round": (60, 60, 255),
            "yellow_green": (40, 220, 160), "red_heart": (180, 60, 255), "purple": (220, 100, 160),
            "cyan": (220, 200, 40)}

OPEN_KERNEL = 5          # kernel วงรีของ opening
MIN_AREA = 2000          # พื้นที่ขั้นต่ำของชิ้น (พิกเซล)
DT_WINDOW = 41           # หน้าต่างหายอดของ distance transform
DT_MIN = 10              # ยอดต้องมีค่ามากกว่านี้
GRAD_SIGMA = 2           # Gaussian ก่อนหา gradient ของ L
GRAD_MAX = 8             # marker = บริเวณที่ gradient ต่ำกว่านี้
MARKER_ERODE = 9         # kernel วงรีของ erosion
MARKER_MIN_AREA = 1500   # พื้นที่ขั้นต่ำของ marker
FEATHER = 5              # ขนาด Gaussian ที่เกลี่ยขอบ alpha
PASS_IOU = 0.90
BG_GRAY = 40             # พื้นสีเทาเข้ม


# ---------- 2) ฟังก์ชันช่วย ----------
def iou(a, b):
    """IoU ของ mask บูลีน 2 ชิ้น"""
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def match_to_reference(masks, ref, ref_ids):
    """จับคู่ mask กับป้ายในเฉลยให้ IoU รวมสูงสุด (Hungarian) คืน {ป้ายเฉลย: (ลำดับ mask, IoU)}"""
    result = {k: (None, 0.0) for k in ref_ids}
    if not masks:
        return result
    table = np.array([[iou(m, ref == k) for k in ref_ids] for m in masks])
    rows, cols = linear_sum_assignment(-table)          # ใส่ลบเพื่อหาค่าสูงสุด
    for r, c in zip(rows, cols):
        if table[r, c] > 0:
            result[ref_ids[c]] = (int(r), float(table[r, c]))
    return result


def fill_watershed_lines(labels, region):
    """พิกเซลใน region ที่ยังไม่มีป้ายของชิ้น (เส้นแบ่งของ watershed หรือป้ายพื้นหลัง) ให้รับป้ายของชิ้นที่ใกล้ที่สุด"""
    valid = labels >= 2                                  # ป้าย 1 = พื้นหลัง, -1 = เส้นแบ่ง
    if not valid.any():
        return np.zeros_like(labels)
    _, (ri, ci) = ndimage.distance_transform_edt(~valid, return_indices=True)
    filled = labels[ri, ci]
    filled[~region] = 0
    return filled


def labels_to_masks(labels):
    """แปลงภาพป้าย (>= 2 คือชิ้น) เป็นรายการ mask บูลีน"""
    return [labels == v for v in np.unique(labels) if v >= 2]


def color_pieces(classmap):
    """ข้อ 1: opening -> เส้นขอบนอก -> เก็บชิ้นใหญ่ -> ถมรู คืนรายการ (คลาส, mask บูลีน)"""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    pieces = []
    for cls in range(1, len(CLASS_NAMES)):
        binary = np.where(classmap == cls, 255, 0).astype(np.uint8)
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            filled = np.zeros_like(binary)
            cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)   # วาดทึบ = ถมรูข้างใน
            if cv2.countNonZero(filled) >= MIN_AREA:
                pieces.append((cls, filled > 0))
    return pieces


# ---------- 3) ข้อ 2: 3 วิธีที่ไม่ใช้ขอบในภาพ ----------
def split_kmeans_xy(red):
    """k-means 2 กลุ่มบนตำแหน่ง (x, y)"""
    ys, xs = np.nonzero(red)
    km = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(np.column_stack([xs, ys]).astype(np.float64))
    labels = np.zeros(red.shape, np.int32)
    labels[ys, xs] = km.labels_ + 2
    return labels


def split_gmm_xylab(red, lab):
    """Gaussian mixture 2 กลุ่มบน (x, y, L, a, b) ที่ปรับสเกลแล้ว"""
    ys, xs = np.nonzero(red)
    feats = np.column_stack([xs, ys, lab[ys, xs]]).astype(np.float64)
    feats = StandardScaler().fit_transform(feats)
    gmm = GaussianMixture(n_components=2, covariance_type="full", n_init=3, random_state=SEED).fit(feats)
    labels = np.zeros(red.shape, np.int32)
    labels[ys, xs] = gmm.predict(feats) + 2
    return labels


def split_watershed_dt(red):
    """watershed จากยอดของ distance transform (หน้าต่าง DT_WINDOW ค่ามากกว่า DT_MIN) คืน (ป้าย, จำนวนยอด)"""
    red_u8 = red.astype(np.uint8) * 255
    dist = cv2.distanceTransform(red_u8, cv2.DIST_L2, 5)
    local_max = cv2.dilate(dist, np.ones((DT_WINDOW, DT_WINDOW), np.uint8))
    peaks = ((dist == local_max) & (dist > DT_MIN)).astype(np.uint8)
    n_labels, peak_labels = cv2.connectedComponents(peaks)
    markers = np.zeros(red.shape, np.int32)
    markers[~red] = 1                                    # พื้นหลัง
    markers[peak_labels > 0] = peak_labels[peak_labels > 0] + 1      # ยอด = ป้าย 2, 3, ...
    # cv2.watershed ต้องการภาพ 8 บิต 3 ช่อง: ใช้ distance transform กลับด้าน (ยอด = หุบ)
    relief = 255 - cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.watershed(cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR), markers)
    return fill_watershed_lines(markers, red), n_labels - 1


# ---------- 4) ข้อ 3: watershed ที่วาง marker จากขอบ ----------
def split_watershed_edges(red, lab):
    """marker = บริเวณสีแดงที่ gradient ของ L ต่ำ คืน (ป้าย, จำนวน marker, ภาพ gradient)"""
    # ใช้ L แบบ 8 บิตของ OpenCV (0-255): เกณฑ์ gradient < 8 ตั้งไว้สำหรับสเกลนี้
    light = cv2.GaussianBlur(lab[:, :, 0] * 2.55, (0, 0), GRAD_SIGMA)
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    flat = (red & (grad < GRAD_MAX)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MARKER_ERODE, MARKER_ERODE))
    flat = cv2.erode(flat, kernel)
    n_labels, comp, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=8)
    markers = np.zeros(red.shape, np.int32)
    markers[~red] = 1                                    # ส่วนที่ไม่ใช่สีแดง = marker ของพื้นหลัง
    next_label = 2
    for i in range(1, n_labels):
        if stats[i, cv2.CC_STAT_AREA] >= MARKER_MIN_AREA:
            markers[comp == i] = next_label
            next_label += 1
    # ให้น้ำท่วมตามความต่างของ L ที่เกลี่ยแล้ว (cv2.watershed ต้องการภาพ 8 บิต 3 ช่อง)
    light_u8 = np.clip(light, 0, 255).astype(np.uint8)
    cv2.watershed(cv2.cvtColor(light_u8, cv2.COLOR_GRAY2BGR), markers)
    return fill_watershed_lines(markers, red), next_label - 2, grad


def score_split(labels, ref):
    """IoU ของลูกกลมและลูกหัวใจ เมื่อจับคู่ชิ้นที่แยกได้กับเฉลยให้ดีที่สุด"""
    masks = labels_to_masks(labels)
    matched = match_to_reference(masks, ref, [REF_ROUND, REF_HEART])
    return {"n_parts": len(masks),
            "iou_red_round": round(matched[REF_ROUND][1], 4),
            "iou_red_heart": round(matched[REF_HEART][1], 4)}


# ---------- 5) ภาพผลลัพธ์ ----------
def soft_alpha(mask):
    """alpha 0-1 ที่ขอบเกลี่ยด้วย Gaussian ขนาด FEATHER"""
    return cv2.GaussianBlur(mask.astype(np.uint8) * 255, (FEATHER, FEATHER), 0).astype(np.float32) / 255.0


def draw_outputs(img, instances):
    """ภาพซ้อนสี + ชื่อ + IoU คู่กับภาพที่วางลูกโป่งบนพื้นสีเทาเข้มด้วย alpha blending"""
    overlay = img.copy()
    canvas = np.full(img.shape, BG_GRAY, np.float32)
    for inst in instances:
        mask, color = inst["mask"], DRAW_BGR.get(inst["name"], (255, 255, 255))
        tint = overlay.copy()
        tint[mask] = color
        overlay = cv2.addWeighted(overlay, 0.6, tint, 0.4, 0)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 2)
        alpha = soft_alpha(mask)[:, :, None]
        canvas = alpha * img.astype(np.float32) + (1.0 - alpha) * canvas      # alpha blending
    for inst in instances:                               # เขียนข้อความทีหลังเพื่อไม่ให้ถูกสีทับ
        x, y, w, h = inst["bbox"]
        cx, cy = x + w // 2, y + h // 2
        for line, text in enumerate([inst["name"], f"IoU {inst['iou']:.3f}"]):
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            org = (int(cx - tw // 2), int(cy + 18 * line))
            cv2.putText(overlay, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(overlay, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack([overlay, np.clip(canvas, 0, 255).astype(np.uint8)])


def save_cutout(img, inst, path):
    """ภาพตัดรายลูกเป็น PNG 4 ช่อง (BGRA) ตัดตามกรอบ ขอบ alpha เกลี่ยแล้ว"""
    pad = FEATHER
    x, y, w, h = inst["bbox"]
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, img.shape[1]), min(y + h + pad, img.shape[0])
    alpha = (soft_alpha(inst["mask"]) * 255).astype(np.uint8)
    bgra = np.dstack([img, alpha])[y0:y1, x0:x1]
    cv2.imwrite(str(path), bgra)


def main():
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR)
    classmap = cv2.imread(str(CLASSMAP_PATH), cv2.IMREAD_UNCHANGED)
    ref = cv2.imread(str(REF_PATH), cv2.IMREAD_UNCHANGED)
    if img is None or classmap is None or ref is None:
        raise FileNotFoundError("อ่าน balloon.jpg, 6_classmap.png หรือ balloon_ref.png ไม่ได้")
    if classmap.ndim == 3:
        classmap = classmap[:, :, 0]
    if ref.ndim == 3:
        ref = ref[:, :, 0]
    if classmap.shape != img.shape[:2] or ref.shape != img.shape[:2]:
        raise ValueError(f"ขนาดไม่ตรงกัน: ภาพ {img.shape[:2]} แผนที่คลาส {classmap.shape} เฉลย {ref.shape}")
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)       # L 0-100, a*, b*

    # ----- ข้อ 1: ชิ้นของแต่ละคลาสสี -----
    pieces = color_pieces(classmap)
    print(f"ภาพ {img.shape} · ชิ้นหลัง opening + กรองพื้นที่ >= {MIN_AREA}: {len(pieces)} ชิ้น")
    for cls, mask in pieces:
        print(f"  คลาส {cls} {CLASS_NAMES[cls]:<13} พื้นที่ {int(mask.sum()):>6}")

    red_pieces = [m for cls, m in pieces if cls == RED_CLASS]
    if not red_pieces:
        raise RuntimeError("ไม่พบชิ้นสีแดงในแผนที่คลาส")
    red = max(red_pieces, key=lambda m: m.sum())         # ชิ้นสีแดงที่ใหญ่ที่สุด = ลูกกลม + ลูกหัวใจ
    other_red = [m for m in red_pieces if m is not red]

    # ----- ข้อ 2 และ 3: แยกชิ้นสีแดง 4 วิธี -----
    labels_km = split_kmeans_xy(red)
    labels_gmm = split_gmm_xylab(red, lab)
    labels_dt, n_peaks = split_watershed_dt(red)
    labels_edge, n_markers, _ = split_watershed_edges(red, lab)
    split_scores = {
        "kmeans_xy": score_split(labels_km, ref),
        "gmm_xylab": score_split(labels_gmm, ref),
        "watershed_distance": {**score_split(labels_dt, ref), "n_peaks": int(n_peaks)},
        "watershed_edge_markers": {**score_split(labels_edge, ref), "n_markers": int(n_markers)},
    }
    print(f"\nแยกชิ้นสีแดง (พื้นที่ {int(red.sum())} พิกเซล) · IoU กับเฉลย")
    print(f"  {'วิธี':<26}{'จำนวนชิ้น':>10}{'ลูกกลม':>10}{'ลูกหัวใจ':>10}")
    for name, s in split_scores.items():
        print(f"  {name:<26}{s['n_parts']:>10}{s['iou_red_round']:>10.4f}{s['iou_red_heart']:>10.4f}")
    print(f"  ยอดของ distance transform {n_peaks} ยอด · marker จากขอบ {n_markers} ชิ้น")

    # ----- ข้อ 4: รวมชิ้นทั้งหมด แล้วจับคู่กับเฉลย -----
    final = [(cls, m) for cls, m in pieces if cls != RED_CLASS]
    final += [(RED_CLASS, m) for m in labels_to_masks(labels_edge)]
    final += [(RED_CLASS, m) for m in other_red]
    ref_ids = sorted(REF_NAMES)
    matched = match_to_reference([m for _, m in final], ref, ref_ids)

    instances = []
    print(f"\nชิ้นสุดท้าย {len(final)} ชิ้น · จับคู่กับเฉลย 7 ลูก")
    print(f"  {'ชื่อ':<14}{'คลาสสี':<15}{'พื้นที่':>8}  {'กรอบ (x, y, w, h)':<22}{'IoU':>7}")
    for k in ref_ids:
        idx, score = matched[k]
        if idx is None:
            print(f"  {REF_NAMES[k]:<14}ไม่มีชิ้นที่จับคู่ได้")
            instances.append({"name": REF_NAMES[k], "ref_label": k, "found": False, "iou": 0.0})
            continue
        cls, mask = final[idx]
        bbox = [int(v) for v in cv2.boundingRect(mask.astype(np.uint8))]
        instances.append({"name": REF_NAMES[k], "ref_label": k, "found": True, "class_id": int(cls),
                          "class_name": CLASS_NAMES[cls], "area": int(mask.sum()), "bbox": bbox,
                          "iou": round(score, 4), "mask": mask})
        print(f"  {REF_NAMES[k]:<14}{CLASS_NAMES[cls]:<15}{int(mask.sum()):>8}  {str(tuple(bbox)):<22}{score:>7.4f}")
    found = [inst for inst in instances if inst["found"]]
    min_iou = min(inst["iou"] for inst in instances)
    passed = len(final) == 7 and len(found) == 7 and min_iou >= PASS_IOU
    print(f"  IoU ต่ำสุด {min_iou:.4f} · เฉลี่ย {np.mean([i['iou'] for i in instances]):.4f} · "
          f"เกณฑ์ (7 ชิ้น และ IoU ทุกลูก >= {PASS_IOU}): {'ผ่าน' if passed else 'ไม่ผ่าน'}")

    # ----- ข้อ 5: บันทึกผล -----
    out_img = RESULT_DIR / "7_instances.jpg"
    cv2.imwrite(str(out_img), draw_outputs(img, found))
    for inst in found:
        save_cutout(img, inst, RESULT_DIR / f"7_cutout_{inst['name']}.png")
    out_json = RESULT_DIR / "7_instances.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "image": "images/balloon.jpg", "classmap": "results/6_classmap.png",
            "settings": {"open_kernel": OPEN_KERNEL, "min_area": MIN_AREA, "dt_window": DT_WINDOW, "dt_min": DT_MIN,
                         "grad_sigma": GRAD_SIGMA, "grad_max": GRAD_MAX, "marker_erode": MARKER_ERODE,
                         "marker_min_area": MARKER_MIN_AREA, "feather": FEATHER},
            "pieces_before_split": [{"class_id": int(c), "class_name": CLASS_NAMES[c], "area": int(m.sum())}
                                    for c, m in pieces],
            "red_piece_area": int(red.sum()),
            "red_split": split_scores,
            "n_instances": len(final),
            "instances": [{k: v for k, v in inst.items() if k != "mask"} for inst in instances],
            "min_iou": round(float(min_iou), 4),
            "mean_iou": round(float(np.mean([i["iou"] for i in instances])), 4),
            "pass": bool(passed),
            "elapsed_seconds": round(time.time() - t0, 2),
        }, f, ensure_ascii=False, indent=2)
    print(f"\nบันทึก {out_img}\nบันทึก {out_json}\nบันทึกภาพตัด {len(found)} ไฟล์ (7_cutout_*.png)"
          f"\nใช้เวลา {time.time() - t0:.1f} วินาที")


if __name__ == "__main__":
    main()
