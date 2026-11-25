#!/usr/bin/env python3
"""สร้างเฉลยของลูกโป่ง 7 ลูกในภาพ balloon.jpg → data/balloon_ref.png (ค่า 0 = พื้นหลัง, 1-7 = ลูกโป่งแต่ละลูก)

  python tools/make_reference.py        # รันใน container ที่โฟลเดอร์ week02/lab1_color/02_lab

วิธีทำเฉลย (ไม่ใช้วิธีใดของ LAB จึงใช้วัดผลของ LAB ได้)
  1) ผู้สอนลากเส้นขอบของลูกโป่งแต่ละลูกด้วยมือเป็น polygon (พิกัด x, y ข้างล่าง) จากภาพขยายที่มีเส้นกริด
  2) ให้ GrabCut ปรับขอบเฉพาะในแถบ ±8 พิกเซลรอบเส้นที่ลาก (ในแถบ = ไม่แน่ใจ, ลึกกว่านั้น = แน่ใจ)
  3) ซ้อนลูกโป่งจากลูกหลังไปลูกหน้า แล้วตรวจเส้นขอบด้วยตาบนภาพขยาย 4 เท่า (data/balloon_ref_check.jpg)
เฉลยคือ "ส่วนที่มองเห็น" ของแต่ละลูก ลูกที่ถูกบังนับเฉพาะส่วนที่ไม่ถูกบัง
"""
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "..")
img = cv2.imread(os.path.join(LAB, "..", "..", "..", "images", "balloon.jpg"))

# เรียงจากลูกหลังสุดไปลูกหน้าสุด · หมายเลขในเฉลย = ลำดับในรายการนี้ (เริ่มที่ 1)
POLYGONS = {
    "orange_left": [(140, 265), (143, 235), (155, 205), (180, 180), (215, 165), (250, 163), (290, 170), (330, 300), (270, 395), (250, 395), (200, 300), (140, 285)],
    "orange_right": [(670, 205), (700, 200), (730, 212), (755, 235), (775, 265), (788, 300), (791, 340), (791, 497), (762, 497), (760, 470), (770, 400), (700, 300), (690, 240), (675, 212)],
    "red_round": [(482, 196), (497, 192), (515, 199), (530, 211), (540, 222), (560, 300), (520, 420), (476, 410), (440, 330), (400, 300), (440, 270)],
    "yellow_green": [(375, 60), (330, 68), (295, 95), (275, 130), (268, 175), (275, 220), (292, 258), (318, 287), (350, 300), (375, 302), (405, 295), (435, 275), (460, 245), (477, 210), (482, 180), (476, 140), (458, 100), (425, 72)],
    "red_heart": [(540, 222), (560, 198), (590, 183), (620, 180), (650, 188), (675, 210), (690, 240), (697, 270), (703, 300), (725, 320), (750, 345), (770, 375), (780, 410), (775, 445), (755, 475), (720, 495), (680, 503), (630, 502), (580, 497), (530, 487), (495, 470), (480, 445), (476, 410), (480, 375), (490, 335), (503, 290), (520, 250)],
    "purple": [(5, 390), (10, 345), (30, 310), (65, 287), (110, 278), (150, 285), (190, 305), (220, 335), (240, 370), (252, 405), (257, 440), (255, 465), (235, 485), (200, 497), (150, 500), (100, 497), (60, 482), (30, 460), (12, 430)],
    "cyan": [(370, 303), (330, 310), (297, 330), (275, 360), (265, 400), (270, 440), (290, 472), (320, 492), (365, 499), (410, 493), (445, 472), (467, 440), (475, 400), (468, 360), (448, 328), (415, 309)],
}
BAND = 8

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BAND + 1, 2 * BAND + 1))
ref = np.zeros(img.shape[:2], np.uint8)
for i, (name, pts) in enumerate(POLYGONS.items(), 1):
    poly = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(poly, [np.array(pts, np.int32)], 1)
    gc = np.full(poly.shape, cv2.GC_BGD, np.uint8)
    gc[cv2.dilate(poly, kernel) > 0] = cv2.GC_PR_BGD
    gc[poly > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(poly, kernel) > 0] = cv2.GC_FGD
    cv2.setRNGSeed(0)
    cv2.grabCut(img, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    ref[(gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)] = i          # ลูกที่อยู่หน้าเขียนทับลูกที่อยู่หลัง

os.makedirs(os.path.join(LAB, "data"), exist_ok=True)
cv2.imwrite(os.path.join(LAB, "data", "balloon_ref.png"), ref)
for i, name in enumerate(POLYGONS, 1):
    print(f"{i} {name:13s} {int((ref == i).sum()):6d} px")

check = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
for i in range(1, 8):
    cs, _ = cv2.findContours((ref == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(check, [c * 4 for c in cs], -1, (0, 0, 0), 2)
cv2.imwrite(os.path.join(LAB, "data", "balloon_ref_check.jpg"), check, [cv2.IMWRITE_JPEG_QUALITY, 85])
