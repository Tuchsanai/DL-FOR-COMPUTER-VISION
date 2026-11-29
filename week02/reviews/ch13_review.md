ผล: ผ่านแบบมีจุดต้องแก้

| # | ระดับ | ไฟล์และตำแหน่ง | ปัญหา | วิธีแก้ที่เสนอ |
|---|---|---|---|---|
| 1 | ควรแก้ | `readme_parts/ch13.md` หัวข้อ `13.3 โค้ดตัวอย่าง` (บรรทัด 75–118) | บล็อกที่ 1 ไม่ได้ `import cv2, numpy as np` และเรียก `cv2.imread("images/bunchofshapes.jpg")` ซึ่งเส้นทางไม่ตรงกับโครงสร้างโฟลเดอร์จริง (`../images/bunchofshapes.jpg` จาก `week02/` หรือ `../../images/bunchofshapes.jpg` จาก `notebooks/`) ส่วนบล็อกที่ 3–4 อ้างตัวแปร `hand_bin` และ `mask` โดยไม่ได้โหลดหรือสร้างไว้ในหัวข้อ `13.3` ทำให้รันแยกบล็อกไม่ได้ | เพิ่ม `import` แก้เส้นทางภาพให้ถูกต้อง และเพิ่มขั้นตอนโหลด/threshold ภาพในบล็อกที่ 3–4 เพื่อให้แต่ละบล็อกรันได้จริง |
| 2 | เล็กน้อย | `readme_parts/ch13.md` หัวข้อ `13.2` (บรรทัด 61–62) และ `notebooks/13_contours.ipynb` Cell 1 | 1) ตารางหัวข้อ `13.2` ขาด `cv2.imread` (บทที่ 2) และจัด `cv2.countNonZero` ไว้เป็นแถวแยก ทั้งที่เป็นฟังก์ชันที่สอนมาก่อนหน้า (บทที่ 11)<br>2) Cell 1 ของ notebook ระบุ `cv2.line` ในรายการฟังก์ชันจากบทก่อนหน้า แต่ในบทที่ 13 ไม่มีการเรียกใช้ `cv2.line` | เพิ่ม `cv2.imread` และรวม `cv2.countNonZero` ไว้ในแถวฟังก์ชันจากบทก่อนหน้าของตาราง `13.2` และตัด `cv2.line` ออกจาก Cell 1 ของ notebook |
| 3 | เล็กน้อย | `notebooks/13_contours.ipynb` Cell 22 และ `readme_parts/ch13.md` หัวข้อ `13.4` (บรรทัด 167, 172, 173) | โค้ดใช้ `round(A, 0)`, `round(rw, 0)`, `round(rh, 0)`, `round(r, 0)` ซึ่งได้ชนิด `float` ทำให้ใน JSON และใน `ch13.md` แสดงเป็น `149724.0`, `770.0 × 395.0`, `386.0` (มี `.0` เกินความจำเป็น) และในภาพ `ch13_banana_boxes.png` ชื่อกราฟปัด `fill` เป็นทศนิยม 2 ตำแหน่ง (`0.38`, `0.49`, `0.32`) ขณะที่ตาราง `13.4` แสดง 3 ตำแหน่ง | ใช้ `int(round(...))` หรือ format `:.0f` ใน `ch13.md` สำหรับค่าที่ปัดเป็นจำนวนเต็ม |
| 4 | เล็กน้อย | `results/ch13.json` เทียบกับ `readme_parts/ch13.md` | มี 2 คีย์ใน `ch13.json` ที่ไม่ได้ใช้ placeholder ใน `ch13.md` ได้แก่ `match_circle_star` (`0.202`) และ `pitfall_zero_division` (`"True"`) | นำ `{{ch13.match_circle_star}}` และ `{{ch13.pitfall_zero_division}}` ไปใช้อ้างอิงในหัวข้อ `13.4` และ `13.5` หรือเอาออกจาก JSON หากไม่ใช้ |

### สิ่งที่ตรวจแล้วถูกต้อง
- **ทฤษฎีก่อนโค้ด:** ครบถ้วนทุกฟังก์ชันหลักของบทที่ 13 (`cv2.findContours`, `cv2.drawContours`, `cv2.contourArea`, `cv2.arcLength`, `cv2.boundingRect`, `cv2.minAreaRect`, `cv2.boxPoints`, `cv2.minEnclosingCircle`, `cv2.moments`, `cv2.HuMoments`, `cv2.approxPolyDP`, `cv2.convexHull`, `cv2.convexityDefects`, `cv2.matchShapes`, `cv2.connectedComponentsWithStats`) มีคำอธิบายอัลกอริทึม (Suzuki–Abe, shoelace, Douglas–Peucker, Sklansky, two-pass CCL), สูตร, ตัวอย่างตัวเลข (สี่เหลี่ยม 10×10 และช่วง Douglas–Peucker), และพารามิเตอร์ครบก่อนใช้งานในโค้ดทั้งหมด รวมถึงฟังก์ชันจากบทก่อนหน้าถูกระบุไว้ใน Cell 1
- **การตรวจคำนวณและพฤติกรรม OpenCV 5.1.0 ใน `/tmp`:** ตรวจสอบแล้วว่า `cv2.convexityDefects` ใน OpenCV 5.1.0 คืน shape `(22, 4)` ตามที่หมายเหตุใน `13.2` ระบุ, `banana.jpg` มีขนาด `(644, 855, 3)` ตรงตามข้อความ, และรัน `13_contours.ipynb` ใหม่ด้วย `jupyter nbconvert --execute` ใน `/tmp/nb_exec_test` ผ่านด้วย exit code 0 ค่าเชิงกำหนดทั้งหมด (99 จาก 104 คีย์ ที่เหลือเป็นเวลา `ms_*`) ตรงกับ `results/ch13.json` ทุกค่า (เช่น `shapes_otsu_t = 176`, `word_n_outer = 20`, `word_n_holes = 29`, `hand_n_fingers = 5`, `hand_solidity = 0.679`, `match_banana_rotated = 0.0127`, `cc_canny_4conn = 120`, `cc_canny_8conn = 4`, `pitfall_3x3_area = 4.0`, `pitfall_3x3_pixels = 9`)
- **ภาพผลลัพธ์ทั้ง 8 ภาพ:** (`ch13_find_contours.png`, `ch13_hierarchy.png`, `ch13_shape_classification.png`, `ch13_epsilon.png`, `ch13_hand_defects.png`, `ch13_banana_boxes.png`, `ch13_match_shapes.png`, `ch13_connected_components.png`) ชัดเจน สื่อความหมายตรงตามคำอธิบายและตัวเลขใน JSON
- **Placeholder ความครบถ้วน และภาษา:** `ch13.md` ใช้ `{{ch13.*}}` 104 จุด (102 คีย์ไม่ซ้ำ) ทุกคีย์มีอยู่ใน `ch13.json` ครอบคลุมหัวข้อ ภาพ และฟังก์ชันทั้งหมดใน `outline.md` และไม่พบคำโฆษณา อีโมจิ หรือเครื่องหมายอัศเจรีย์

## การแก้ไข (โดยผู้เขียน)

ตรวจซ้ำแล้วผู้ตรวจถูกต้องทุกข้อ แก้ notebook และ `readme_parts/ch13.md` แล้วรัน `nbconvert --execute` ใหม่ (exit 0 ไม่มี error cell) ค่าที่ไม่ใช่เวลาใน `results/ch13.json` เท่าเดิม มีเพียง 4 คีย์ที่เปลี่ยนชนิดจาก float เป็น int ตามข้อ 3 placeholder ทุกตัวใน README มีอยู่ใน JSON และ JSON ไม่มีคีย์ที่ไม่ได้อ้างถึง

| # ของผู้ตรวจ | สถานะ (แก้แล้ว / ไม่แก้) | สิ่งที่เปลี่ยน หรือเหตุผลที่ไม่แก้ |
|---|---|---|
| 1 | แก้แล้ว | 13.3 เพิ่มบล็อกเตรียมข้อมูล (`import`, `IMG = "../images"`, `load` ที่ตรวจ `None`, `gray` จาก `bunchofshapes.jpg`, `hand_bin` จาก `hand.jpg` ด้วย Otsu แบบ INV เหมือน notebook และ `mask` ของกล้วยด้วย `inRange`) และระบุว่าเป็นโค้ดต่อเนื่อง ทดสอบรันทุกบล็อกต่อกันจาก `week02/` ผ่าน |
| 2 | แก้แล้ว | ตาราง 13.2 เพิ่ม `cv2.imread` (บทที่ 2) และย้าย `cv2.countNonZero` ไปอยู่ในแถวฟังก์ชันจากบทก่อนหน้า (บทที่ 11) ส่วน Cell 1 ของ notebook ตัด `cv2.line` ออก (ยืนยันว่าบทนี้ไม่เรียกใช้) และระบุว่า `countNonZero` มาจากบทที่ 11 |
| 3 | แก้แล้ว | Cell 22 ใช้ `int(round(...))` กับ `banana_area`, `banana_minrect_w`, `banana_minrect_h`, `banana_circle_r` (JSON เป็น 149724, 770, 395, 386) และชื่อภาพ `ch13_banana_boxes.png` แสดง fill 3 ตำแหน่ง (0.376, 0.492, 0.319) ตรงกับตาราง 13.4 ตรวจภาพใหม่แล้ว |
| 4 | แก้แล้ว | เพิ่ม `{{ch13.match_circle_star}}` ในย่อหน้า matchShapes ของ 13.4 และ `{{ch13.pitfall_zero_division}}` ในแถว `ZeroDivisionError` ของ 13.5 |

## ตรวจรอบที่ 2 (โดยผู้ตรวจ)

| # | ผล | หลักฐาน |
|---|---|---|
| 1 (ควรแก้) | ยืนยันว่าแก้แล้ว | `readme_parts/ch13.md` หัวข้อ `13.3` (บรรทัด 72–134) เพิ่มบล็อกเตรียมข้อมูล (`import cv2`, `import numpy as np`, `IMG = "../images"`, `load` ที่ตรวจ `None`, โหลด `gray`, `hand_bin`, `mask` ของกล้วย) พร้อมหมายเหตุให้รันต่อเนื่อง ทดสอบรันโค้ดทั้ง 5 บล็อกต่อกันจาก `week02/` แล้วผ่าน (exit 0) |
| 2 (เล็กน้อย) | ยืนยันว่าแก้แล้ว | `readme_parts/ch13.md` หัวข้อ `13.2` (บรรทัด 61) เพิ่ม `cv2.imread` (บทที่ 2) และรวม `cv2.countNonZero` (บทที่ 11) เข้าในแถวฟังก์ชันจากบทก่อนหน้า ส่วน `notebooks/13_contours.ipynb` Cell 1 ตัด `cv2.line` ออกแล้ว (และไม่พบการเรียกใช้ `cv2.line` ใน notebook) |
| 3 (เล็กน้อย) | ยืนยันว่าแก้แล้ว | `notebooks/13_contours.ipynb` Cell 22 ใช้ `int(round(...))` กับ `banana_area` (`149724`), `banana_minrect_w` (`770`), `banana_minrect_h` (`395`), `banana_circle_r` (`386`) ใน `results/ch13.json` และตรวจภาพ `images/results/ch13_banana_boxes.png` พบชื่อกราฟแสดง `fill=0.376`, `fill=0.492`, `fill=0.319` ตรงกับตาราง `13.4` |
| 4 (เล็กน้อย) | ยืนยันว่าแก้แล้ว | `readme_parts/ch13.md` เพิ่ม `{{ch13.match_circle_star}}` ในหัวข้อ `13.4` (บรรทัด 195) และ `{{ch13.pitfall_zero_division}}` ในหัวข้อ `13.5` (บรรทัด 219) ครบทั้ง 104 คีย์ของ `results/ch13.json` |

**ตรวจซ้ำกฎทฤษฎีก่อนโค้ดและปัญหาใหม่:** ตรวจฟังก์ชัน `cv2.*` ทั้ง 27 ตัวใน `13_contours.ipynb` พบว่าทุกตัวอธิบายหรืออ้างบทก่อนหน้าใน markdown cell ก่อนเรียกใช้ครั้งแรก และอยู่ในตาราง `13.2` ครบ, `ch13.md` ใช้ placeholder 106 จุด ครบทั้ง 104 คีย์ใน `results/ch13.json` ไม่มีคีย์หายหรือเกิน, notebook ไม่มี error cell และตรวจภาพ `ch13_banana_boxes.png` เรียบร้อย ไม่พบปัญหาใหม่

ผลรอบที่ 2: ผ่าน
