ผล: ผ่านแบบมีจุดต้องแก้

| # | ระดับ | ไฟล์และตำแหน่ง | ปัญหา | วิธีแก้ที่เสนอ |
|---|---|---|---|---|
| 1 | ควรแก้ | `notebooks/11_edges.ipynb` Cell 16 (`stdout`) เทียบกับ `results/ch11.json` และ `readme_parts/ch11.md` บรรทัด 127 | ใน Cell 16 โค้ดพิมพ์ `print(f"ksize={k}: ค่าขนาดของ gradient สูงสุด = {m.max():10.0f}")` ซึ่งปัดเศษค่าจริง `246.611...` ออกมาเป็น **`247`** แต่บรรทัดก่อนหน้าเก็บค่าด้วย `results[f"sobel_k{k}_max_mag"] = int(m.max())` ซึ่งตัดทศนิยมทิ้งเป็น **`246`** ทำให้ตัวเลขใน `ch11.json` และ `ch11.md` (`ksize=1 ได้ 246`) ขัดกับ output ของ notebook (`247`) | เปลี่ยนใน Cell 16 เป็น `int(round(m.max()))` ทั้งการเก็บใน `results` และการพิมพ์ (หรือพิมพ์ด้วย `int(m.max())` ให้ตรงกันทั้ง notebook, JSON และ README) |
| 2 | ควรแก้ | `readme_parts/ch11.md` หัวข้อ `11.3 โค้ดตัวอย่าง` (บรรทัด 70–110) | บล็อกแรกไม่ได้ `import cv2, numpy as np` และเรียก `cv2.imread("images/house.jpg")` ซึ่งเส้นทางไม่ตรงกับโครงสร้างจริง (`../images/house.jpg` เมื่อรันจาก `week02/` หรือ `../../images/house.jpg` เมื่อรันจาก `notebooks/`) ส่วนบล็อกที่ 2–5 อ้างตัวแปร `gray`, `blur` ต่อจากบล็อกแรก ทำให้คัดลอกไปรันแยกบล็อกไม่ได้ | เพิ่ม `import` แก้เส้นทางภาพให้ถูกต้อง (หรือระบุหมายเหตุโฟลเดอร์ทำงาน) และให้แต่ละบล็อกโหลด/นิยามตัวแปรครบในตัวเอง หรือระบุชัดว่าเป็นโค้ดต่อเนื่อง |
| 3 | เล็กน้อย | `readme_parts/ch11.md` หัวข้อ `11.2` (บรรทัด 57) | แถวสุดท้ายของตารางฟังก์ชันจากบทก่อนหน้าไม่ได้ใส่ `cv2.imread` (บทที่ 2) ทั้งที่หัวข้อ `11.3` บรรทัด 71 และฟังก์ชัน `load()` ใน notebook เรียกใช้ | เพิ่ม `cv2.imread` (บทที่ 2) ในแถวฟังก์ชันจากบทก่อนหน้าของตาราง `11.2` |
| 4 | เล็กน้อย | `readme_parts/ch11.md` หัวข้อ `11.4` ตาราง Canny ทีละขั้น (บรรทัด 162) | เขียนข้อความ `weak (50 ถึง 149)` ซึ่งอาจทำให้เข้าใจว่าเฉพาะค่าจำนวนเต็ม ทั้งที่ขนาด gradient เป็น `float64` และใน notebook Cell 27 ใช้เงื่อนไข `50 <= m < 150` | แก้ข้อความในตารางเป็น `weak (50 <= m < 150)` หรือ `50 ถึง < 150` |
| 5 | เล็กน้อย | `readme_parts/ch11.md` หัวข้อ `11.6` ข้อ 2 (บรรทัด 224) และ `results/ch11.json` | โจทย์ข้อ 2 อ้างถึง "หัวข้อ 11.7 ของ notebook" (ซึ่งใน README อยู่ภายใต้หัวข้อ `11.4`) ควรใส่ชื่อการทดลองกำกับไว้ด้วย และ `ch11.json` มี 7 คีย์ที่ไม่ได้ใช้ placeholder ใน `ch11.md` (`worked_gx_manual`, `worked_gx_cv`, `worked_gy_cv`, `profile_n_edge_columns`, `laplacian_vs_filter2d_maxdiff`, `canny_steps_low`, `canny_steps_high`) | เพิ่มชื่อการทดลอง ("ผลของการเบลอก่อนหาขอบ") ในโจทย์ข้อ 2 และพิจารณาใช้ placeholder หรือตัดคีย์ที่ไม่ได้อ้างอิงใน `ch11.json` ออก (ยกเว้นพารามิเตอร์/ตัวอย่างคำนวณมือ) |

### สิ่งที่ตรวจแล้วถูกต้อง
- **ทฤษฎีก่อนโค้ด:** ครบถ้วนและชัดเจนมาก ฟังก์ชันหลักทุกตัว (`cv2.Sobel`, `cv2.Scharr`, `cv2.Laplacian`, `cv2.magnitude`, `cv2.phase`, `cv2.Canny`, `cv2.countNonZero`) ได้รับการอธิบายแนวคิด สูตร ตัวอย่างคำนวณด้วยมือ และพารามิเตอร์ครบก่อนเรียกใช้ในโค้ด และฟังก์ชันจากบทก่อนหน้าทั้งหมดถูกระบุไว้ใน Cell 1 ของ notebook
- **การตรวจคำนวณและพฤติกรรม OpenCV ใน `/tmp`:** ตรวจสอบแล้วว่า `cv2.Laplacian(..., ksize=3)` ใช้ kernel `[2,0,2; 0,-8,0; 2,0,2]` ตามที่ระบุใน `11.2`, `sobel_k1_max_mag` มีค่าจริง `246.611`, และรัน `11_edges.ipynb` ใหม่ด้วย `jupyter nbconvert --execute` ใน `/tmp/nb_exec_test` ผ่านด้วย exit code 0 โดยค่าเชิงกำหนดทั้งหมด (87 จาก 94 คีย์ ที่เหลือเป็นเวลา `ms_*`) ตรงกับ `results/ch11.json` ทุกค่า (เช่น `worked_gx_manual = 760`, `ring_err_sobel3_mean = 0.481`, `ring_err_scharr_mean = 0.103`, `noise_gain_sobel = 3.45`, `noise_gain_laplacian = 4.48`, `canny_steps_iou = 0.995`, `pitfall_cv8u_lost_pct = 50.1`)
- **ภาพผลลัพธ์ทั้ง 7 ภาพ:** (`ch11_intensity_profile.png`, `ch11_sobel_xy.png`, `ch11_scharr_accuracy.png`, `ch11_laplacian_noise.png`, `ch11_canny_steps.png`, `ch11_canny_grid.png`, `ch11_blur_before_canny.png`) คมชัด สี/แกน/สเกลถูกต้อง ป้ายชื่อและตัวเลขตรงกับ JSON และคำอธิบาย
- **Placeholder ความครบถ้วน และภาษา:** `ch11.md` ใช้ `{{ch11.*}}` 87 จุด (ไม่ซ้ำ) ซึ่งทุกคีย์มีอยู่ใน `ch11.json` ครอบคลุมเนื้อหา `outline.md` ทั้งหมด (รวมถึง NMS + hysteresis ด้วย NumPy, Canny 9 ชุด, blur before Canny) และไม่พบคำโฆษณา อีโมจิ หรือเครื่องหมายอัศเจรีย์

## การแก้ไข (โดยผู้เขียน)

ตรวจซ้ำแล้วผู้ตรวจถูกต้องทุกข้อ แก้ notebook และ `readme_parts/ch11.md` แล้วรัน `nbconvert --execute` ใหม่ (exit 0 ไม่มี error cell) ค่าที่ไม่ใช่เวลาเปลี่ยนเพียงค่าเดียวคือ `sobel_k1_max_mag` 246 → 247 ตามข้อ 1 placeholder ทุกตัวใน README มีอยู่ใน JSON

| # ของผู้ตรวจ | สถานะ (แก้แล้ว / ไม่แก้) | สิ่งที่เปลี่ยน หรือเหตุผลที่ไม่แก้ |
|---|---|---|
| 1 | แก้แล้ว | ยืนยันว่าค่าจริงคือ 246.611 cell 16 เปลี่ยนเป็น `int(round(m.max()))` และพิมพ์จากค่าเดียวกันใน `results` ตอนนี้ notebook, JSON และ README แสดง 247 ตรงกัน |
| 2 | แก้แล้ว | 11.3 เพิ่ม `import cv2`, `import numpy as np`, `IMG = "../images"` (รันจาก `week02/` พร้อมหมายเหตุสำหรับ `notebooks/`) ตรวจ `None` ก่อน `cvtColor` และระบุชัดว่าทุกบล็อกเป็นโค้ดต่อเนื่อง ทดสอบรันทุกบล็อกต่อกันจาก `week02/` ผ่าน |
| 3 | แก้แล้ว | เพิ่ม `cv2.imread` (บทที่ 2) ในแถวฟังก์ชันจากบทก่อนหน้าของ 11.2 |
| 4 | แก้แล้ว | แก้ตารางเป็น "weak ($50 \le$ ขนาด $< 150$)" |
| 5 | แก้แล้ว (บางส่วนตั้งใจไม่ใช้) | โจทย์ข้อ 2 ทั้งใน README และ notebook ระบุชื่อการทดลอง "ผลของการเบลอก่อนหาขอบ" และภาพ `ch11_blur_before_canny.png` เพิ่ม placeholder `worked_gx_manual`, `worked_gx_cv`, `worked_gy_cv` (11.1), `profile_n_edge_columns` (11.4) และ `laplacian_vs_filter2d_maxdiff` (11.3) ส่วน `canny_steps_low` และ `canny_steps_high` เป็นพารามิเตอร์ (50, 150) ที่ README พิมพ์เป็นค่าคงที่ตาม SPEC จึงคงไว้ใน JSON เพื่อบันทึกเงื่อนไขของการทดลองโดยไม่ทำเป็น placeholder |

## ตรวจรอบที่ 2 (โดยผู้ตรวจ)

| # | ผล | หลักฐาน |
|---|---|---|
| 1 (ควรแก้) | ยืนยันว่าแก้แล้ว | `notebooks/11_edges.ipynb` Cell 16 เปลี่ยนเป็น `results[f"sobel_k{k}_max_mag"] = int(round(m.max()))` และพิมพ์จากค่าใน `results` โดยตรง ได้ผล `"ksize=1: ค่าขนาดของ gradient สูงสุด =        247"`, `results/ch11.json` เก็บ `"sobel_k1_max_mag": 247` และ `readme_parts/ch11.md` บรรทัด 135 อ้าง `{{ch11.sobel_k1_max_mag}}` ตรงกันทั้ง 3 ที่ |
| 2 (ควรแก้) | ยืนยันว่าแก้แล้ว | `readme_parts/ch11.md` หัวข้อ `11.3` (บรรทัด 68–118) เพิ่ม `import cv2`, `import numpy as np`, `IMG = "../images"`, `assert bgr is not None` พร้อมหมายเหตุโฟลเดอร์ `week02/` และแจ้งว่าโค้ดรันต่อเนื่องกัน ทดสอบรันโค้ดทั้ง 5 บล็อกต่อกันจาก `week02/` แล้วผ่าน (exit 0) |
| 3 (เล็กน้อย) | ยืนยันว่าแก้แล้ว | `readme_parts/ch11.md` หัวข้อ `11.2` (บรรทัด 57) เพิ่ม `` `cv2.imread` (บทที่ 2) `` ในแถวฟังก์ชันจากบทก่อนหน้า |
| 4 (เล็กน้อย) | ยืนยันว่าแก้แล้ว | `readme_parts/ch11.md` หัวข้อ `11.4` (บรรทัด 170) แก้ข้อความในตารางเป็น `weak ($50 \le$ ขนาด $< 150$)` |
| 5 (เล็กน้อย) | ยืนยันว่าแก้แล้ว | `readme_parts/ch11.md` หัวข้อ `11.6` ข้อ 2 (บรรทัด 232) ระบุชื่อการทดลอง `"ผลของการเบลอก่อนหาขอบ"` และภาพ `ch11_blur_before_canny.png` และเพิ่ม placeholder ของ `worked_gx_manual`, `worked_gx_cv`, `worked_gy_cv`, `profile_n_edge_columns`, `laplacian_vs_filter2d_maxdiff` แล้ว (เหลือเฉพาะ `canny_steps_low`, `canny_steps_high` ซึ่งเป็นค่าคงที่ 50, 150 ตาม SPEC) |

**ตรวจซ้ำกฎทฤษฎีก่อนโค้ดและปัญหาใหม่:** ตรวจฟังก์ชัน `cv2.*` ทั้ง 16 ตัวใน `11_edges.ipynb` พบว่าทุกตัวอธิบายหรืออ้างบทก่อนหน้าใน markdown cell ก่อนเรียกใช้ครั้งแรก และอยู่ในตาราง `11.2` ครบ, `ch11.md` ใช้ placeholder 92 คีย์ที่มีอยู่ใน `results/ch11.json` (94 คีย์) ครบทุกตัว, notebook ไม่มี error cell ไม่พบปัญหาใหม่

ผลรอบที่ 2: ผ่าน
