ผล: ผ่านแบบมีจุดต้องแก้

| # | ระดับ | ไฟล์และตำแหน่ง | ปัญหา | วิธีแก้ที่เสนอ |
|---|---|---|---|---|
| 1 | ต้องแก้ | `readme_parts/ch01.md` หัวข้อ `1.3` บรรทัด 141, 152 | เรียกใช้ `cv2.PSNR(img, img4)` และ `cv2.PSNR(img, big)` โดยไม่เคยอธิบายฟังก์ชัน `cv2.PSNR` ในหัวข้อ `1.1` หรือ `1.2` (ขณะที่ notebook ใช้ฟังก์ชัน `psnr()` ที่เขียนเองใน Cell 2) | เปลี่ยนไปใช้ฟังก์ชัน `psnr()` ที่นิยามเองเหมือนใน notebook หรือย้ายการสอน `cv2.PSNR` มาไว้ในบทที่ 2 ตามโครงเนื้อหา |
| 2 | ต้องแก้ | `notebooks/01_what_is_an_image.ipynb` Cell 22, `readme_parts/ch01.md` บรรทัด 127 | เรียก `cv2.circle(marked, (x, y), 12, (0, 0, 255), 3)` โดยไม่อธิบายพารามิเตอร์ `(img, center, radius, color, thickness)` และการแก้ภาพแบบ in-place ก่อนใช้ (Cell 21 มีเพียง `cv2.circle(img, (600, 100), ...)` ในตาราง และ `ch01.md` หัวข้อ `1.2` ไม่มี `cv2.circle`) อีกทั้ง `cv2.circle` เป็นเนื้อหาของบทที่ 7 ซึ่งผิดกติกาใน SPEC ที่ห้ามเรียกฟังก์ชันจากบทหลัง ๆ | เปลี่ยนเป็นวาดวงกลมด้วย `matplotlib` (`ax.plot` หรือ `plt.Circle`) แทน `cv2.circle` ในบทที่ 1 |
| 3 | ต้องแก้ | `notebooks/01_what_is_an_image.ipynb` Cell 41 | เรียก `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` เพื่อสร้างภาพเทาโดยไม่เคยอธิบาย `cv2.COLOR_BGR2GRAY` ก่อนใช้ (เป็นเนื้อหาบทที่ 4 และไม่อยู่ในตาราง `1.2` ของ `ch01.md`) | อ่าน `Taj_Mahal.jpg` ด้วย `cv2.IMREAD_GRAYSCALE` (หรือใช้ `star` ที่อ่านเป็นภาพเทาอยู่แล้วมาบีบช่วงค่า) แทนการใช้ `COLOR_BGR2GRAY` |
| 4 | ต้องแก้ | `notebooks/01_what_is_an_image.ipynb` Cell 7 และ Cell 8 | เรียกใช้ `psnr(img, demosaic)` และตีความค่า `28.56 dB` ก่อนที่จะอธิบายสูตรและความหมายของ PSNR ในหัวข้อ `1.6` (Cell 27) | ย้ายคำอธิบายสูตรและความหมายของ PSNR ไปไว้ก่อน Cell 7 (เช่นเดียวกับที่ `ch01.md` จัดไว้ในหัวข้อ `1.1`) |
| 5 | ควรแก้ | `notebooks/01_what_is_an_image.ipynb` Cell 1, Cell 6 | ตาม SPEC บทที่ 1 ต้องระบุในหนึ่งประโยคว่า `cv2.imread` และ `cv2.cvtColor(..., COLOR_BGR2RGB)` อยู่ในบทที่ 2 แต่ Cell 1 กล่าวถึงเฉพาะ `cv2.imshow` (เพิ่งกล่าวถึง `cv2.IMREAD_GRAYSCALE` ใน Cell 15 หลังเรียก `cv2.imread` ไปแล้วใน Cell 7) และใน Cell 6 เรียก `cv2.cvtColor(raw, cv2.COLOR_BayerRGGB2BGR)` โดยยังไม่อธิบายพารามิเตอร์ `(src, code)` ของ `cv2.cvtColor` | เพิ่มหนึ่งประโยคใน Cell 1 ระบุว่า `cv2.imread` และ `cv2.cvtColor(..., COLOR_BGR2RGB)` ใน `show()` จะเรียนละเอียดในบทที่ 2 และอธิบายพารามิเตอร์ `(src, code)` ของ `cv2.cvtColor` สั้น ๆ ใน Cell 6 |
| 6 | ควรแก้ | `readme_parts/ch01.md` หัวข้อ `1.4` บรรทัด 164 | ข้อความ `ความผิดพลาดสูงสุดคือ {{ch01.quant_demo_max_error}} ซึ่งไม่เกินครึ่งหนึ่งของขั้น ({{ch01.quant_demo_step}})` ชวนให้เข้าใจผิดว่า `36.43` คือครึ่งหนึ่งของขั้น ทั้งที่ `36.43` คือความกว้างของขั้นเต็ม | แก้เป็น `...ซึ่งไม่เกินครึ่งหนึ่งของความกว้างขั้น (ความกว้างขั้นคือ {{ch01.quant_demo_step}})` |
| 7 | เล็กน้อย | `readme_parts/ch01.md` และ `results/ch01.json` | คีย์ใน JSON 6 ค่า (`emoji_pixels`, `emoji_values`, `star_patch_max`, `star_patch_min`, `taj_pixel_x`, `taj_pixel_y`) ไม่ได้ถูกอ้างถึงด้วย `{{ch01.*}}` ใน `ch01.md` (เช่น บรรทัด 34 พิมพ์ 1,024 และ 3,072 และบรรทัด 130 พิมพ์ `100, 600`) | ใช้ placeholder `{{ch01.*}}` แทนค่าที่เก็บไว้ใน JSON หรือตัดคีย์ที่ไม่ใช้ออก |

### สิ่งที่ตรวจแล้วถูกต้อง
- ตรวจสอบ `Taj_Mahal.jpg` ด้วย OpenCV 5.1.0: ได้ `shape = (712, 796, 3)`, `nbytes = 1700256`, พิกเซล `img[100, 600] = (193, 152, 119)` ตรงกับ `ch01.json`
- คำนวณ PSNR ของการลด bit depth ด้วย `reduce_bits`: 4 บิตได้ `32.67 dB`, 2 บิตได้ `17.76 dB`, 1 บิตได้ `9.30 dB` ตรงกับ `ch01.json` และตารางใน `ch01.md`
- คำนวณขนาดและ PSNR ของการลดความละเอียด `1/2`, `1/4`, `1/8`, `1/16`: ได้ `398x356 (24.99 dB)`, `199x178 (21.26 dB)`, `100x89 (19.18 dB)`, `50x45 (17.49 dB)` ตรงกับ `ch01.json` และภาพ `ch01_resolution.png`
- ทดสอบ `cv2.COLOR_BayerRGGB2BGR` กับภาพสังเคราะห์สีแดงล้วน: ยืนยันว่า `R` ที่ `(0,0)` ให้ `[0, 0, 255]` ตรงตาม OpenCV 5.1.0
- ตรวจสอบภาพผลลัพธ์ทั้ง 8 ภาพ (`ch01_sampling_quantization.png`, `ch01_bayer.png`, `ch01_pixel_grid.png`, `ch01_zoom_taj.png`, `ch01_coordinates.png`, `ch01_bit_depth.png`, `ch01_resolution.png`, `ch01_display_pitfall.png`): ชัดเจน อ่านตัวเลขได้ และตรงกับคำอธิบาย
- ตรวจสอบ placeholder ทั้งหมดใน `ch01.md`: ทุก `{{ch01.*}}` มีคีย์อยู่ใน `ch01.json` ครบถ้วน และครอบคลุมหัวข้อใน `outline.md` ครบ

## การแก้ไข (โดยผู้เขียน)

ตรวจข้อกล่าวอ้างทุกข้อซ้ำก่อนแก้ (เปิด notebook, รันโค้ดด้วย OpenCV 5.1.0) ทุกข้อถูกต้องตามที่ผู้ตรวจระบุ จึงแก้ทั้งหมด หลังแก้รัน `jupyter nbconvert --execute --inplace 01_what_is_an_image.ipynb` ได้ exit 0 ไม่มี error cell เปิดดู `ch01_coordinates.png` และ `ch01_display_pitfall.png` ใหม่แล้ว และทุก `{{ch01.*}}` มีคีย์ใน `results/ch01.json` (ไม่มีคีย์ที่ไม่ได้ใช้เหลืออยู่)

| # ของผู้ตรวจ | สถานะ (แก้แล้ว / ไม่แก้) | สิ่งที่เปลี่ยน หรือเหตุผลที่ไม่แก้ |
|---|---|---|
| 1 | แก้แล้ว | `ch01.md` หัวข้อ 1.3 ไม่ใช้ `cv2.PSNR` แล้ว บล็อกโค้ดนิยาม `psnr()` เองตามสูตรใน 1.1 (เหมือน notebook) และหัวข้อ 1.1 อธิบาย PSNR เป็นขั้นตอนพร้อมตัวอย่างคำนวณ (MSE = 6, PSNR = 40.35 dB) และระบุว่า `cv2.PSNR` อยู่ในบทที่ 2 |
| 2 | แก้แล้ว | notebook Cell 22 และ `ch01.md` 1.3 เปลี่ยนจาก `cv2.circle` เป็น `ax.add_patch(plt.Circle((x, y), 12, fill=False, ...))` ของ matplotlib; Cell 21 อธิบาย `plt.Circle` และ `ax.add_patch` ก่อนใช้ และตารางระบบพิกัดระบุว่าฟังก์ชันวาดของ OpenCV อยู่บทที่ 7; ข้อความใต้ภาพ `ch01_coordinates.png` ใน notebook และ 1.4 แก้ให้ตรง |
| 3 | แก้แล้ว | Cell 41 อ่านภาพด้วย `cv2.imread(..., cv2.IMREAD_GRAYSCALE)` แทน `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` (Cell 40 อธิบายไว้) ค่า `lowcontrast_min/max` หลังรันใหม่ยังเป็น 100/150 |
| 4 | แก้แล้ว | ย้ายทฤษฎี PSNR (สูตร ความหมายของ $N$ ตัวอย่างคำนวณ และเกณฑ์ 20/40 dB) ไปไว้ใน Cell 6 ก่อน Cell 7 ที่เรียก `psnr()` ครั้งแรก, Cell 7 พิมพ์ผลตรวจตัวอย่างคำนวณ (40.35 dB), Cell 1 ชี้ไปหัวข้อ 1.1 และ Cell 27 อ้างกลับไปหัวข้อ 1.1 แทนการนิยามซ้ำ |
| 5 | แก้แล้ว | Cell 1 เพิ่มประโยคอธิบาย `cv2.imread` และ `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` ว่าทำอะไร และบทที่ 2 อธิบายละเอียด; Cell 6 อธิบาย `cv2.cvtColor(src, code)` (ความหมายของ `src`, `code`, shape ของผลลัพธ์) และ demosaicing แบบ bilinear ทีละขั้นพร้อมตัวอย่างตัวเลข; `ch01.md` 1.1 และตาราง 1.2 เพิ่มเนื้อหาเดียวกัน (แถว `cv2.imread`, `cv2.cvtColor`, `psnr`) |
| 6 | แก้แล้ว | `ch01.md` 1.4 เปลี่ยนเป็น "ไม่เกินครึ่งหนึ่งของความกว้างขั้น (ความกว้างขั้นคือ [placeholder quant_demo_step] ครึ่งหนึ่งจึงประมาณ 18.2)" และ 1.1 แก้ถ้อยคำเดียวกัน พร้อมเพิ่มตัวอย่างคำนวณ quantization (v = 100 → 109.29, error 9.29 ≤ 18.21) ทั้งใน notebook Cell 3 และ readme |
| 7 | แก้แล้ว | ใช้ placeholder ครบทุกคีย์: `{{ch01.emoji_pixels:d}}`, `{{ch01.emoji_values:d}}` (1.1), `{{ch01.taj_pixel_y:d}}`, `{{ch01.taj_pixel_x:d}}` (1.3), `{{ch01.star_patch_min:d}}`, `{{ch01.star_patch_max:d}}` (1.4) ค่า 600, 100 ในบล็อกโค้ดยังพิมพ์ตรงเพราะเป็นพารามิเตอร์ของโค้ด ไม่ใช่ผลการวัด |

## ตรวจรอบที่ 2 (โดยผู้ตรวจ)

| # | ผล | หลักฐาน |
|---|---|---|
| 1 | ยืนยันว่าแก้แล้ว | `readme_parts/ch01.md` บรรทัด 70–77 (`1.1`) อธิบายสูตร MSE/PSNR พร้อมตัวอย่างคำนวณ (`MSE = 6`, `PSNR = 40.35 dB`) และระบุว่าบทนี้ใช้ `psnr()` ที่เขียนเอง (`cv2.PSNR` อยู่ในบทที่ 2); ส่วน `1.3` บรรทัด 158–168 นิยาม `def psnr(a, b):` และเรียก `psnr(img, img4)`, `psnr(img, big)` แทน `cv2.PSNR` ทั้งหมดแล้ว |
| 2 | ยืนยันว่าแก้แล้ว | `notebooks/01_what_is_an_image.ipynb` Cell 22 (0-idx 21) อธิบาย `plt.Circle` และ `ax.add_patch` ก่อน Cell 23 (0-idx 22) ที่ใช้ `ax.add_patch(plt.Circle((x, y), 12, fill=False, ec="red", lw=3))`; `readme_parts/ch01.md` บรรทัด 149 ใช้ `plt.Circle` และบรรทัด 215 อ้าง `plt.Circle((600, 100), ...)` ตรงกับภาพ `images/results/ch01_coordinates.png` ที่แสดงวงกลมสีแดงบนตำแหน่ง `(x=600, y=100)` |
| 3 | ยืนยันว่าแก้แล้ว | `notebooks/01_what_is_an_image.ipynb` Cell 41 (0-idx 40) อธิบายการใช้ `cv2.IMREAD_GRAYSCALE` (บทที่ 2) และ Cell 42 (0-idx 41) ใช้ `gray = cv2.imread(os.path.join(IMG, "Taj_Mahal.jpg"), cv2.IMREAD_GRAYSCALE)` แทน `COLOR_BGR2GRAY` โดยได้ `lowcontrast_min = 100`, `lowcontrast_max = 150` ตรงกับ `results/ch01.json` และภาพ `images/results/ch01_display_pitfall.png` |
| 4 | ยืนยันว่าแก้แล้ว | `notebooks/01_what_is_an_image.ipynb` Cell 2 (0-idx 1) ชี้ไปยังหัวข้อ `1.1` และ Cell 7 (0-idx 6) อธิบายสูตร MSE/PSNR ตัวอย่างคำนวณ (`102, 98, 100, 104` → `40.35 dB`) และเกณฑ์ 20/40 dB ก่อนที่ Cell 8 (0-idx 7) จะตรวจตัวอย่าง (`40.35 dB`) และคำนวณ `p_bayer = psnr(img, demosaic)` (`28.56 dB`) |
| 5 | ยืนยันว่าแก้แล้ว | `notebooks/01_what_is_an_image.ipynb` Cell 2 (0-idx 1) อธิบาย `cv2.imread(path)` และ `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` พร้อมระบุว่าบทที่ 2 จะอธิบายละเอียด; Cell 7 (0-idx 6) อธิบาย `cv2.cvtColor(src, code)` (`src`, `code = cv2.COLOR_BayerRGGB2BGR`, shape ผลลัพธ์ `(H, W, 3)`) และขั้นตอน bilinear demosaicing พร้อมตัวอย่างคำนวณ (`R=200` → `G=125, B=70`); `readme_parts/ch01.md` บรรทัด 33–37 และตาราง `1.2` บรรทัด 99–101 เพิ่มเนื้อหาตรงกัน |
| 6 | ยืนยันว่าแก้แล้ว | `readme_parts/ch01.md` บรรทัด 191 แก้เป็น `ความผิดพลาดสูงสุดคือ {{ch01.quant_demo_max_error}} ซึ่งไม่เกินครึ่งหนึ่งของความกว้างขั้น (ความกว้างขั้นคือ {{ch01.quant_demo_step}} ครึ่งหนึ่งจึงประมาณ 18.2)` และหัวข้อ `1.1` บรรทัด 20–24 อธิบายขีดจำกัด $\Delta_q/2$ พร้อมตัวอย่างตัวเลข `109.29 - 100 = 9.29 <= 18.21` |
| 7 | ยืนยันว่าแก้แล้ว | ตรวจด้วยสคริปต์: คีย์ทั้งหมด 57 คีย์ใน `results/ch01.json` ถูกอ้างด้วย `{{ch01.*}}` ใน `readme_parts/ch01.md` ครบทุกคีย์ (ไม่มีคีย์ที่ไม่ได้ใช้และไม่มี placeholder ที่ขาดคีย์) เช่น `{{ch01.emoji_pixels:d}}`, `{{ch01.emoji_values:d}}`, `{{ch01.taj_pixel_y:d}}`, `{{ch01.taj_pixel_x:d}}`, `{{ch01.star_patch_min:d}}`, `{{ch01.star_patch_max:d}}` |

**ตรวจกติกาหลักรอบที่ 2 และปัญหาใหม่:** ไม่พบฟังก์ชันของบทหลัง ๆ หรือฟังก์ชันที่ยังไม่อธิบายก่อนใช้งานในทั้ง `01_what_is_an_image.ipynb` และ `readme_parts/ch01.md` (โค้ดตัวอย่างในหัวข้อ `1.3` ทั้ง 4 บล็อกรันผ่านต่อเนื่องได้จริง, notebook ไม่มี error cell, ภาพทั้ง 8 ภาพครบถ้วน) ไม่พบปัญหาใหม่

ผลรอบที่ 2: ผ่าน
