ผล: ผ่านแบบมีจุดต้องแก้

| # | ระดับ | ไฟล์และตำแหน่ง | ปัญหา | วิธีแก้ที่เสนอ |
|---|---|---|---|---|
| 1 | ต้องแก้ | `notebooks/02_read_show_save.ipynb` Cell 26 | เรียกใช้ `cv2.absdiff(c, img[y0:y0+s, x0:x0+s])` เพื่อคำนวณภาพความผิดพลาดของ JPEG โดยไม่เคยอธิบายฟังก์ชัน `cv2.absdiff` และพารามิเตอร์ก่อนใช้ (ทั้งใน Cell 25 และในตาราง `2.2` ของ `ch02.md`) และ `absdiff` อยู่ในบทหลัง (บทที่ 3 / บทที่ 17) | คำนวณผลต่างสัมบูรณ์ด้วย NumPy เช่น `np.abs(c.astype(np.int16) - img[y0:y0+s, x0:x0+s]).astype(np.uint8)` แทน `cv2.absdiff` |
| 2 | ต้องแก้ | `notebooks/02_read_show_save.ipynb` Cell 37 | เรียกใช้ `cv2.merge([checker] * 3)` โดยไม่เคยอธิบายฟังก์ชัน `cv2.merge` ก่อนใช้ (ทั้งใน notebook และใน `ch02.md`) และ `cv2.merge` เป็นเนื้อหาของบทที่ 3 | ใช้ `np.dstack([checker] * 3)` แทน `cv2.merge` (เหมือนที่บรรทัด 568 ใน Cell เดียวกันใช้ `np.dstack` อยู่แล้ว) |
| 3 | ควรแก้ | `notebooks/02_read_show_save.ipynb` Cell 8 และ Cell 10 | ใน Cell 8 (`2.2`) เรียก `cv2.cvtColor(bad, cv2.COLOR_BGR2RGB)` เพื่อสาธิต error ก่อนที่จะอธิบาย `cv2.cvtColor` ในหัวข้อ `2.3` (Cell 10) และใน notebook ยังไม่ได้ระบุรูปแบบพารามิเตอร์ `(src, code)` ของ `cv2.cvtColor` อย่างชัดเจนเหมือนใน `ch02.md` | อธิบายรูปแบบ `cv2.cvtColor(src, code)` ใน Cell 10 ให้ครบถ้วน และใน Cell 8 อาจสาธิต `bad.shape` หรือระบุใน Cell 7 ว่า `cvtColor` จะอธิบายในหัวข้อถัดไป |
| 4 | ควรแก้ | `notebooks/02_read_show_save.ipynb` Cell 16 | ระบุว่า `IMWRITE_PNG_COMPRESSION` มี `ค่าเริ่มต้น 1 ใน OpenCV รุ่นใหม่` แต่เมื่อรัน `cv2.imencode(".png", img)` แบบไม่ส่ง `params` ได้ขนาด `915.3 KB` (`937,286` ไบต์) ขณะที่ส่ง `[cv2.IMWRITE_PNG_COMPRESSION, 1]` ได้ `795.7 KB` (`814,766` ไบต์) ซึ่งอาจทำให้ผู้เรียนสับสนเมื่อเทียบตาราง 2.6 กับตาราง PNG compression | อธิบายเพิ่มเติมว่าเมื่อระบุ `IMWRITE_PNG_COMPRESSION` กับเมื่อปล่อยเป็นค่าเริ่มต้น OpenCV อาจใช้กลยุทธ์/ตัวกรองต่างกัน ขนาดไฟล์ที่ได้จึงต่างกันเล็กน้อย |
| 5 | ควรแก้ | `readme_parts/ch02.md` หัวข้อ `2.3` บรรทัด 134–136 | บล็อกโค้ดตัวอย่าง alpha blending อ้างตัวแปร `fg_bgra`, `bg`, `x`, `y`, `h`, `w` โดยไม่มีการประกาศหรืออ่านภาพมาก่อน ทำให้คัดลอกไปรันตรง ๆ ไม่ได้ | เพิ่มคำสั่งอ่านภาพ/สร้าง `fg_bgra` และ `bg` แบบย่อให้บล็อกตัวอย่างรันได้ด้วยตนเอง |
| 6 | เล็กน้อย | `readme_parts/ch02.md` และ `results/ch02.json` | คีย์ใน JSON 5 ค่า (`dragon_alpha_min`, `file_png_bytes`, `imwrite_missing_dir_return`, `psnr_example_diff5`, `roundtrip_png_equal`) ไม่ได้ถูกอ้างถึงด้วย `{{ch02.*}}` ใน `ch02.md` โดยบางค่าพิมพ์ตรงในข้อความ (เช่น `34.15` บรรทัด 38, `False` บรรทัด 73) และใน Cell 16 อธิบายพารามิเตอร์ `img` ของ `imwrite` ยังไม่ได้กล่าวถึงภาพเทา 2 มิติ | อ้างอิง `{{ch02.*}}` สำหรับค่าที่วัดได้จากโค้ด และเพิ่มหมายเหตุว่า `imwrite` รับภาพเทา 2 มิติได้ด้วย |

### สิ่งที่ตรวจแล้วถูกต้อง
- ตรวจสอบ `dragon.png` ด้วย `IMREAD_UNCHANGED`: ได้ `(377, 660, 4)` และค่า alpha มีเพียง `255` ทั้งภาพ (`min=255, max=255`) ตรงกับ `ch02.json` และคำอธิบาย
- ตรวจสอบขนาดและ PSNR ของ JPEG บน `Taj_Mahal.jpg`: ที่คุณภาพ `10, 70, 90, 100` ได้ `21.2 KB (26.94 dB)`, `74.4 KB (35.13 dB)`, `147.8 KB (43.23 dB)`, `331.8 KB (52.88 dB)` ตรงกับ `ch02.json` และตารางใน `ch02.md`
- ตรวจสอบขนาด PNG ค่าเริ่มต้น (`937,286` ไบต์ = `915.3 KB`) เทียบกับ PNG level 0–9 (`1663.8 KB` ถึง `724.4 KB`) ตรงกับ `ch02.json`
- ตรวจสอบภาพผลลัพธ์ทั้ง 4 ภาพ (`ch02_bgr_vs_rgb.png`, `ch02_jpeg_quality_curve.png`, `ch02_jpeg_artifacts.png`, `ch02_alpha.png`): ชัดเจน สื่อความหมายตรงตามคำบรรยาย กราฟไม่ทับซ้อนกัน
- ตรวจสอบ placeholder ทั้งหมดใน `ch02.md`: ทุก `{{ch02.*}}` มีคีย์ใน `ch02.json` ครบถ้วน และเนื้อหาครบตาม `outline.md`

## การแก้ไข (โดยผู้เขียน)

ตรวจข้อกล่าวอ้างทุกข้อซ้ำด้วย OpenCV 5.1.0 ทุกข้อถูกต้อง จึงแก้ทั้งหมด ข้อ 4 วัดเพิ่มจนพบสาเหตุจริง: เมื่อไม่ส่ง `params` OpenCV ใช้ระดับ 1 + strategy RLE + filter SUB (937,286 ไบต์) แต่เมื่อส่ง `IMWRITE_PNG_COMPRESSION` เอง strategy เปลี่ยนเป็น DEFAULT และ libpng เลือก filter เอง (ระดับ 1 = 814,766 ไบต์) และเมื่อส่งระดับ 1 + RLE + SUB จะได้ 937,286 ไบต์เท่าค่าเริ่มต้นพอดี หลังแก้รัน nbconvert ได้ exit 0 ไม่มี error cell เปิดดู `ch02_jpeg_artifacts.png` และ `ch02_alpha.png` ใหม่ (ภาพเหมือนเดิม) และทุก `{{ch02.*}}` มีคีย์ใน `results/ch02.json`

| # ของผู้ตรวจ | สถานะ (แก้แล้ว / ไม่แก้) | สิ่งที่เปลี่ยน หรือเหตุผลที่ไม่แก้ |
|---|---|---|
| 1 | แก้แล้ว | Cell 26 เปลี่ยน `cv2.absdiff` เป็น `np.abs(c.astype(np.int16) - ref.astype(np.int16)).astype(np.uint8)`; Cell 25 อธิบายว่าทำไมต้องแปลงเป็น `int16` ก่อนลบ (10 − 30 วนกลับเป็น 236) และว่า `COLOR_BGR2GRAY` ใช้รวมความผิดพลาดสามช่อง; `ch02.md` 2.2 เพิ่มหมายเหตุเดียวกัน |
| 2 | แก้แล้ว | Cell 37 เปลี่ยน `cv2.merge([checker] * 3)` เป็น `np.dstack([checker] * 3)` และ Cell 36 อธิบาย `np.dstack` พร้อมตัวอย่าง shape `(H, W, 3)` + `(H, W)` → `(H, W, 4)` |
| 3 | แก้แล้ว | Cell 7 แนะนำ `cv2.cvtColor(src, code)` ก่อน Cell 8 ที่ใช้สาธิต error; Cell 10 อธิบายพารามิเตอร์ `src`, `code` (กฎ "จาก…ไป…") การทำงานทีละพิกเซลของ `COLOR_BGR2RGB` พร้อมตัวอย่าง (193, 152, 119) → (119, 152, 193); Cell 13 อธิบายสูตรของ `COLOR_BGR2GRAY` พร้อมตัวอย่าง (ได้ 147) ก่อน Cell 14; `ch02.md` 2.1 เพิ่มเนื้อหาเดียวกัน |
| 4 | แก้แล้ว | Cell 16 ลบคำว่า "ค่าเริ่มต้น 1 ใน OpenCV รุ่นใหม่" แล้วชี้ไปหมายเหตุ; Cell 31 อธิบาย filter, strategy และพฤติกรรมค่าเริ่มต้นจริง; Cell 32 วัดเพิ่ม (คีย์ใหม่ `png_default_bytes`, `png_explicit_level1_bytes`, `png_default_equals_level1_rle_sub`); Cell 33 สรุปผล; `ch02.md` 2.2 เพิ่มหมายเหตุพร้อม placeholder และแถว `IMWRITE_PNG_STRATEGY`, `IMWRITE_PNG_FILTER` ในตาราง |
| 5 | แก้แล้ว | บล็อก alpha blending ใน `ch02.md` 2.3 สร้าง `fg_bgra` จาก `dragon.png` (ย่อครึ่ง + alpha ใหม่ + `np.dstack`) และกำหนด `bg`, `y`, `x`, `h`, `w` ครบ รันต่อจากบล็อกแรก (`load`, `img`) ได้ทันที |
| 6 | แก้แล้ว | ใช้ placeholder ครบทุกคีย์: `{{ch02.psnr_example_diff5:.2f}}` (2.1), `{{ch02.imwrite_missing_dir_return}}` (2.2), `{{ch02.file_png_bytes:d}}` และ `{{ch02.roundtrip_png_equal:d}}` (2.3), `{{ch02.dragon_alpha_min:d}}` (2.4); Cell 16 และ `ch02.md` 2.2 ระบุว่า `imwrite` รับภาพเทา 2 มิติได้ |

นอกจากนี้ได้ขยายหัวข้อ 2.1 (และ notebook Cell 22) เรื่อง JPEG เป็นขั้นตอน 5 ขั้น (YCbCr, บล็อก 8×8, DCT, quantization, entropy coding) พร้อมสูตรสเกลคุณภาพของ libjpeg และตัวอย่างคำนวณสัมประสิทธิ์ 45 ที่คุณภาพ 10, 50, 90

## ตรวจรอบที่ 2 (โดยผู้ตรวจ)

| # | ผล | หลักฐาน |
|---|---|---|
| 1 | ยืนยันว่าแก้แล้ว | `notebooks/02_read_show_save.ipynb` Cell 26 (0-idx 25) อธิบายการคำนวณผลต่างสัมบูรณ์ด้วย NumPy โดยแปลงเป็น `int16` ก่อนลบเพื่อกันค่าติดลบวนกลับ และกล่าวถึง `COLOR_BGR2GRAY` ก่อนที่ Cell 27 (0-idx 26) จะใช้ `err = np.abs(c.astype(np.int16) - img[y0:y0+s, x0:x0+s].astype(np.int16)).astype(np.uint8)` แทน `cv2.absdiff`; `readme_parts/ch02.md` บรรทัด 81–82 ระบุตรงกัน |
| 2 | ยืนยันว่าแก้แล้ว | `notebooks/02_read_show_save.ipynb` Cell 37 (0-idx 36) อธิบาย `np.dstack([a, b, ...])` พร้อมตัวอย่าง shape `(H, W, 3)` + `(H, W)` → `(H, W, 4)` ก่อนที่ Cell 38 (0-idx 37) จะใช้ `checker = np.dstack([checker] * 3)` แทน `cv2.merge` |
| 3 | ยืนยันว่าแก้แล้ว | `notebooks/02_read_show_save.ipynb` Cell 8 (0-idx 7) แนะนำ `cv2.cvtColor(src, code)` (`src` ภาพต้นทาง, `code` รหัสการแปลง) ก่อน Cell 9 (0-idx 8) ที่สาธิต error; Cell 11 (0-idx 10) อธิบายพารามิเตอร์ `src`, `code`, `dst` และการทำงานของ `COLOR_BGR2RGB` พร้อมตัวอย่าง `(193, 152, 119)` → `(119, 152, 193)`; Cell 14 (0-idx 13) อธิบายสูตร `COLOR_BGR2GRAY` พร้อมตัวอย่าง `146.8 ≈ 147` ก่อน Cell 15 (0-idx 14); `readme_parts/ch02.md` บรรทัด 47–49 เพิ่มเนื้อหาตรงกัน |
| 4 | ยืนยันว่าแก้แล้ว | `notebooks/02_read_show_save.ipynb` Cell 17 (0-idx 16) ลบข้อความที่ระบุว่าค่าเริ่มต้นคือ 1 และอ้างไปยังหัวข้อ `2.6`; Cell 32 (0-idx 31) อธิบาย PNG filter (`IMWRITE_PNG_FILTER_SUB`) และ zlib strategy (`IMWRITE_PNG_STRATEGY_RLE` vs `DEFAULT`) เมื่อส่งและไม่ส่ง `params`; Cell 33 (0-idx 32) วัดขนาดได้ `png_default_bytes = 937286`, `png_explicit_level1_bytes = 814766`, และ `png_default_equals_level1_rle_sub = 1` (`True`) ตรงกับ `results/ch02.json` และ `readme_parts/ch02.md` บรรทัด 79, 99–101 |
| 5 | ยืนยันว่าแก้แล้ว | `readme_parts/ch02.md` บรรทัด 162–175 (`2.3`) สร้าง `dragon` และ `fg_bgra = np.dstack([bgr, alpha])`, `bg = img.copy()`, `y, x = 10, 460`, `h, w = fg_bgra.shape[:2]` ครบถ้วน ทดสอบรันโค้ดหัวข้อ `2.3` ทั้ง 5 บล็อกต่อเนื่องจากบล็อกแรกได้โดยไม่เกิด error |
| 6 | ยืนยันว่าแก้แล้ว | ตรวจด้วยสคริปต์: คีย์ทั้งหมด 70 คีย์ใน `results/ch02.json` ถูกอ้างด้วย `{{ch02.*}}` ใน `readme_parts/ch02.md` ครบทุกคีย์ (รวม `psnr_example_diff5`, `imwrite_missing_dir_return`, `file_png_bytes`, `roundtrip_png_equal`, `dragon_alpha_min` และคีย์ใหม่ 3 คีย์เรื่อง PNG); Cell 17 (0-idx 16) และ `ch02.md` บรรทัด 98 ระบุว่า `imwrite` รับภาพเทา 2 มิติ `(H, W)` ได้ |

**ตรวจกติกาหลักรอบที่ 2 และปัญหาใหม่:** ไม่พบฟังก์ชันของบทหลัง ๆ หรือฟังก์ชันที่ยังไม่อธิบายก่อนใช้งานในทั้ง `02_read_show_save.ipynb` และ `readme_parts/ch02.md` (ส่วนที่ขยายเรื่อง JPEG 5 ขั้นตอนและตัวอย่างคำนวณ $q = 10, 50, 90$ ตรวจคณิตศาสตร์แล้วถูกต้องทุกค่า; notebook ไม่มี error cell, ภาพทั้ง 4 ภาพครบถ้วน) ไม่พบปัญหาใหม่

ผลรอบที่ 2: ผ่าน
