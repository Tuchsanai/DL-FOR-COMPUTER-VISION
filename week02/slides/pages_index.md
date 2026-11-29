# ดัชนีหน้าในสไลด์ → ไฟล์โครงสไลด์ (สร้างจากลำดับของ tools/build_slides.py)

| หน้า | ไฟล์ | ลำดับใน JSON (เริ่ม 0) | ชนิด | หัวข้อ |
|---|---|---|---|---|
| 1 | (tools/build_slides.py) | - | - | ปก |
| 2 | (tools/build_slides.py) | - | - | คำถามของบท |
| 3 | (tools/build_slides.py) | - | - | แผนของบท |
| 4 | (tools/build_slides.py) | - | - | เตรียมเครื่อง |
| 5 | (tools/build_slides.py) | - | - | หน้าคั่น ภาค A |
| 6 | slides/ch01.json | 0 | question | บทที่ 1 แสดงว่าภาพดิจิทัลคือตารางตัวเลขที่กล้องวัดและปัดค่าไว้ |
| 7 | slides/ch01.json | 1 | explain | ภาพดิจิทัลเกิดจากการสุ่มตำแหน่งแล้วปัดความสว่างเป็นระดับ |
| 8 | slides/ch01.json | 2 | equation | การปัดค่าเป็นระดับผิดพลาดได้ไม่เกินครึ่งหนึ่งของความกว้างขั้น |
| 9 | slides/ch01.json | 3 | explain | ภาพที่ดูเป็นขาวดำล้วนยังมีค่ากลางอยู่ตามขอบของวัตถุ |
| 10 | slides/ch01.json | 4 | equation | PSNR สูงแปลว่าใกล้ต้นฉบับ เพราะ MSE อยู่ในตัวส่วนของสูตร |
| 11 | slides/ch01.json | 5 | code | โค้ดลด bit depth ตามสูตรแล้ววัดผลด้วย PSNR ที่เขียนเอง |
| 12 | slides/ch01.json | 6 | explain | ลด bit depth แล้ว PSNR ลดลงเร็ว และท้องฟ้าเกิดแถบสีเป็นขั้นก่อน |
| 13 | slides/ch01.json | 7 | explain | รายละเอียดที่หายไปจาก sampling กู้คืนด้วยการขยายกลับไม่ได้ |
| 14 | slides/ch01.json | 8 | explain | ใช้ img[x, y] จะได้พิกเซลผิดตำแหน่ง เพราะ NumPy เรียงแถวก่อน |
| 15 | slides/ch01.json | 9 | exercise | โจทย์ท้ายบท: ทดลอง bit depth ความละเอียด และขนาดข้อมูลดิบ |
| 16 | slides/ch02.json | 0 | question | บทที่ 2 แสดงวิธีอ่าน แสดง และบันทึกภาพโดยรู้ว่าข้อมูลเสียไปเท่าใด |
| 17 | slides/ch02.json | 1 | equation | คุณภาพ JPEG ต่ำทำให้ขั้น Q ใหญ่ การปัดเศษจึงทิ้งข้อมูลมากขึ้น |
| 18 | slides/ch02.json | 2 | explain | JPEG ปัดสัมประสิทธิ์ความถี่สูงทิ้ง จึงเกิด blocking และ ringing |
| 19 | slides/ch02.json | 3 | equation | PSNR วัดความเสียหายจากการบีบอัด ยิ่ง MSE น้อย PSNR ยิ่งสูง |
| 20 | slides/ch02.json | 4 | code | ตรวจ None ทันทีหลังอ่านไฟล์ แล้ววัดขนาดและ PSNR ของ JPEG ทุกระดับ |
| 21 | slides/ch02.json | 5 | explain | ไฟล์ JPEG ยิ่งเล็ก PSNR ยิ่งต่ำ และคุณภาพ 100 ก็ยังสูญเสียข้อมูล |
| 22 | slides/ch02.json | 6 | equation | Alpha blending ผสมภาพหน้ากับพื้นหลังตามความทึบของพิกเซล |
| 23 | slides/ch02.json | 7 | explain | IMREAD_COLOR ตัดช่อง alpha ทิ้ง จึงต้องอ่านด้วย IMREAD_UNCHANGED |
| 24 | slides/ch02.json | 8 | explain | ส่งภาพ BGR ให้ matplotlib โดยตรง ท้องฟ้าจึงกลายเป็นสีส้มน้ำตาล |
| 25 | slides/ch02.json | 9 | exercise | โจทย์ท้ายบท: เทียบคุณภาพ JPEG ขนาดไฟล์ และวิธีอ่านภาพย่อ |
| 26 | slides/ch03.json | 0 | question | บทที่ 3 แสดงวิธีแก้ค่าพิกเซลโดยไม่วนกลับและไม่แก้ต้นฉบับ |
| 27 | slides/ch03.json | 1 | explain | NumPy บวก uint8 แล้ววนกลับ แต่ OpenCV อิ่มตัวที่ 0 และ 255 |
| 28 | slides/ch03.json | 2 | equation | ความสว่าง contrast และการยืดช่วงค่าล้วนเป็นการแปลงเชิงเส้น |
| 29 | slides/ch03.json | 3 | explain | alpha ปรับ contrast ส่วน beta เลื่อนความสว่างของทั้งภาพ |
| 30 | slides/ch03.json | 4 | equation | Gamma ยกกำลังค่าพิกเซล จึงปรับส่วนมืดและส่วนสว่างไม่เท่ากัน |
| 31 | slides/ch03.json | 5 | code | OpenCV บวกแบบอิ่มตัว และ gamma ใช้ตาราง 256 ค่าผ่าน cv2.LUT |
| 32 | slides/ch03.json | 6 | explain | gamma น้อยกว่า 1 ยกส่วนมืดขึ้นโดยท้องฟ้าเปลี่ยนไม่มาก |
| 33 | slides/ch03.json | 7 | explain | normalize ยืดช่วงค่าให้เต็ม 0–255 แต่ไม่สร้างระดับความสว่างใหม่ |
| 34 | slides/ch03.json | 8 | explain | แก้ภาพที่ตัดมาแล้วต้นฉบับเปลี่ยนด้วย เพราะ slice เป็น view |
| 35 | slides/ch03.json | 9 | exercise | โจทย์ท้ายบท: ทดลอง gamma แก้ ROI ผ่าน view และผสมภาพไล่ระดับ |
| 36 | (tools/build_slides.py) | - | - | หน้าคั่น ภาค B |
| 37 | slides/ch04.json | 0 | question | บทที่ 4 ตอบว่าควรเลือก color space ใดเพื่อแยกวัตถุตามสี |
| 38 | slides/ch04.json | 1 | equation | Luma ถ่วงน้ำหนักสีเขียวมากที่สุด และ YCrCb ใช้ Y เดียวกันนี้ |
| 39 | slides/ch04.json | 2 | explain | Rec. 601 แยกแดง เขียว น้ำเงินได้ แต่ค่าเฉลี่ยธรรมดาให้เทาเท่ากัน |
| 40 | slides/ch04.json | 3 | equation | HSV เก็บชนิดของสีเป็นมุม H หารสอง และแยกความสว่างไว้ใน V |
| 41 | slides/ch04.json | 4 | tiles | คำนวณด้วยมือ 1 พิกเซล: R = 230, G = 80, B = 90 ได้ค่าเดียวกับ OpenCV |
| 42 | slides/ch04.json | 5 | explain | OpenCV เก็บ Hue เป็นองศาหารสอง และสีแดงอยู่ทั้งสองปลายของช่วง |
| 43 | slides/ch04.json | 6 | code | สูตรที่คำนวณเองตรงกับ OpenCV และ inRange แยกกล้วยด้วยช่วง HSV |
| 44 | slides/ch04.json | 7 | explain | เมื่อแสงลดลง H และ S คงที่ HSV จึงแยกกล้วยได้ต่อเนื่อง |
| 45 | slides/ch04.json | 8 | explain | สีผิวกระจุกในช่วง Cr และ Cb แคบ YCrCb จึงแยกมือได้ดีกว่า HSV |
| 46 | slides/ch04.json | 9 | explain | ช่วงสีแดงช่วงเดียวจับลูกโป่งได้บางส่วน ต้องรวมสองช่วงด้วย OR |
| 47 | slides/ch04.json | 10 | exercise | โจทย์ท้ายบท: ปรับขอบล่างของ V หาช่วงสีลูกโป่ง และทดสอบสีผิว |
| 48 | slides/ch05.json | 0 | question | บทที่ 5 แสดงว่า histogram บอกลักษณะของภาพและใช้ปรับ contrast ได้ |
| 49 | slides/ch05.json | 1 | equation | Histogram นับพิกเซลของแต่ละระดับ และ CDF คือผลรวมสะสมของมัน |
| 50 | slides/ch05.json | 2 | explain | รูปร่างของ histogram บอกได้ทันทีว่าภาพมืด สว่างจ้า หรือซีด |
| 51 | slides/ch05.json | 3 | equation | Equalization ใช้ CDF เป็นฟังก์ชันแปลง จึงกระจายระดับที่แออัดออก |
| 52 | slides/ch05.json | 4 | explain | Equalization ทำให้ CDF เกือบเป็นเส้นตรง แต่ไม่สร้างระดับใหม่ |
| 53 | slides/ch05.json | 5 | equation | clipLimit จำกัดความสูงของ bin จึงจำกัดความชันของฟังก์ชันแปลง |
| 54 | slides/ch05.json | 6 | explain | CLAHE ปรับทีละ tile จึงลดเงาบนหน้าหนังสือได้ดีกว่า equalizeHist |
| 55 | slides/ch05.json | 7 | code | ภาพสีต้องใช้ CLAHE เฉพาะช่อง L ของ Lab เพื่อไม่ให้สีเพี้ยน |
| 56 | slides/ch05.json | 8 | explain | ใช้ค่าเริ่มต้น clipLimit 40 แล้วพื้นเรียบจะด่างและเห็นขอบ tile |
| 57 | slides/ch05.json | 9 | exercise | โจทย์ท้ายบท: หา clipLimit ที่สมดุล และทดลอง histogram กับ mask |
| 58 | slides/ch06.json | 0 | question | บทที่ 6 แสดงวิธีย่อขยาย หมุน และดึงภาพเอียงให้ตรงอย่างถูกวิธี |
| 59 | slides/ch06.json | 1 | equation | Bilinear ถ่วงน้ำหนัก 4 พิกเซลตามระยะจากตำแหน่งที่เป็นทศนิยม |
| 60 | slides/ch06.json | 2 | explain | ทุกการแปลงเชิงเรขาคณิตต้อง interpolate ค่าสีระหว่างพิกเซล |
| 61 | slides/ch06.json | 3 | explain | ย่อภาพด้วย INTER_AREA และขยายด้วย INTER_CUBIC ได้ PSNR สูงสุด |
| 62 | slides/ch06.json | 4 | equation | เมทริกซ์หมุนรักษาศูนย์กลางไว้ แต่กรอบภาพหลังหมุนต้องโตขึ้น |
| 63 | slides/ch06.json | 5 | equation | Affine มี 6 ค่าใช้จุด 3 คู่ ส่วน homography มี 8 ค่าใช้ 4 คู่ |
| 64 | slides/ch06.json | 6 | explain | กระดาษที่ถ่ายเฉียงต้องใช้ perspective จากจุด 4 คู่ ไม่ใช่ affine |
| 65 | slides/ch06.json | 7 | code | มุมทั้งสี่ต้องเป็น float32 และเรียงลำดับเดียวกันทั้งสองชุด |
| 66 | slides/ch06.json | 8 | explain | หมุนด้วย dsize เดิมทำให้มุมภาพหาย ต้องขยายกรอบตามสูตร |
| 67 | slides/ch06.json | 9 | exercise | โจทย์ท้ายบท: ย่อ 8 เท่า หมุนหลายมุม และดึงกล่องโจทย์ให้ตรง |
| 68 | slides/ch07.json | 0 | question | บทที่ 7 ตอบคำถามว่าจะแสดงผลลัพธ์ของโปรแกรมลงบนภาพอย่างไร |
| 69 | slides/ch07.json | 1 | explain | ฟังก์ชันวาดทุกตัวใช้พิกัด (x, y) สี BGR และวาดทับ array เดิม |
| 70 | slides/ch07.json | 2 | equation | LINE_8 ใช้พิกเซลน้อยกว่า LINE_4 และ LINE_AA ผสมสีที่ขอบเส้น |
| 71 | slides/ch07.json | 3 | explain | LINE_AA ให้ขอบไล่ระดับสำหรับคนดู ส่วน LINE_8 เหมาะกับ mask |
| 72 | slides/ch07.json | 4 | equation | org คือซ้ายล่างของเส้นฐาน กรอบข้อความจึงยื่นขึ้นและลงจากจุดนั้น |
| 73 | slides/ch07.json | 5 | explain | กรอบจาก getTextSize ตรงกับหางตัวอักษร แต่ขอบบนเผื่อที่ว่างไว้ |
| 74 | slides/ch07.json | 6 | code | ป้ายชื่อวัดขนาดด้วย getTextSize และเลือกสีตัวอักษรจากความสว่าง |
| 75 | slides/ch07.json | 7 | explain | ป้ายสีเข้มใช้ตัวอักษรขาว ส่วนป้ายสีสว่างใช้ตัวอักษรดำ |
| 76 | slides/ch07.json | 8 | explain | putText เปลี่ยนอักษรไทยเป็นเครื่องหมาย ? จึงต้องเขียนด้วย Pillow |
| 77 | slides/ch07.json | 9 | exercise | โจทย์ท้ายบท: ปรับป้ายชื่อและวัดพื้นที่ของรูปที่วาด |
| 78 | slides/ch08.json | 0 | question | บทที่ 8 ตอบคำถามว่าจะทำงานกับเฉพาะบางส่วนของภาพได้อย่างไร |
| 79 | slides/ch08.json | 1 | explain | Bitwise ของ mask ที่มีเพียง 0 และ 255 คือการดำเนินการของเซต |
| 80 | slides/ch08.json | 2 | equation | จำนวนพิกเซลของ mask เป็นไปตามหลักการเพิ่มเข้าตัดออก |
| 81 | slides/ch08.json | 3 | explain | bitwise_and(img, img, mask) คัดลอกเฉพาะส่วนที่ mask เป็นสีขาว |
| 82 | slides/ch08.json | 4 | code | mask วงกลมกับ NOT ของมันแบ่งภาพเป็นสองส่วนที่รวมกันได้ทั้งภาพ |
| 83 | slides/ch08.json | 5 | explain | รวม mask ท้องฟ้ากับเมฆด้วย OR แล้วกลับด้านจึงได้ตัวอาคาร |
| 84 | slides/ch08.json | 6 | equation | วางโลโก้โดยเจาะรูในพื้นหลังแล้ว OR กับโลโก้บนพื้นดำ |
| 85 | slides/ch08.json | 7 | explain | วางโลโก้ด้วย mask ไม่มีขาวรั่ว ต่างจาก cv2.add ที่ได้กล่องขาว |
| 86 | slides/ch08.json | 8 | explain | ข้อผิดพลาดที่พบบ่อย: ตั้ง T สูงเกินไปจึงเกิดเส้นขอบขาวรอบโลโก้ |
| 87 | slides/ch08.json | 9 | exercise | โจทย์ท้ายบท: ตรวจสูตรของเซตและปรับ mask ด้วยตนเอง |
| 88 | (tools/build_slides.py) | - | - | หน้าคั่น ภาค C |
| 89 | slides/ch09.json | 0 | question | บทที่ 9 ตอบคำถามว่าจะแยกวัตถุออกจากพื้นหลังเป็นภาพขาวดำอย่างไร |
| 90 | slides/ch09.json | 1 | equation | Threshold แบบ BINARY เทียบแต่ละพิกเซลกับ T แล้วให้ผลเพียงสองค่า |
| 91 | slides/ch09.json | 2 | explain | Threshold ทั้ง 5 แบบเป็นฟังก์ชันแปลงค่าที่เปลี่ยนพฤติกรรมที่ T |
| 92 | slides/ch09.json | 3 | equation | Otsu เลือก T ที่ทำให้ความแปรปรวนระหว่างสองกลุ่มสูงสุด |
| 93 | slides/ch09.json | 4 | explain | Otsu เลือก T ของแถบข้อความที่ยอดของ between-class variance |
| 94 | slides/ch09.json | 5 | explain | ภาพที่มีเงาไม่มีค่า T เดียวที่ถูกต้องสำหรับทั้งหน้า |
| 95 | slides/ch09.json | 6 | equation | Adaptive threshold คำนวณเกณฑ์ใหม่จากเพื่อนบ้านของทุกพิกเซล |
| 96 | slides/ch09.json | 7 | code | adaptiveThreshold ใช้หน้าต่าง 31 × 31 และ C = 10 กับหน้าที่มีเงา |
| 97 | slides/ch09.json | 8 | explain | ข้อผิดพลาดที่พบบ่อย: ใช้ T ค่าเดียวกับเอกสารที่มีเงาจะได้ปื้นดำ |
| 98 | slides/ch09.json | 9 | exercise | โจทย์ท้ายบท: สำรวจ Otsu และปรับพารามิเตอร์ของ adaptive |
| 99 | slides/ch10.json | 0 | question | บทที่ 10 ตอบคำถามว่าฟิลเตอร์คำนวณจากพิกเซลรอบข้างอย่างไร |
| 100 | slides/ch10.json | 1 | equation | Convolution คูณ kernel กับพิกเซลใต้หน้าต่างแล้วบวกเป็นค่าใหม่ |
| 101 | slides/ch10.json | 2 | explain | Mean 3×3 ที่เลื่อนผ่านขอบลำต้นให้ค่าลดทีละขั้น ภาพจึงเบลอ |
| 102 | slides/ch10.json | 3 | explain | ผลรวมของ kernel บอกว่าฟิลเตอร์จะเบลอ ทำให้คม หรือหาขอบ |
| 103 | slides/ch10.json | 4 | equation | Gaussian ลดน้ำหนักตามระยะ ส่วน bilateral ลดน้ำหนักข้ามขอบด้วย |
| 104 | slides/ch10.json | 5 | explain | Median เลือกค่ากลาง ค่าผิดปกติจึงไม่ดึงผลลัพธ์ไปด้วย |
| 105 | slides/ch10.json | 6 | equation | PSNR วัดว่าภาพที่กู้คืนใกล้ต้นฉบับเพียงใด ยิ่งสูงยิ่งดี |
| 106 | slides/ch10.json | 7 | code | ลูปเดียววัด PSNR ของฟิลเตอร์ 4 ชนิดที่ kernel ขนาด 3, 5 และ 7 |
| 107 | slides/ch10.json | 8 | fig | ชนิดของสัญญาณรบกวนเป็นตัวกำหนดว่าฟิลเตอร์ใดดีที่สุด |
| 108 | slides/ch10.json | 9 | explain | เลือกฟิลเตอร์ตามชนิดสัญญาณรบกวน และใช้ kernel เล็กที่สุดที่พอ |
| 109 | slides/ch10.json | 10 | explain | ใช้ Gaussian หรือ bilateral กับ salt-and-pepper แล้วยังเหลือจุด |
| 110 | slides/ch10.json | 11 | exercise | โจทย์ท้ายบท: คำนวณด้วยมือและหาขีดจำกัดของฟิลเตอร์ |
| 111 | slides/ch11.json | 0 | question | บทที่ 11 ตอบคำถามว่าจะหาตำแหน่งขอบของวัตถุในภาพได้อย่างไร |
| 112 | slides/ch11.json | 1 | equation | ขอบคือจุดที่อนุพันธ์มีขนาดใหญ่ และ gradient ชี้ตั้งฉากกับขอบ |
| 113 | slides/ch11.json | 2 | equation | Sobel คือการเบลอคูณผลต่าง ส่วน Laplacian ใช้อนุพันธ์อันดับสอง |
| 114 | slides/ch11.json | 3 | explain | Sobel แยกขอบแนวตั้งไว้ใน Gx และขอบแนวนอนไว้ใน Gy |
| 115 | slides/ch11.json | 4 | explain | Laplacian ขยายสัญญาณรบกวนมาก จึงต้องเบลอก่อนเป็น LoG |
| 116 | slides/ch11.json | 5 | explain | Canny เปลี่ยนค่า gradient เป็นเส้นขอบบาง 1 พิกเซลด้วย 4 ขั้น |
| 117 | slides/ch11.json | 6 | code | cv2.Canny ไม่ได้เบลอให้ จึงต้องเรียก GaussianBlur ก่อนเสมอ |
| 118 | slides/ch11.json | 7 | explain | ลด low ทำให้เส้นขอบต่อยาวขึ้น เพิ่ม high ทำให้กลุ่มขอบหายทั้งกลุ่ม |
| 119 | slides/ch11.json | 8 | explain | ลืมเบลอก่อน Canny ภาพที่มีสัญญาณรบกวนจะได้ขอบปลอมเต็มภาพ |
| 120 | slides/ch11.json | 9 | exercise | โจทย์ท้ายบท: ปรับ threshold ของ Canny และวิเคราะห์ทิศของขอบ |
| 121 | slides/ch12.json | 0 | question | บทที่ 12 ตอบคำถามว่าจะทำความสะอาด mask ที่มีจุดรบกวนและรูอย่างไร |
| 122 | slides/ch12.json | 1 | equation | Erosion คือค่าต่ำสุดใต้ SE ส่วน dilation คือค่าสูงสุด |
| 123 | slides/ch12.json | 2 | explain | Erosion ทำให้วัตถุสีขาวบางลง ส่วน dilation ทำให้หนาขึ้น |
| 124 | slides/ch12.json | 3 | equation | Opening และ closing คือ erode กับ dilate ที่สลับลำดับกัน |
| 125 | slides/ch12.json | 4 | explain | Opening ลบจุดขาว ส่วน closing อุดรูดำในวัตถุ |
| 126 | slides/ch12.json | 5 | code | ทำความสะอาด mask สีแดงด้วย opening แล้วตามด้วย closing |
| 127 | slides/ch12.json | 6 | explain | SE ต้องใหญ่กว่าก้อนรบกวนและรู จึงลบและอุดได้หมด |
| 128 | slides/ch12.json | 7 | explain | ลำดับของ open และ close ต้องเริ่มจากปัญหาที่รุนแรงกว่า |
| 129 | slides/ch12.json | 8 | explain | Erode ตัวอักษรดำบนพื้นขาวทำให้หนาขึ้น จึงต้องกลับสีก่อน |
| 130 | slides/ch12.json | 9 | exercise | โจทย์ท้ายบท: เปรียบเทียบรูปร่างของ SE และเลือกขนาดที่พอดี |
| 131 | slides/ch13.json | 0 | question | บทที่ 13 เปลี่ยน mask ให้เป็นวัตถุที่นับ วัด และจำแนกรูปทรงได้ |
| 132 | slides/ch13.json | 1 | explain | findContours เห็นเฉพาะวัตถุสีขาว จึงต้องเลือก threshold ให้ถูก |
| 133 | slides/ch13.json | 2 | explain | Hierarchy บอกว่าขอบใดเป็นรู จึงเลือกนับเฉพาะขอบนอกได้ |
| 134 | slides/ch13.json | 3 | equation | พื้นที่และจุดศูนย์กลางคำนวณจากจุดของ contour ได้โดยตรง |
| 135 | slides/ch13.json | 4 | equation | Circularity ของวงกลมเท่ากับ 1 ส่วนจัตุรัสและสามเหลี่ยมได้น้อยกว่า |
| 136 | slides/ch13.json | 5 | explain | Douglas–Peucker ทิ้งจุดที่ห่างจากเส้นไม่เกิน ε จึงเหลือเฉพาะมุม |
| 137 | slides/ch13.json | 6 | code | จำนวนจุดหลัง approxPolyDP ร่วมกับ circularity ใช้จำแนกรูปทรงได้ |
| 138 | slides/ch13.json | 7 | explain | ที่ ε = 2% จำแนกได้ครบทั้ง 4 ชิ้น แต่วงกลมต้องอาศัย circularity |
| 139 | slides/ch13.json | 8 | explain | ช่องระหว่างนิ้วเป็น convexity defect ที่ลึก จึงใช้นับนิ้วได้ |
| 140 | slides/ch13.json | 9 | explain | Connected components นับวัตถุได้ แต่ผลขึ้นกับ connectivity |
| 141 | slides/ch13.json | 10 | versus | วัตถุสีดำบนพื้นขาวได้ contour เดียวเท่าทั้งภาพ ต้องกลับสีก่อน |
| 142 | slides/ch13.json | 11 | exercise | โจทย์ท้ายบท: ทดลองพารามิเตอร์ของการจำแนกและการนับ |
| 143 | (tools/build_slides.py) | - | - | หน้าคั่น ภาค D |
| 144 | slides/ch14.json | 0 | question | บทที่ 14 รวมจุดขอบที่กระจัดกระจายให้เป็นเส้นตรงและวงกลมด้วยการโหวต |
| 145 | slides/ch14.json | 1 | equation | เส้นตรงมี 2 พารามิเตอร์ วงกลมมี 3 และจุดขอบโหวตหาค่าเหล่านั้น |
| 146 | slides/ch14.json | 2 | explain | จุดบนเส้นตรงเดียวกันโหวตให้ช่อง (θ, ρ) เดียวกัน จึงเกิดยอดในตาราง |
| 147 | slides/ch14.json | 3 | explain | HoughLines คืนเส้นอนันต์ และ threshold ควบคุมจำนวนเส้นที่ได้ |
| 148 | slides/ch14.json | 4 | explain | HoughLinesP คืนท่อนเส้นที่มีจุดปลาย จึงตรงกับโครงบ้านจริง |
| 149 | slides/ch14.json | 5 | code | โค้ดหาขอบด้วย Canny ก่อน แล้วจึงเรียก HoughLines และ HoughLinesP |
| 150 | slides/ch14.json | 6 | explain | param2 คือคะแนนขั้นต่ำของศูนย์กลาง ค่าสูงเกินไปทำให้พลาดลูกสีแดง |
| 151 | slides/ch14.json | 7 | code | HoughCircles รับภาพ grayscale ที่เบลอแล้ว ไม่ใช่ภาพขอบจาก Canny |
| 152 | slides/ch14.json | 8 | fig | HoughCircles พลาดเมื่อรับภาพ Canny หรือตั้งระยะกับรัศมีผิด |
| 153 | slides/ch14.json | 9 | exercise | โจทย์ท้ายบท: ปรับพารามิเตอร์ของ Hough ให้ได้ผลครบและไม่เกิน |
| 154 | slides/ch15.json | 0 | question | บทที่ 15 แยกวัตถุที่ชิดกันและพื้นหลังที่ซับซ้อนด้วยเทคนิคขั้นสูง |
| 155 | slides/ch15.json | 1 | equation | Distance transform มียอดที่ศูนย์กลางวัตถุ จึงใช้หาแกนเหรียญได้ |
| 156 | slides/ch15.json | 2 | explain | Marker ของ watershed มาจากแกนกลางเหรียญที่ตัดด้วยระยะถึงพื้นหลัง |
| 157 | slides/ch15.json | 3 | code | ติดป้ายแกนกลางทีละเกาะ แล้วให้ watershed ท่วมจากป้ายเหล่านั้น |
| 158 | slides/ch15.json | 4 | fig | Watershed แยกเหรียญที่ชิดกันได้ครบ ส่วน contour นับรวมเป็นกลุ่ม |
| 159 | slides/ch15.json | 5 | explain | GrabCut ด้วยกรอบอย่างเดียวติดเมฆมาด้วย ต้องเพิ่มป้ายจึงตัดได้สะอาด |
| 160 | slides/ch15.json | 6 | equation | K-Means หาสีตัวแทน K สีที่ทำให้ผลรวมระยะกำลังสองต่ำที่สุด |
| 161 | slides/ch15.json | 7 | explain | K-Means แทนพิกเซลด้วยสีตัวแทน K สี และ K มากขึ้นให้ PSNR สูงขึ้น |
| 162 | slides/ch15.json | 8 | explain | ตัดแกนที่ 0.70 หรือข้าม MORPH_CLOSE ทำให้นับเหรียญผิด |
| 163 | slides/ch15.json | 9 | exercise | โจทย์ท้ายบท: หาช่วงพารามิเตอร์ที่ให้ผลแบ่งส่วนถูกต้อง |
| 164 | slides/ch16.json | 0 | question | บทที่ 16 หาจุดอ้างอิงที่จับคู่ข้ามภาพได้แม้ภาพหมุน ย่อ หรือบิด |
| 165 | slides/ch16.json | 1 | equation | จุดเป็นมุมเมื่อค่าลักษณะเฉพาะทั้งสองของ M มีค่ามาก |
| 166 | slides/ch16.json | 2 | explain | มุมมีความเข้มเปลี่ยนทุกทิศ จึงเป็นจุดอ้างอิงที่หาซ้ำได้ |
| 167 | slides/ch16.json | 3 | explain | ORB ให้ตำแหน่ง ทิศทาง และ descriptor จึงหาจุดเดิมได้แม้ภาพหมุน |
| 168 | slides/ch16.json | 4 | equation | คู่จุดต้องชนะอันดับสองชัดเจน และฉายด้วย H แล้วคลาดเคลื่อนน้อย |
| 169 | slides/ch16.json | 5 | code | โค้ด ORB จับคู่ด้วย Hamming คัดด้วย ratio test แล้วหา H ด้วย RANSAC |
| 170 | slides/ch16.json | 6 | explain | Ratio test เก็บเฉพาะคู่ที่ชนะอันดับสองชัดเจน จึงตัดคู่ผิดออกได้ |
| 171 | slides/ch16.json | 7 | explain | RANSAC ประมาณ homography จาก inlier จึงดึงภาพกลับได้แม่นยำ |
| 172 | slides/ch16.json | 8 | explain | Template matching ต้องทำ NMS และใช้ไม่ได้เมื่อวัตถุย่อหรือหมุน |
| 173 | slides/ch16.json | 9 | exercise | โจทย์ท้ายบท: หาขีดจำกัดของตัวตรวจจับและการจับคู่ |
| 174 | slides/ch17.json | 0 | question | บทที่ 17 ต่อยอดจากภาพนิ่งสู่การหาวัตถุเคลื่อนที่ในวิดีโอทีละเฟรม |
| 175 | slides/ch17.json | 1 | explain | วิดีโอคือลำดับเฟรมที่เล่นด้วยอัตราคงที่ และอ่านได้ทีละเฟรม |
| 176 | slides/ch17.json | 2 | equation | พิกเซลที่ต่างจากเฟรมก่อนเกิน τ ถูกจัดเป็นพิกเซลเคลื่อนที่ |
| 177 | slides/ch17.json | 3 | equation | MOG2 จับคู่พิกเซลกับ Gaussian ของพื้นหลัง แล้วปรับตามอัตรา α |
| 178 | slides/ch17.json | 4 | code | โค้ดแยกวัตถุด้วย MOG2 เก็บเฉพาะค่า 255 แล้วทำ Open และ Close |
| 179 | slides/ch17.json | 5 | explain | absdiff เห็นเพียงขอบของวัตถุ ส่วน MOG2 ได้ตัววัตถุเต็มรูป |
| 180 | slides/ch17.json | 6 | explain | Connected components บน mask ของ MOG2 ตีกรอบวัตถุได้ทั้งสองชิ้น |
| 181 | slides/ch17.json | 7 | explain | MOG2 ปรับตัวเมื่อแสงเปลี่ยน ขณะที่ภาพอ้างอิงคงที่ผิดทั้งภาพ |
| 182 | slides/ch17.json | 8 | versus | ใช้ fg > 0 รวมเงาเข้ากับวัตถุ ต้องคัดเฉพาะ fg == 255 |
| 183 | slides/ch17.json | 9 | exercise | โจทย์ท้ายบท: ปรับปรุงและบันทึกผลการตรวจจับการเคลื่อนไหว |
| 184 | (tools/build_slides.py) | - | - | หน้าคั่น ภาค E |
| 185 | slides/app1.json | 0 | explain | ช่วงสีใน HSV ใช้แยกลูกโป่งจากผนังได้ |
| 186 | slides/app1.json | 1 | equation | สัดส่วนทับซ้อนช่วยหา contour ของลูกโป่งฟ้า |
| 187 | slides/app1.json | 2 | explain | ช่วงสีฟ้าที่กว้างขึ้นทำให้ผนังติดเข้ามา |
| 188 | slides/app1.json | 3 | fig | ผลการนับครอบคลุมลูกโป่งทั้งห้ากลุ่มสี |
| 189 | slides/app1.json | 4 | explain | ลูกโป่งแดงที่ซ้อนกันถูกนับเป็นชิ้นเดียว |
| 190 | slides/app2.json | 0 | explain | กรอบกระดาษสี่มุมใช้ดึงภาพให้หน้าตรงได้ |
| 191 | slides/app2.json | 1 | equation | พิกัดมุมใช้จัดลำดับและกำหนดขนาดภาพได้ |
| 192 | slides/app2.json | 2 | explain | เกณฑ์พื้นที่ช่วยแยกกรอบใบงานจากเส้นตาราง |
| 193 | slides/app2.json | 3 | fig | Adaptive Threshold รักษาเส้นดินสอหลังปรับมุม |
| 194 | slides/app2.json | 4 | explain | ขอบหนังสือที่หลุดเฟรมทำให้หากรอบสี่มุมไม่ได้ |
| 195 | slides/app3.json | 0 | explain | เกณฑ์ความสว่างสูงช่วยแยกข้อความสีขาว |
| 196 | slides/app3.json | 1 | explain | การกรองชิ้นส่วนช่วยรักษาสระและวรรณยุกต์ |
| 197 | slides/app3.json | 2 | fig | การกลับสีให้ผลเป็นข้อความดำบนพื้นขาว |
| 198 | slides/app3.json | 3 | explain | เกณฑ์คงที่เลือกข้อความพลาดเมื่อแสงเปลี่ยน |
| 199 | slides/app4.json | 0 | explain | การหด mask จำกัดการตรวจให้ห่างจากขอบไข่ |
| 200 | slides/app4.json | 1 | equation | ครึ่งเส้นรอบรูปใช้ประมาณความยาวรอยร้าวบาง |
| 201 | slides/app4.json | 2 | explain | การหด mask ช่วยตัดขอบไข่ที่ดูคล้ายรอยร้าว |
| 202 | slides/app4.json | 3 | fig | ขอบที่ตรวจพบทับแนวรอยร้าวบนเปลือกไข่ |
| 203 | slides/app4.json | 4 | explain | สัญญาณรบกวนทำให้ mask ไข่ล้ำสู่พื้นหลัง |
| 204 | slides/app5.json | 0 | explain | การตัดภาพเฉพาะกระดานกันตัวปล่อยออกจากการนับ |
| 205 | slides/app5.json | 1 | equation | วงกลมหนึ่งหน่วยทำให้ Hue สองปลายอยู่ใกล้กัน |
| 206 | slides/app5.json | 2 | fig | K-Means แยกจุดบนวงกลม Hue ได้หกกลุ่ม |
| 207 | slides/app5.json | 3 | fig | การนับแยกสีได้ลูกบอลครบทั้งกระดาน |
| 208 | slides/app5.json | 4 | explain | เมื่อภาพมืดลง ขอบอ่อนทำให้ตรวจพบลูกบอลน้อยลง |
| 209 | slides/app6.json | 0 | explain | ภาพถ่ายกับภาพลายเส้นใช้วิธีแยกมือต่างกัน |
| 210 | slides/app6.json | 1 | equation | กฎของโคไซน์ใช้คัดจุดเว้าที่เป็นมุมแหลม |
| 211 | slides/app6.json | 2 | explain | จุดเว้าดิบรวมรอยหยักที่ขอบมือ |
| 212 | slides/app6.json | 3 | fig | ร่องนิ้วที่ผ่านเกณฑ์ช่วยให้นับนิ้วได้ครบ |
| 213 | slides/app6.json | 4 | explain | มือที่แตะกันทำให้ร่องนิ้วกลายเป็นรูปิด |
| 214 | slides/app7.json | 0 | explain | การจำกัดตำแหน่งช่วยแยกสนามจากต้นไม้ |
| 215 | slides/app7.json | 1 | fig | สีขาวและสีน้ำเงินช่วยคัดวงกลมลวง |
| 216 | slides/app7.json | 2 | explain | ผลตรวจจับพบลูกฟุตบอลและเสื้อขาวครบ |
| 217 | slides/app7.json | 3 | explain | สีผิวแขนและพุ่มไม้รบกวนการนับเสื้อ |
| 218 | slides/app8.json | 0 | explain | หน้ากากสี่เหลี่ยมคางหมูช่วยตัดขอบนอกถนน |
| 219 | slides/app8.json | 1 | equation | ความชันแยกกลุ่มท่อนเส้นก่อนเฉลี่ยแนวเลน |
| 220 | slides/app8.json | 2 | fig | หน้ากากลดท่อนเส้นจากขอบฟ้าและหญ้า |
| 221 | slides/app8.json | 3 | fig | เส้นเฉลี่ยทับแนวขอบเลนบนถนนตรง |
| 222 | slides/app8.json | 4 | explain | เมื่อมุมกล้องเปลี่ยน ขอบถนนหลุดหน้ากาก |
| 223 | (tools/build_slides.py) | - | - | การบ้าน |
| 224 | (tools/build_slides.py) | - | - | เลือกเทคนิคตามโจทย์ |
| 225 | (tools/build_slides.py) | - | - | ข้อจำกัด |
| 226 | (tools/build_slides.py) | - | - | จบบท |
