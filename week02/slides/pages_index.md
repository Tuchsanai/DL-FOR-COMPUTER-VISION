# ดัชนีหน้าในสไลด์ → ไฟล์โครงสไลด์ (รอบที่ 3)

| หน้า | ไฟล์ | ลำดับใน JSON | ชนิด | หัวข้อ |
|---|---|---|---|---|
| 1 | (tools/build_slides.py) | - | - | ปก |
| 2 | (tools/build_slides.py) | - | - | คำถามของบท |
| 3 | (tools/build_slides.py) | - | - | แผนของบท |
| 4 | (tools/build_slides.py) | - | - | เตรียมเครื่อง |
| 5 | (tools/build_slides.py) | - | - | หน้าคั่น ภาค A |
| 6 | slides/ch01.json | 0 | question | บทที่ 1 แสดงว่าภาพดิจิทัลคือตารางตัวเลขที่กล้องวัดและปัดค่าไว้ |
| 7 | slides/ch01.json | 1 | explain | ภาพดิจิทัลเกิดจากการสุ่มตำแหน่งแล้วปัดความสว่างเป็นระดับ |
| 8 | slides/ch01.json | 2 | equation | การปัดค่าเป็นระดับผิดพลาดได้ไม่เกินครึ่งหนึ่งของความกว้างขั้น |
| 9 | slides/ch01.json | 3 | explain | Demosaicing เติมอีกสองสีให้แต่ละพิกเซล |
| 10 | slides/ch01.json | 4 | explain | ภาพที่ดูเป็นขาวดำล้วนยังมีค่ากลางอยู่ตามขอบของวัตถุ |
| 11 | slides/ch01.json | 5 | explain | ภาพสีที่อ่านจากไฟล์เก็บสามค่าต่อพิกเซล |
| 12 | slides/ch01.json | 6 | equation | PSNR สูงแปลว่าใกล้ต้นฉบับ เพราะ MSE อยู่ในตัวส่วนของสูตร |
| 13 | slides/ch01.json | 7 | code | การลดเหลือ 4 บิตทำให้แต่ละช่องสีมี 16 ระดับ |
| 14 | slides/ch01.json | 8 | explain | ลด bit depth แล้ว PSNR ลดลงเร็ว และท้องฟ้าเกิดแถบสีเป็นขั้นก่อน |
| 15 | slides/ch01.json | 9 | explain | รายละเอียดที่หายไปจาก sampling กู้คืนด้วยการขยายกลับไม่ได้ |
| 16 | slides/ch01.json | 10 | equation | ขนาดข้อมูลดิบขึ้นกับจำนวนช่องและบิตต่อค่า |
| 17 | slides/ch01.json | 11 | explain | ใช้ img[x, y] จะได้พิกเซลผิดตำแหน่ง เพราะ NumPy เรียงแถวก่อน |
| 18 | slides/ch01.json | 12 | exercise | จำนวนพิกเซลและจำนวนบิตกำหนดขนาดข้อมูลภาพ |
| 19 | slides/ch02.json | 0 | question | บทที่ 2 แสดงวิธีอ่าน แสดง และบันทึกภาพโดยรู้ว่าข้อมูลเสียไปเท่าใด |
| 20 | slides/ch02.json | 1 | equation | คุณภาพ JPEG ต่ำทำให้ขั้น Q ใหญ่ การปัดเศษจึงทิ้งข้อมูลมากขึ้น |
| 21 | slides/ch02.json | 2 | equation | PSNR วัดความเสียหายจากการบีบอัด ยิ่ง MSE น้อย PSNR ยิ่งสูง |
| 22 | slides/ch02.json | 3 | explain | การแสดงภาพด้วย Matplotlib ต้องเรียงช่องสีเป็น RGB |
| 23 | slides/ch02.json | 4 | table | OpenCV ลดขนาดภาพสีได้ตั้งแต่ตอนอ่าน |
| 24 | slides/ch02.json | 5 | explain | OpenCV เข้ารหัสภาพ JPEG เป็นไบต์แล้วอ่านกลับได้ |
| 25 | slides/ch02.json | 6 | code | การเข้ารหัสในหน่วยความจำใช้วัดขนาด JPEG ได้ |
| 26 | slides/ch02.json | 7 | explain | JPEG คุณภาพ 100 ก็ยังสูญเสียข้อมูล |
| 27 | slides/ch02.json | 8 | equation | Alpha blending ผสมภาพหน้ากับพื้นหลังตามความทึบของพิกเซล |
| 28 | slides/ch02.json | 9 | explain | IMREAD_UNCHANGED อ่านภาพ PNG พร้อมช่อง alpha |
| 29 | slides/ch02.json | 10 | tiles | PNG เก็บสองระดับของ mask ได้ครบ |
| 30 | slides/ch02.json | 11 | exercise | คุณภาพ JPEG และวิธีอ่านมีผลต่อภาพที่ได้ |
| 31 | slides/ch03.json | 0 | question | บทที่ 3 แสดงวิธีแก้ค่าพิกเซลโดยไม่วนกลับและไม่แก้ต้นฉบับ |
| 32 | slides/ch03.json | 1 | explain | NumPy บวก uint8 แล้ววนกลับ แต่ OpenCV อิ่มตัวที่ 0 และ 255 |
| 33 | slides/ch03.json | 2 | equation | ความสว่าง contrast และการยืดช่วงค่าล้วนเป็นการแปลงเชิงเส้น |
| 34 | slides/ch03.json | 3 | explain | alpha ปรับ contrast ส่วน beta เลื่อนความสว่างของทั้งภาพ |
| 35 | slides/ch03.json | 4 | equation | Gamma ยกกำลังค่าพิกเซล จึงปรับส่วนมืดและส่วนสว่างไม่เท่ากัน |
| 36 | slides/ch03.json | 5 | code | OpenCV ตัดผลบวกและผลลบให้อยู่ในช่วง uint8 |
| 37 | slides/ch03.json | 6 | code | ตาราง gamma ยกค่าพิกเซลมืดเมื่อใช้เลขชี้กำลัง 0.5 |
| 38 | slides/ch03.json | 7 | explain | gamma น้อยกว่า 1 ยกส่วนมืดขึ้นโดยท้องฟ้าเปลี่ยนไม่มาก |
| 39 | slides/ch03.json | 8 | explain | normalize ยืดช่วงค่าให้เต็ม 0–255 แต่ไม่สร้างระดับความสว่างใหม่ |
| 40 | slides/ch03.json | 9 | explain | แก้ภาพที่ตัดมาแล้วต้นฉบับเปลี่ยนด้วย เพราะ slice เป็น view |
| 41 | slides/ch03.json | 10 | explain | น้ำหนักกำหนดสัดส่วนของแต่ละภาพที่นำมาผสม |
| 42 | slides/ch03.json | 11 | exercise | เราปรับภาพทั้งภาพหรือเฉพาะบริเวณได้ |
| 43 | (tools/build_slides.py) | - | - | หน้าคั่น ภาค B |
| 44 | slides/ch04.json | 0 | question | บทที่ 4 ตอบว่าควรเลือก color space ใดเพื่อแยกวัตถุตามสี |
| 45 | slides/ch04.json | 1 | equation | Luma ถ่วงน้ำหนักสีเขียวมากที่สุด และ YCrCb ใช้ Y เดียวกันนี้ |
| 46 | slides/ch04.json | 2 | explain | Rec. 601 แยกแดง เขียว น้ำเงินได้ แต่ค่าเฉลี่ยธรรมดาให้เทาเท่ากัน |
| 47 | slides/ch04.json | 3 | code | OpenCV ปัดค่า luma ตามสูตร Rec. 601 |
| 48 | slides/ch04.json | 4 | equation | HSV แยกชนิดของสีออกจากค่าความสว่าง |
| 49 | slides/ch04.json | 5 | explain | OpenCV เก็บ Hue เป็นองศาหารสอง และสีแดงอยู่ทั้งสองปลายของช่วง |
| 50 | slides/ch04.json | 6 | explain | ช่วง HSV ใช้สร้าง mask ที่เลือกพิกเซลของกล้วย |
| 51 | slides/ch04.json | 7 | code | ช่วงสีเหลืองใน HSV แยกกล้วยออกจากพื้นหลัง |
| 52 | slides/ch04.json | 8 | explain | Lab และ YCrCb แสดงสีแยกจากความสว่าง |
| 53 | slides/ch04.json | 9 | equation | IoU วัดความทับซ้อนของ mask กับภาพอ้างอิง |
| 54 | slides/ch04.json | 10 | explain | การเปิดช่วง V ช่วยให้ HSV แยกกล้วยเมื่อแสงลดลง |
| 55 | slides/ch04.json | 11 | explain | YCrCb แยกมือในภาพทดลองได้ตรงกว่า HSV |
| 56 | slides/ch04.json | 12 | explain | ช่วงสีแดงช่วงเดียวจับลูกโป่งได้บางส่วน ต้องรวมสองช่วงด้วย OR |
| 57 | slides/ch04.json | 13 | exercise | ช่วงค่าที่เหมาะสมขึ้นกับสีและแสงของวัตถุ |
| 58 | slides/ch05.json | 0 | question | บทที่ 5 แสดงว่า histogram บอกลักษณะของภาพและใช้ปรับ contrast ได้ |
| 59 | slides/ch05.json | 1 | equation | CDF สะสมจำนวนพิกเซลจาก histogram |
| 60 | slides/ch05.json | 2 | explain | รูปร่างของ histogram บอกได้ทันทีว่าภาพมืด สว่างจ้า หรือซีด |
| 61 | slides/ch05.json | 3 | explain | Histogram ใน mask แยกท้องฟ้าออกจากเงาได้ |
| 62 | slides/ch05.json | 4 | equation | Equalization ใช้ CDF เป็นฟังก์ชันแปลง จึงกระจายระดับที่แออัดออก |
| 63 | slides/ch05.json | 5 | explain | Equalization ทำให้ CDF เกือบเป็นเส้นตรง แต่ไม่สร้างระดับใหม่ |
| 64 | slides/ch05.json | 6 | explain | CLAHE ใช้ข้อมูลเฉพาะบริเวณเพื่อลดผลของเงา |
| 65 | slides/ch05.json | 7 | equation | clipLimit จำกัดความสูงของ bin จึงจำกัดความชันของฟังก์ชันแปลง |
| 66 | slides/ch05.json | 8 | explain | การปรับเฉพาะช่อง L ช่วยรักษาสีของภาพ |
| 67 | slides/ch05.json | 9 | code | CLAHE เพิ่ม contrast ผ่านช่องความสว่าง L |
| 68 | slides/ch05.json | 10 | explain | ใช้ค่าเริ่มต้น clipLimit 40 แล้วพื้นเรียบจะด่างและเห็นขอบ tile |
| 69 | slides/ch05.json | 11 | explain | Histogram H–S เปรียบเทียบการกระจายสีของภาพได้ |
| 70 | slides/ch05.json | 12 | exercise | Histogram ใช้เปรียบเทียบสีและปรับ contrast ได้ |
| 71 | slides/ch06.json | 0 | question | บทที่ 6 แสดงวิธีย่อขยาย หมุน และดึงภาพเอียงให้ตรงอย่างถูกวิธี |
| 72 | slides/ch06.json | 1 | equation | Bilinear ถ่วงน้ำหนัก 4 พิกเซลตามระยะจากตำแหน่งที่เป็นทศนิยม |
| 73 | slides/ch06.json | 2 | explain | การรักษาสัดส่วนขณะ resize ทำให้โดมคงรูป |
| 74 | slides/ch06.json | 3 | table | วิธี interpolation กำหนดรายละเอียดหลังย่อและขยาย |
| 75 | slides/ch06.json | 4 | explain | Nearest และ Area ทำให้เห็นบล็อกเมื่อขยายภาพ |
| 76 | slides/ch06.json | 5 | explain | Area ได้ PSNR สูงสุดเมื่อย่อ และ Cubic สูงสุดเมื่อขยาย |
| 77 | slides/ch06.json | 6 | equation | เมทริกซ์หมุนรักษาศูนย์กลางไว้ แต่กรอบภาพหลังหมุนต้องโตขึ้น |
| 78 | slides/ch06.json | 7 | code | กรอบที่ขยายตามมุมหมุนเก็บมุมภาพไว้ได้ |
| 79 | slides/ch06.json | 8 | explain | กรอบเดิมทำให้มุมภาพถูกตัดเมื่อหมุน 30 องศา |
| 80 | slides/ch06.json | 9 | equation | Affine มี 6 ค่าใช้จุด 3 คู่ ส่วน homography มี 8 ค่าใช้ 4 คู่ |
| 81 | slides/ch06.json | 10 | explain | Affine ใช้จุดสามคู่ในการเฉือนภาพ |
| 82 | slides/ch06.json | 11 | explain | Perspective จากสี่มุมทำให้ตารางบนกระดาษตั้งฉาก |
| 83 | slides/ch06.json | 12 | code | จุดสี่คู่ที่เรียงตรงกันทำให้ภาพใบงานตั้งฉาก |
| 84 | slides/ch06.json | 13 | exercise | การแปลงภาพทำให้วัดผลของขนาดและมุมได้ |
| 85 | slides/ch07.json | 0 | question | บทที่ 7 ตอบคำถามว่าจะแสดงผลลัพธ์ของโปรแกรมลงบนภาพอย่างไร |
| 86 | slides/ch07.json | 1 | explain | OpenCV วาดรูปทับพิกเซลของภาพที่รับเข้า |
| 87 | slides/ch07.json | 2 | explain | ครึ่งแกนทั้งสองกำหนดพื้นที่ของวงรี |
| 88 | slides/ch07.json | 3 | equation | LINE_8 ใช้พิกเซลน้อยกว่า LINE_4 และ LINE_AA ผสมสีที่ขอบเส้น |
| 89 | slides/ch07.json | 4 | explain | LINE_AA ให้ขอบไล่ระดับสำหรับคนดู ส่วน LINE_8 เหมาะกับ mask |
| 90 | slides/ch07.json | 5 | equation | org คือซ้ายล่างของเส้นฐาน กรอบข้อความจึงยื่นขึ้นและลงจากจุดนั้น |
| 91 | slides/ch07.json | 6 | explain | fontScale เดียวกันให้ความสูงต่างกันตามแบบอักษร |
| 92 | slides/ch07.json | 7 | explain | กรอบจาก getTextSize ตรงกับหางตัวอักษร แต่ขอบบนเผื่อที่ว่างไว้ |
| 93 | slides/ch07.json | 8 | code | กรอบป้ายพอดีกับขนาดข้อความที่วัดได้ |
| 94 | slides/ch07.json | 9 | explain | ป้ายสีเข้มใช้ตัวอักษรขาว ส่วนป้ายสีสว่างใช้ตัวอักษรดำ |
| 95 | slides/ch07.json | 10 | explain | Pillow วัดและวาดข้อความภาษาไทยได้ |
| 96 | slides/ch07.json | 11 | code | แบบอักษรไทยช่วยให้สระและวรรณยุกต์อยู่ถูกตำแหน่ง |
| 97 | slides/ch07.json | 12 | exercise | ขนาดข้อความและพื้นที่รูปวัดจากภาพที่วาดได้ |
| 98 | slides/ch08.json | 0 | question | บทที่ 8 ตอบคำถามว่าจะทำงานกับเฉพาะบางส่วนของภาพได้อย่างไร |
| 99 | slides/ch08.json | 1 | explain | Bitwise ของ mask ที่มีเพียง 0 และ 255 คือการดำเนินการของเซต |
| 100 | slides/ch08.json | 2 | equation | จำนวนพิกเซลของ mask เป็นไปตามหลักการเพิ่มเข้าตัดออก |
| 101 | slides/ch08.json | 3 | explain | bitwise_and คงค่าภาพตรงตำแหน่งที่ mask เลือก |
| 102 | slides/ch08.json | 4 | code | mask วงกลมกับ NOT ของมันแบ่งภาพเป็นสองส่วนที่รวมกันได้ทั้งภาพ |
| 103 | slides/ch08.json | 5 | equation | ค่า S และ V ช่วยแยกท้องฟ้าออกจากเมฆ |
| 104 | slides/ch08.json | 6 | code | การกลับ mask พื้นหลังช่วยเลือกตัวอาคาร |
| 105 | slides/ch08.json | 7 | explain | รวม mask ท้องฟ้ากับเมฆด้วย OR แล้วกลับด้านจึงได้ตัวอาคาร |
| 106 | slides/ch08.json | 8 | equation | วางโลโก้โดยเจาะรูในพื้นหลังแล้ว OR กับโลโก้บนพื้นดำ |
| 107 | slides/ch08.json | 9 | explain | วางโลโก้ด้วย mask ไม่มีขาวรั่ว ต่างจาก cv2.add ที่ได้กล่องขาว |
| 108 | slides/ch08.json | 10 | explain | เกณฑ์ T สูงทำให้ขอบเกือบขาวติดมากับโลโก้ |
| 109 | slides/ch08.json | 11 | exercise | ขอบเขตของวัตถุเปลี่ยนตามเกณฑ์ที่ใช้สร้าง mask |
| 110 | (tools/build_slides.py) | - | - | หน้าคั่น ภาค C |
| 111 | slides/ch09.json | 0 | question | บทที่ 9 ตอบคำถามว่าจะแยกวัตถุออกจากพื้นหลังเป็นภาพขาวดำอย่างไร |
| 112 | slides/ch09.json | 1 | equation | Threshold แบบ BINARY เทียบแต่ละพิกเซลกับ T แล้วให้ผลเพียงสองค่า |
| 113 | slides/ch09.json | 2 | explain | Threshold ทั้ง 5 แบบเป็นฟังก์ชันแปลงค่าที่เปลี่ยนพฤติกรรมที่ T |
| 114 | slides/ch09.json | 3 | equation | Otsu เลือก T ที่ทำให้ความแปรปรวนระหว่างสองกลุ่มสูงสุด |
| 115 | slides/ch09.json | 4 | equation | การลดความแปรปรวนภายในกลุ่มให้เกณฑ์ Otsu เดียวกัน |
| 116 | slides/ch09.json | 5 | explain | เกณฑ์เดียวกันให้ภาพต่างกันตามชนิด threshold |
| 117 | slides/ch09.json | 6 | explain | Otsu แยกหัวข้อสีขาวออกจากแถบข้อความได้ |
| 118 | slides/ch09.json | 7 | explain | ภาพที่มีเงาไม่มีค่า T เดียวที่ถูกต้องสำหรับทั้งหน้า |
| 119 | slides/ch09.json | 8 | equation | Adaptive threshold คำนวณเกณฑ์ใหม่จากเพื่อนบ้านของทุกพิกเซล |
| 120 | slides/ch09.json | 9 | code | หน้าต่างเฉพาะบริเวณช่วยแยกข้อความในเงา |
| 121 | slides/ch09.json | 10 | explain | หน้าต่างและค่า C เปลี่ยนความหนาของตัวอักษร |
| 122 | slides/ch09.json | 11 | explain | การใช้เกณฑ์เดียวทำให้เงาถูกนับเป็นหมึก |
| 123 | slides/ch09.json | 12 | exercise | เกณฑ์แบ่งภาพขึ้นกับบริเวณและวิธีคำนวณ |
| 124 | slides/ch10.json | 0 | question | บทที่ 10 ตอบคำถามว่าฟิลเตอร์คำนวณจากพิกเซลรอบข้างอย่างไร |
| 125 | slides/ch10.json | 1 | equation | Convolution คูณ kernel กับพิกเซลใต้หน้าต่างแล้วบวกเป็นค่าใหม่ |
| 126 | slides/ch10.json | 2 | explain | Mean 3×3 ที่เลื่อนผ่านขอบลำต้นให้ค่าลดทีละขั้น ภาพจึงเบลอ |
| 127 | slides/ch10.json | 3 | equation | Gaussian ถ่วงตามระยะ ส่วน bilateral คำนึงถึงขอบ |
| 128 | slides/ch10.json | 4 | table | Kernel ที่ผลรวมเป็นศูนย์ตอบสนองเมื่อค่าพิกเซลเปลี่ยน |
| 129 | slides/ch10.json | 5 | equation | Sharpen เพิ่มรายละเอียดด้วยน้ำหนักตรงกลาง |
| 130 | slides/ch10.json | 6 | equation | Emboss เพิ่มเงาตามแนวทแยงให้ภาพดูนูน |
| 131 | slides/ch10.json | 7 | equation | Unsharp mask เพิ่มความคมด้วยการบวกรายละเอียดกลับ |
| 132 | slides/ch10.json | 8 | explain | ตัวกรองหาขอบตอบสนองต่อลายบนโดมต่างกัน |
| 133 | slides/ch10.json | 9 | explain | การเบลอลดรายละเอียด ส่วนการทำให้คมเพิ่มรายละเอียด |
| 134 | slides/ch10.json | 10 | explain | Median เลือกค่ากลาง ค่าผิดปกติจึงไม่ดึงผลลัพธ์ไปด้วย |
| 135 | slides/ch10.json | 11 | equation | PSNR วัดว่าภาพที่กู้คืนใกล้ต้นฉบับเพียงใด ยิ่งสูงยิ่งดี |
| 136 | slides/ch10.json | 12 | code | PSNR ใช้เปรียบเทียบฟิลเตอร์ทั้งสี่บนภาพเดียวกัน |
| 137 | slides/ch10.json | 13 | fig | ชนิดของสัญญาณรบกวนเป็นตัวกำหนดว่าฟิลเตอร์ใดดีที่สุด |
| 138 | slides/ch10.json | 14 | explain | เลือกฟิลเตอร์ตามชนิดสัญญาณรบกวน และใช้ kernel เล็กที่สุดที่พอ |
| 139 | slides/ch10.json | 15 | explain | ใช้ Gaussian หรือ bilateral กับ salt-and-pepper แล้วยังเหลือจุด |
| 140 | slides/ch10.json | 16 | exercise | การปรับขนาดและน้ำหนักเปลี่ยนผลการกรอง |
| 141 | slides/ch11.json | 0 | question | บทที่ 11 ตอบคำถามว่าจะหาตำแหน่งขอบของวัตถุในภาพได้อย่างไร |
| 142 | slides/ch11.json | 1 | equation | ขอบคือจุดที่อนุพันธ์มีขนาดใหญ่ และ gradient ชี้ตั้งฉากกับขอบ |
| 143 | slides/ch11.json | 2 | equation | Sobel หาอนุพันธ์ตามแกนและเบลอในอีกแกน |
| 144 | slides/ch11.json | 3 | equation | Laplacian รวมอนุพันธ์อันดับสองจากทั้งสองแกน |
| 145 | slides/ch11.json | 4 | explain | Sobel แยกขอบแนวตั้งไว้ใน Gx และขอบแนวนอนไว้ใน Gy |
| 146 | slides/ch11.json | 5 | explain | การเบลอก่อน Laplacian ทำให้เห็นขอบอาคารชัดขึ้น |
| 147 | slides/ch11.json | 6 | explain | Canny เปลี่ยนค่า gradient เป็นเส้นขอบบาง 1 พิกเซลด้วย 4 ขั้น |
| 148 | slides/ch11.json | 7 | code | Sobel สองแกนให้ทั้งขนาดและทิศของ gradient |
| 149 | slides/ch11.json | 8 | code | การเบลอก่อน Canny ช่วยลดขอบจากสัญญาณรบกวน |
| 150 | slides/ch11.json | 9 | explain | ลด low ทำให้เส้นขอบต่อยาวขึ้น เพิ่ม high ทำให้กลุ่มขอบหายทั้งกลุ่ม |
| 151 | slides/ch11.json | 10 | explain | ลืมเบลอก่อน Canny ภาพที่มีสัญญาณรบกวนจะได้ขอบปลอมเต็มภาพ |
| 152 | slides/ch11.json | 11 | exercise | ขนาด Sobel และการเบลอเปลี่ยนขอบที่ตรวจพบ |
| 153 | slides/ch12.json | 0 | question | บทที่ 12 ตอบคำถามว่าจะทำความสะอาด mask ที่มีจุดรบกวนและรูอย่างไร |
| 154 | slides/ch12.json | 1 | table | รูปร่างของ SE กำหนดตำแหน่งที่นำมาคำนวณ |
| 155 | slides/ch12.json | 2 | equation | Erosion คือค่าต่ำสุดใต้ SE ส่วน dilation คือค่าสูงสุด |
| 156 | slides/ch12.json | 3 | explain | Erosion ทำให้วัตถุสีขาวบางลง ส่วน dilation ทำให้หนาขึ้น |
| 157 | slides/ch12.json | 4 | explain | Dilation ขยายเส้นตามขนาดและรูปร่างของ SE |
| 158 | slides/ch12.json | 5 | equation | Opening ลบจุดขาว ส่วน closing อุดรูดำ |
| 159 | slides/ch12.json | 6 | equation | IoU วัดว่าผลกับ mask อ้างอิงทับซ้อนกันเท่าใด |
| 160 | slides/ch12.json | 7 | explain | Opening ลบจุดขาว ส่วน closing อุดรูดำในวัตถุ |
| 161 | slides/ch12.json | 8 | code | Opening และ closing ทำความสะอาด mask สีแดง |
| 162 | slides/ch12.json | 9 | explain | SE ต้องใหญ่กว่าก้อนรบกวนและรู จึงลบและอุดได้หมด |
| 163 | slides/ch12.json | 10 | explain | ลำดับของ open และ close ต้องเริ่มจากปัญหาที่รุนแรงกว่า |
| 164 | slides/ch12.json | 11 | explain | การตั้งสีวัตถุและ SE ผิดทำให้เส้นเปลี่ยน |
| 165 | slides/ch12.json | 12 | equation | Top-hat ดึงรายละเอียดสว่าง ส่วน black-hat ดึงส่วนมืด |
| 166 | slides/ch12.json | 13 | exercise | รูปทรงและขนาดของ SE เปลี่ยนผลการกรอง |
| 167 | slides/ch13.json | 0 | question | บทที่ 13 เปลี่ยน mask ให้เป็นวัตถุที่นับ วัด และจำแนกรูปทรงได้ |
| 168 | slides/ch13.json | 1 | explain | findContours เห็นเฉพาะวัตถุสีขาว จึงต้องเลือก threshold ให้ถูก |
| 169 | slides/ch13.json | 2 | explain | Hierarchy บอกว่าขอบใดเป็นรู จึงเลือกนับเฉพาะขอบนอกได้ |
| 170 | slides/ch13.json | 3 | equation | พื้นที่และจุดศูนย์กลางคำนวณจากจุดของ contour ได้โดยตรง |
| 171 | slides/ch13.json | 4 | equation | Circularity ของวงกลมเท่ากับ 1 ส่วนจัตุรัสและสามเหลี่ยมได้น้อยกว่า |
| 172 | slides/ch13.json | 5 | explain | Douglas–Peucker ทิ้งจุดที่ห่างจากเส้นไม่เกิน ε จึงเหลือเฉพาะมุม |
| 173 | slides/ch13.json | 6 | code | การกลับสีช่วยให้ตรวจขอบนอกของรูปทั้งสี่ |
| 174 | slides/ch13.json | 7 | code | จำนวนมุมและ circularity ใช้จำแนกรูปทรงได้ |
| 175 | slides/ch13.json | 8 | explain | ที่ ε = 2% จำแนกได้ครบทั้ง 4 ชิ้น แต่วงกลมต้องอาศัย circularity |
| 176 | slides/ch13.json | 9 | explain | ช่องระหว่างนิ้วเป็น convexity defect ที่ลึก จึงใช้นับนิ้วได้ |
| 177 | slides/ch13.json | 10 | equation | Connected components คืนสถิติแยกตามป้าย |
| 178 | slides/ch13.json | 11 | explain | Connected components นับวัตถุได้ แต่ผลขึ้นกับ connectivity |
| 179 | slides/ch13.json | 12 | versus | วัตถุสีดำบนพื้นขาวได้ contour เดียวเท่าทั้งภาพ ต้องกลับสีก่อน |
| 180 | slides/ch13.json | 13 | exercise | เกณฑ์คัดเลือกเปลี่ยนชนิดและจำนวนวัตถุ |
| 181 | (tools/build_slides.py) | - | - | หน้าคั่น ภาค D |
| 182 | slides/ch14.json | 0 | question | บทที่ 14 รวมจุดขอบที่กระจัดกระจายให้เป็นเส้นตรงและวงกลมด้วยการโหวต |
| 183 | slides/ch14.json | 1 | equation | เส้นตรงมี 2 พารามิเตอร์ วงกลมมี 3 และจุดขอบโหวตหาค่าเหล่านั้น |
| 184 | slides/ch14.json | 2 | explain | จุดบนเส้นตรงเดียวกันโหวตให้ช่อง (θ, ρ) เดียวกัน จึงเกิดยอดในตาราง |
| 185 | slides/ch14.json | 3 | explain | HoughLines คืนเส้นอนันต์ และ threshold ควบคุมจำนวนเส้นที่ได้ |
| 186 | slides/ch14.json | 4 | explain | HoughLinesP คืนท่อนเส้นที่มีจุดปลาย จึงตรงกับโครงบ้านจริง |
| 187 | slides/ch14.json | 5 | code | ภาพขอบจาก Canny ใช้หาเส้นและท่อนเส้นได้ |
| 188 | slides/ch14.json | 6 | table | Hough Gradient หาศูนย์กลางก่อนเลือกรัศมี |
| 189 | slides/ch14.json | 7 | code | HoughCircles ใช้ภาพเทาที่เบลอแล้วเพื่อหาวงกลม |
| 190 | slides/ch14.json | 8 | explain | เมื่อเกณฑ์โหวตสูงขึ้น HoughCircles พบลูกน้อยลง |
| 191 | slides/ch14.json | 9 | explain | param2 คือคะแนนขั้นต่ำของศูนย์กลาง ค่าสูงเกินไปทำให้พลาดลูกสีแดง |
| 192 | slides/ch14.json | 10 | fig | HoughCircles พลาดเมื่อรับภาพ Canny หรือตั้งระยะกับรัศมีผิด |
| 193 | slides/ch14.json | 11 | exercise | เกณฑ์โหวตและขนาดกำหนดว่าเส้นและวงใดผ่าน |
| 194 | slides/ch15.json | 0 | question | บทที่ 15 แยกวัตถุที่ชิดกันและพื้นหลังที่ซับซ้อนด้วยเทคนิคขั้นสูง |
| 195 | slides/ch15.json | 1 | equation | Distance transform มียอดที่ศูนย์กลางวัตถุ จึงใช้หาแกนเหรียญได้ |
| 196 | slides/ch15.json | 2 | explain | Marker ของ watershed มาจากแกนกลางเหรียญที่ตัดด้วยระยะถึงพื้นหลัง |
| 197 | slides/ch15.json | 3 | code | การปิดแล้วเปิด mask เก็บบริเวณเหรียญให้ต่อเนื่อง |
| 198 | slides/ch15.json | 4 | code | ติดป้ายแกนกลางทีละเกาะ แล้วให้ watershed ท่วมจากป้ายเหล่านั้น |
| 199 | slides/ch15.json | 5 | fig | Watershed แยกเหรียญที่ชิดกันได้ครบ ส่วน contour นับรวมเป็นกลุ่ม |
| 200 | slides/ch15.json | 6 | explain | GrabCut เรียนสีสองฝั่งแล้วตัดกราฟซ้ำตามจำนวนรอบ |
| 201 | slides/ch15.json | 7 | tiles | ป้ายพื้นหน้าและพื้นหลังช่วยตัดเมฆออกจากชุดขาว |
| 202 | slides/ch15.json | 8 | equation | K-Means หาสีตัวแทน K สีที่ทำให้ผลรวมระยะกำลังสองต่ำที่สุด |
| 203 | slides/ch15.json | 9 | code | K-Means ใช้สีศูนย์กลางกลุ่มแทนแต่ละพิกเซล |
| 204 | slides/ch15.json | 10 | explain | K-Means แทนพิกเซลด้วยสีตัวแทน K สี และ K มากขึ้นให้ PSNR สูงขึ้น |
| 205 | slides/ch15.json | 11 | explain | ตัดแกนที่ 0.70 หรือข้าม MORPH_CLOSE ทำให้นับเหรียญผิด |
| 206 | slides/ch15.json | 12 | exercise | พารามิเตอร์เปลี่ยนขอบเขตวัตถุและสีที่แบ่งได้ |
| 207 | slides/ch16.json | 0 | question | บทที่ 16 หาจุดอ้างอิงที่จับคู่ข้ามภาพได้แม้ภาพหมุน ย่อ หรือบิด |
| 208 | slides/ch16.json | 1 | equation | จุดเป็นมุมเมื่อค่าลักษณะเฉพาะทั้งสองของ M มีค่ามาก |
| 209 | slides/ch16.json | 2 | explain | มุมมีความเข้มเปลี่ยนทุกทิศ จึงเป็นจุดอ้างอิงที่หาซ้ำได้ |
| 210 | slides/ch16.json | 3 | explain | ORB ให้ตำแหน่ง ทิศทาง และ descriptor จึงหาจุดเดิมได้แม้ภาพหมุน |
| 211 | slides/ch16.json | 4 | equation | Ratio test คัดเฉพาะคู่ที่เด่นกว่าอันดับสอง |
| 212 | slides/ch16.json | 5 | equation | RANSAC หา Homography จากคู่จุดที่สอดคล้องกัน |
| 213 | slides/ch16.json | 6 | code | ORB สร้าง descriptor ของภาพเดิมและภาพบิด |
| 214 | slides/ch16.json | 7 | code | คู่ที่ผ่าน ratio test ใช้ประมาณ Homography ได้ |
| 215 | slides/ch16.json | 8 | explain | Ratio test เก็บเฉพาะคู่ที่ชนะอันดับสองชัดเจน จึงตัดคู่ผิดออกได้ |
| 216 | slides/ch16.json | 9 | explain | RANSAC ประมาณ homography จาก inlier จึงดึงภาพกลับได้แม่นยำ |
| 217 | slides/ch16.json | 10 | equation | การเลื่อนต้นแบบให้แผนที่คะแนนทั่วภาพ |
| 218 | slides/ch16.json | 11 | explain | Template matching ไวต่อขนาดและมุมของวัตถุ |
| 219 | slides/ch16.json | 12 | exercise | มุมหมุนและเกณฑ์คัดกรองเปลี่ยนผลการจับคู่ |
| 220 | slides/ch17.json | 0 | question | บทที่ 17 ต่อยอดจากภาพนิ่งสู่การหาวัตถุเคลื่อนที่ในวิดีโอทีละเฟรม |
| 221 | slides/ch17.json | 1 | explain | วิดีโอคือลำดับเฟรมที่เล่นด้วยอัตราคงที่ และอ่านได้ทีละเฟรม |
| 222 | slides/ch17.json | 2 | equation | พิกเซลที่ต่างจากเฟรมก่อนเกิน τ ถูกจัดเป็นพิกเซลเคลื่อนที่ |
| 223 | slides/ch17.json | 3 | equation | MOG2 จับคู่พิกเซลกับ Gaussian ของพื้นหลัง แล้วปรับตามอัตรา α |
| 224 | slides/ch17.json | 4 | code | VideoCapture อ่านวิดีโอทดสอบกลับมาทีละเฟรม |
| 225 | slides/ch17.json | 5 | code | MOG2 แยกเงาได้ด้วยค่าป้ายของแต่ละพิกเซล |
| 226 | slides/ch17.json | 6 | equation | IoU วัดความตรงกันของ mask กับพื้นที่จริง |
| 227 | slides/ch17.json | 7 | explain | absdiff เห็นเพียงขอบของวัตถุ ส่วน MOG2 ได้ตัววัตถุเต็มรูป |
| 228 | slides/ch17.json | 8 | explain | Connected components บน mask ของ MOG2 ตีกรอบวัตถุได้ทั้งสองชิ้น |
| 229 | slides/ch17.json | 9 | explain | MOG2 ปรับตัวเมื่อแสงเปลี่ยน ขณะที่ภาพอ้างอิงคงที่ผิดทั้งภาพ |
| 230 | slides/ch17.json | 10 | fig | ผลต่างเฟรมจับการเปลี่ยนของพื้นหลังต่างฉากด้วย |
| 231 | slides/ch17.json | 11 | versus | การคัดเฉพาะค่า 255 แยกเงาออกจากวัตถุ |
| 232 | slides/ch17.json | 12 | exercise | การเทียบหลายเฟรมช่วยประเมินผลและเก็บวิดีโอ |
| 233 | (tools/build_slides.py) | - | - | หน้าคั่น ภาค E |
| 234 | slides/app1.json | 0 | explain | ช่วงสีใน HSV ใช้แยกลูกโป่งจากผนังได้ |
| 235 | slides/app1.json | 1 | explain | ค่า S และ V ช่วยแยกลูกโป่งฟ้าจากผนัง |
| 236 | slides/app1.json | 2 | equation | สัดส่วนทับซ้อนช่วยหา contour ของลูกโป่งฟ้า |
| 237 | slides/app1.json | 3 | explain | Morphology รวม mask แดง ส่วนช่วงฟ้ากว้างติดผนัง |
| 238 | slides/app1.json | 4 | fig | ผลการนับครอบคลุมลูกโป่งทั้งห้ากลุ่มสี |
| 239 | slides/app1.json | 5 | explain | แสงและการซ้อนทับทำให้ mask ลูกโป่งคลาดเคลื่อน |
| 240 | slides/app2.json | 0 | explain | กรอบกระดาษสี่มุมใช้ดึงภาพให้หน้าตรงได้ |
| 241 | slides/app2.json | 1 | equation | ผลรวมและผลต่างพิกัดช่วยจัดลำดับมุม |
| 242 | slides/app2.json | 2 | equation | ด้านที่ยาวกว่ากำหนดขนาดภาพหน้าตรง |
| 243 | slides/app2.json | 3 | explain | เกณฑ์พื้นที่ช่วยแยกกรอบใบงานจากเส้นตาราง |
| 244 | slides/app2.json | 4 | fig | Adaptive Threshold รักษาเส้นดินสอหลังปรับมุม |
| 245 | slides/app2.json | 5 | explain | ขอบหนังสือที่หลุดเฟรมทำให้หากรอบสี่มุมไม่ได้ |
| 246 | slides/app3.json | 0 | explain | เกณฑ์ความสว่างสูงช่วยแยกข้อความสีขาว |
| 247 | slides/app3.json | 1 | explain | การกรองชิ้นส่วนช่วยรักษาสระและวรรณยุกต์ |
| 248 | slides/app3.json | 2 | fig | การกลับสีให้ผลเป็นข้อความดำบนพื้นขาว |
| 249 | slides/app3.json | 3 | explain | เกณฑ์คงที่เลือกข้อความพลาดเมื่อแสงเปลี่ยน |
| 250 | slides/app4.json | 0 | explain | การหด mask จำกัดการตรวจให้ห่างจากขอบไข่ |
| 251 | slides/app4.json | 1 | equation | ครึ่งเส้นรอบรูปใช้ประมาณความยาวรอยร้าวบาง |
| 252 | slides/app4.json | 2 | explain | การหด mask ช่วยตัดขอบไข่ที่ดูคล้ายรอยร้าว |
| 253 | slides/app4.json | 3 | fig | ขอบที่ตรวจพบทับแนวรอยร้าวบนเปลือกไข่ |
| 254 | slides/app4.json | 4 | explain | สัญญาณรบกวนทำให้ mask ไข่ล้ำสู่พื้นหลัง |
| 255 | slides/app5.json | 0 | explain | การตัดภาพเฉพาะกระดานกันตัวปล่อยออกจากการนับ |
| 256 | slides/app5.json | 1 | equation | วงกลมหนึ่งหน่วยทำให้ Hue สองปลายอยู่ใกล้กัน |
| 257 | slides/app5.json | 2 | fig | K-Means แยกจุดบนวงกลม Hue ได้หกกลุ่ม |
| 258 | slides/app5.json | 3 | fig | การนับแยกสีได้ลูกบอลครบทั้งกระดาน |
| 259 | slides/app5.json | 4 | equation | ศูนย์กลางที่อยู่ใกล้กันถือเป็นลูกบอลลูกเดิม |
| 260 | slides/app5.json | 5 | explain | แสงน้อยลดจำนวนวง และค่า K เปลี่ยนการแยกสี |
| 261 | slides/app6.json | 0 | explain | YCrCb เก็บผิวในเงาบนภาพถ่ายมือได้ครบกว่า HSV |
| 262 | slides/app6.json | 1 | explain | จุดเว้าดิบรวมรอยหยักที่ขอบมือ |
| 263 | slides/app6.json | 2 | equation | กฎของโคไซน์ใช้คัดจุดเว้าที่เป็นมุมแหลม |
| 264 | slides/app6.json | 3 | fig | ร่องนิ้วที่ผ่านเกณฑ์ช่วยให้นับนิ้วได้ครบ |
| 265 | slides/app6.json | 4 | explain | มือที่แตะกันทำให้ร่องนิ้วกลายเป็นรูปิด |
| 266 | slides/app7.json | 0 | explain | การจำกัดตำแหน่งช่วยแยกสนามจากต้นไม้ |
| 267 | slides/app7.json | 1 | fig | สีขาวและสีน้ำเงินช่วยคัดวงกลมลวง |
| 268 | slides/app7.json | 2 | explain | ผลตรวจจับพบลูกฟุตบอลและเสื้อขาวครบ |
| 269 | slides/app7.json | 3 | explain | สีผิวแขนและพุ่มไม้รบกวนการนับเสื้อ |
| 270 | slides/app8.json | 0 | explain | หน้ากากสี่เหลี่ยมคางหมูช่วยตัดขอบนอกถนน |
| 271 | slides/app8.json | 1 | equation | ความชันแยกกลุ่มท่อนเส้นก่อนเฉลี่ยแนวเลน |
| 272 | slides/app8.json | 2 | fig | หน้ากากลดท่อนเส้นจากขอบฟ้าและหญ้า |
| 273 | slides/app8.json | 3 | fig | เส้นเฉลี่ยทับแนวขอบเลนบนถนนตรง |
| 274 | slides/app8.json | 4 | explain | เมื่อมุมกล้องเปลี่ยน ขอบถนนหลุดหน้ากาก |
| 275 | (tools/build_slides.py) | - | - | การบ้าน |
| 276 | (tools/build_slides.py) | - | - | เลือกเทคนิคตามโจทย์ |
| 277 | (tools/build_slides.py) | - | - | ข้อจำกัด |
| 278 | (tools/build_slides.py) | - | - | จบบท |
