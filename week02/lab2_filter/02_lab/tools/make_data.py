#!/usr/bin/env python3
"""สร้างภาพที่ถูกทำให้เสียด้วยค่าที่รู้ สำหรับ LAB 2 (ภาพต้นฉบับใน images/ คือเฉลย)

  python tools/make_data.py            # รันใน container ที่โฟลเดอร์ week02/lab2_filter/02_lab

เฉลยของทุกภาพที่ขึ้นต้นด้วย taj_ คือ images/Taj_Mahal.jpg
data/taj_noisy_a.png      Gaussian noise  sigma = 20
data/taj_noisy_b.png      salt-and-pepper 5% ของพิกเซล
data/taj_blur.png         Gaussian blur   sigma = 2
data/lisa_mixed.png       blur sigma 1.2 -> Gaussian noise sigma 15 -> salt-and-pepper 4%   (เฉลย: images/lisa.jpg)
data/taj_noisy_s10.png    Gaussian noise  sigma = 10            (ภาค B: ทดสอบระดับ noise ที่ต่างจากตอนฝึก)
data/taj_noisy_s40.png    Gaussian noise  sigma = 40
data/taj_noisy_corr.png   noise ที่พิกเซลติดกันสัมพันธ์กัน: Gaussian noise ที่ถูกเบลอด้วย sigma 1 แล้วปรับให้ std = 20
data/taj_blur_noise.png   Gaussian blur sigma 1 -> Gaussian noise sigma 5
data/taj_blur_s3.png      Gaussian blur   sigma = 3             (ภาค B: ประมาณความกว้างของ blur)
challenge/text_shaken.png motion blur แนวนอนยาว 9 พิกเซล -> Gaussian noise sigma 6 -> salt-and-pepper 3%   (เฉลย: images/thai_text1.jpg)

บันทึกเป็น PNG เพื่อไม่ให้การบีบอัดแบบ JPEG เปลี่ยนค่า noise
"""
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "..", "..", "..", "..", "images")
LAB = os.path.join(HERE, "..")


def gaussian_noise(img, sigma, rng):
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def salt_pepper(img, fraction, rng):
    out = img.copy()
    r = rng.random(img.shape[:2])
    out[r < fraction / 2] = 0                       # pepper: ทั้ง 3 ช่องสีเป็น 0
    out[r > 1 - fraction / 2] = 255                 # salt: ทั้ง 3 ช่องสีเป็น 255
    return out


def save(rel, img):
    os.makedirs(os.path.dirname(os.path.join(LAB, rel)), exist_ok=True)
    cv2.imwrite(os.path.join(LAB, rel), img)
    print("saved", rel, img.shape)


def main():
    rng = np.random.default_rng(2569)
    taj = cv2.imread(os.path.join(IMG, "Taj_Mahal.jpg"))
    save("data/taj_noisy_a.png", gaussian_noise(taj, 20, rng))
    save("data/taj_noisy_b.png", salt_pepper(taj, 0.05, rng))
    save("data/taj_blur.png", cv2.GaussianBlur(taj, (0, 0), 2))

    lisa = cv2.imread(os.path.join(IMG, "lisa.jpg"))
    mixed = cv2.GaussianBlur(lisa, (0, 0), 1.2)
    mixed = gaussian_noise(mixed, 15, rng)
    mixed = salt_pepper(mixed, 0.04, rng)
    save("data/lisa_mixed.png", mixed)

    # ---------- ภาพของภาค B: ใช้ตัวสุ่มแยก เพื่อไม่ให้ภาพ 4 ภาพข้างบนเปลี่ยน ----------
    save("data/taj_noisy_s10.png", gaussian_noise(taj, 10, np.random.default_rng(10)))
    save("data/taj_noisy_s40.png", gaussian_noise(taj, 40, np.random.default_rng(40)))
    corr = cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, taj.shape), (0, 0), 1.0)
    save("data/taj_noisy_corr.png", np.clip(taj + corr / corr.std() * 20, 0, 255).astype(np.uint8))
    save("data/taj_blur_noise.png", gaussian_noise(cv2.GaussianBlur(taj, (0, 0), 1.0), 5, np.random.default_rng(15)))
    save("data/taj_blur_s3.png", cv2.GaussianBlur(taj, (0, 0), 3))

    # ---------- โจทย์ท้าทาย: กล้องสั่นแนวนอน + noise + จุดขาวดำ ----------
    text = cv2.imread(os.path.join(IMG, "thai_text1.jpg"))
    rng = np.random.default_rng(1717)
    shaken = cv2.filter2D(text, -1, np.full((1, 9), 1 / 9), borderType=cv2.BORDER_REFLECT_101)
    shaken = gaussian_noise(shaken, 6, rng)
    save("challenge/text_shaken.png", salt_pepper(shaken, 0.03, rng))


if __name__ == "__main__":
    main()
