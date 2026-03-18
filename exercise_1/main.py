import cv2
import numpy as np

# Renkli görüntüyü yükle (8-bit, 3 kanal: BGR)
src_8uc3_img = cv2.imread("images/lena.png", cv2.IMREAD_COLOR)

if src_8uc3_img is None:
    print("Görüntü yüklenemedi!")
    exit()

# Grayscale versiyonları için değişken tanımla
gray_8uc1_img = None
gray_32fc1_img = None

# Renkli görüntüyü grayscale'e çevir (8-bit, 0-255)
gray_8uc1_img = cv2.cvtColor(src_8uc3_img, cv2.COLOR_BGR2GRAY)

# 8-bit grayscale'i 32-bit float'a çevir (0.0 - 1.0 aralığına normalize et)
gray_32fc1_img = gray_8uc1_img.astype(np.float32) / 255.0

# Piksel koordinatları
x = 10
y = 15

# Piksel değerlerini oku
p1 = gray_8uc1_img[y, x]           # 8-bit grayscale piksel (0-255)
p2 = gray_32fc1_img[y, x]          # 32-bit float piksel (0.0-1.0)
p3 = src_8uc3_img[y, x]            # Renkli piksel (B, G, R)

# Piksel değerlerini yazdır
print(f"p1 = {p1}")
print(f"p2 = {p2:.6f}")
print(f"p3[0] = {p3[0]}, p3[1] = {p3[1]}, p3[2] = {p3[2]}")

# Bir pikseli siyah yap (değerini 0 yap)
gray_8uc1_img[y, x] = 0

# Dikdörtgen çiz (sol üst köşe: (65,84), sağ alt köşe: (75,94), renk: 50, dolu)
cv2.rectangle(gray_8uc1_img, (65, 84), (75, 94), color=50, thickness=-1)

# Gradient görüntü oluştur: 50 satır, 256 sütun, 8-bit grayscale
gradient_8uc1_img = np.zeros((50, 256), dtype=np.uint8)

for row in range(gradient_8uc1_img.shape[0]):       # her satır
    for col in range(gradient_8uc1_img.shape[1]):   # her sütun
        gradient_8uc1_img[row, col] = col           # sütun numarası = parlaklık değeri

# Görüntüleri ekranda göster
cv2.imshow("Gradient", gradient_8uc1_img)
cv2.imshow("Lena gray", gray_8uc1_img)
cv2.imshow("Lena gray 32f", gray_32fc1_img)

cv2.waitKey(0)  # herhangi bir tuşa basılana kadar bekle
cv2.destroyAllWindows()