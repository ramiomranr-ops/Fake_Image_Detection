import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
from skimage.restoration import denoise_wavelet

# ----- إعداد المجلدات -----
input_folder = "D:/Python Project/FID/Noise Consistency Analysis/Data/Fake"       # ضع هنا مسار مجلد الصور الأصلية
output_folder = "D:/Python Project/FID/Noise Consistency Analysis/ResidualsMap"   # مجلد لحفظ خرائط الضجيج (اختياري)

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# ----- دالة استخراج الضجيج -----
def extract_residual(img_gray):
    # تحويل الصورة إلى float بين 0 و1
    img_float = img_gray.astype(np.float32) / 255.0

    # إزالة التفاصيل باستخدام wavelet denoising
    denoised = denoise_wavelet(
        img_float,
        channel_axis=None,
        convert2ycbcr=False,
        method='BayesShrink',
        mode='soft'
    )

    # استخراج الضجيج
    residual = img_float - denoised

    # تطبيع الضجيج بين 0 و1
    residual_norm = (residual - np.min(residual)) / (np.max(residual) - np.min(residual))
    return residual_norm

# ----- معالجة جميع الصور في المجلد -----
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
        img_path = os.path.join(input_folder, filename)
        img = cv2.imread(img_path)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        residual_map = extract_residual(img_gray)

        # عرض الصورة الأصلية وخريطة الضجيج
        plt.figure(figsize=(10, 6))
        plt.subplot(1, 2, 1)
        plt.title("الصورة الأصلية")
        plt.imshow(img_gray, cmap='gray')
        plt.axis('off')

        plt.subplot(1, 2, 2)
        plt.title("خريطة الضجيج (Residual Map)")
        plt.imshow(residual_map, cmap='gray')
        plt.axis('off')

        plt.show()

        # حفظ خريطة الضجيج
        save_path = os.path.join(output_folder, f"ResidualsMap_{filename}")
        residual_img = (residual_map * 255 *5)
        residual_img = np.clip(residual_img, 0, 255).astype(np.uint8)
        cv2.imwrite(save_path, residual_img)
