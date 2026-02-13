import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
from skimage.restoration import denoise_wavelet

# ----- إعداد المجلد -----
input_folder = "D:/Python Project/FID/Noise Consistency Analysis/Data/Fake"       # مجلد الصور الأصلية
output_folder = "D:/Python Project/FID/Noise Consistency Analysis/residuals"  # مجلد لحفظ النتائج

patch_size = 32                 # حجم المربع لتحليل الضجيج
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# ----- دالة استخراج الضجيج -----
def extract_residual(img_gray):
    residual = img_gray - denoise_wavelet(
        img_gray,
        channel_axis=None,   # الصورة رمادية
        convert2ycbcr=False,
        method='BayesShrink',
        mode='soft'
    )
    # تطبيع بين 0 و1
    residual_norm = (residual - np.min(residual)) / (np.max(residual) - np.min(residual))
    return residual_norm

# ----- دالة تحليل المربعات -----
def analyze_patches(residual_map, patch_size):
    h, w = residual_map.shape
    num_patches_h = (h + patch_size - 1) // patch_size
    num_patches_w = (w + patch_size - 1) // patch_size
    patch_rms = np.zeros((num_patches_h, num_patches_w))
    
    for i in range(num_patches_h):
        for j in range(num_patches_w):
            start_i = i * patch_size
            end_i = min((i+1) * patch_size, h)
            start_j = j * patch_size
            end_j = min((j+1) * patch_size, w)
            
            patch = residual_map[start_i:end_i, start_j:end_j]
            if patch.size == 0:
                patch_rms[i, j] = 0
            else:
                patch_rms[i, j] = np.sqrt(np.mean(patch**2))
    
    return patch_rms

# ----- معالجة جميع الصور -----
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
        img_path = os.path.join(input_folder, filename)
        img = cv2.imread(img_path)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # استخراج الضجيج
        residual_map = extract_residual(img_gray)

        # حفظ خريطة الضجيج
        residual_img = (residual_map * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(output_folder, f"residual_{filename}"), residual_img)

        # تحليل المربعات
        patch_rms = analyze_patches(residual_map, patch_size)

        # عرض النتائج
        plt.figure(figsize=(12,6))
        plt.subplot(1,2,1)
        plt.title("الصورة الأصلية")
        plt.imshow(img_gray, cmap='gray')
        plt.axis('off')

        plt.subplot(1,2,2)
        plt.title(f"RMS لكل مربع {patch_size}x{patch_size}")
        plt.imshow(patch_rms, cmap='hot', interpolation='nearest')
        plt.colorbar(label='RMS')
        plt.axis('off')

        plt.show()
