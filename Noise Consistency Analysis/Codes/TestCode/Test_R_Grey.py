import cv2
import numpy as np
import matplotlib.pyplot as plt

img_path = "D:/Python Project/FID/Noise Consistency Analysis/Data/Real/R5.jpg"
img = cv2.imread(img_path, cv2.IMREAD_COLOR)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Gaussian blur
blurred = cv2.GaussianBlur(gray, (5,5), 0)

# Residual
residual = gray.astype('float32') - blurred.astype('float32')

# Normalize for display
res_norm = cv2.normalize(residual, None, 0, 255, cv2.NORM_MINMAX).astype('uint8')

plt.figure(figsize=(10,5))
plt.subplot(1,2,1); plt.title("Original Gray"); plt.imshow(gray, cmap='gray'); plt.axis('off')
plt.subplot(1,2,2); plt.title("Noise Residual"); plt.imshow(res_norm, cmap='gray'); plt.axis('off')
plt.show()
