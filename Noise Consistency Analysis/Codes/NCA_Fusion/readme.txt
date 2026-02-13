# requirements_noise.txt
numpy>=1.21.0
opencv-python>=4.5.0
scipy>=1.7.0

===========================
---------------------------
===========================
# README_NOISE_FOR_FUSION.md

## خوارزمية Noise Analysis للدمج

### الملفات المطلوبة:
1. `noise_analyzer_ready.py` - الكود الرئيسي
2. `requirements_noise.txt` - المتطلبات

###  الاستخدام السريع:

```python
from noise_analyzer_ready import NoiseAnalyzerForFusion

# 1. إنشاء المحلل
analyzer = NoiseAnalyzerForFusion(grid_size=(8, 8))

# 2. استخراج الميزات (الطريقة الموصى بها)
features_array, feature_names = analyzer.extract_for_fusion("path/to/image.jpg")

# 3. أو استخراج مفصل
img = cv2.imread("path/to/image.jpg")
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
features_dict, metadata = analyzer.analyze_image(img_gray)

===========================================================================================

 الميزات المستخرجة (16 ميزة):
rms_mean - متوسط RMS

rms_std - انحراف RMS

rms_median - وسيط RMS

rms_range - مدى RMS

rms_iqr - المدى الربيعي

rms_skewness - التواء RMS

rms_kurtosis - التفلطح

residual_mean - متوسط الـ Residual

residual_std - انحراف الـ Residual

residual_variance - تباين الـ Residual

residual_energy - طاقة الـ Residual

spatial_grad_x - التدرج الأفقي

spatial_grad_y - التدرج العمودي

spatial_grad_total - التدرج الكلي

noise_uniformity - انتظام الضوضاء

simplified_snr - نسبة إشارة/ضوء مبسطة

===========================================
 نصائح للدمج:
استخدم extract_for_fusion() للدمج السريع

الميزات متطابقة مع feature_names بالترتيب

جميع القيم float في نطاق معقول

معالجة الأخطاء مدمجة

 ملاحظات:
الصورة المدخلة: BGR أو Grayscale

الحجم: أي حجم (التقسيم تلقائي)

النوع: uint8 أو float32