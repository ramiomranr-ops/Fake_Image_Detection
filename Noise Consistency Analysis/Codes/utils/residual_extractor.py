import cv2
import numpy as np
import pywt
from scipy import ndimage, signal

def extract_residual_improved(img_gray, method='combined', wavelet_level=2):
    """
    استخراج محسن لخريطة الضجيج باستخدام طرق متعددة
    """
    
    # تأكد أن الصورة float32
    if img_gray.dtype != np.float32:
        img = img_gray.astype(np.float32)
    else:
        img = img_gray.copy()
    
    # Normalize الصورة بين 0 و 1
    img_normalized = (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-8)
    
    # تعريف المتغيرات مسبقاً لتجنب UnboundLocalError
    residual_wiener = None
    residual_wavelet = None
    residual_guided = None
    
    # WiENer Filter - دائمًا نحتاجه للطرق الأخرى
    def wiener_filter_multi_scale(image, levels=3):
        """Wiener filter متعدد المستويات"""
        filtered = image.copy()
        kernel_sizes = [5, 9, 13]
        
        for i in range(levels):
            noise_var = np.var(image - cv2.GaussianBlur(image, (3, 3), 0))
            signal_var = np.var(image)
            
            if signal_var > noise_var:
                noise_ratio = noise_var / signal_var
            else:
                noise_ratio = 0.01
            
            kernel_size = kernel_sizes[i % len(kernel_sizes)]
            blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
            
            wiener_result = np.where(signal_var > 0,
                                     signal_var / (signal_var + noise_ratio) * image + 
                                     noise_ratio / (signal_var + noise_ratio) * blurred,
                                     image)
            
            filtered = 0.7 * filtered + 0.3 * wiener_result
        
        return filtered
    
    # دائمًا نحسب Wiener (مفيد لمعظم الطرق)
    smooth_wiener = wiener_filter_multi_scale(img_normalized)
    residual_wiener = img_normalized - smooth_wiener
    
    if method == 'wavelet' or method == 'combined':
        # Wavelet Decomposition
        def wavelet_residual(image, level=wavelet_level):
            coeffs = pywt.wavedec2(image, 'db4', level=level)
            
            coeffs_filtered = list(coeffs)
            for i in range(len(coeffs_filtered)):
                if i > 0:
                    coeffs_filtered[i] = tuple(c * 2.0 for c in coeffs_filtered[i])
                else:
                    coeffs_filtered[i] = coeffs_filtered[i] * 0.1
            
            residual_wavelet = pywt.waverec2(coeffs_filtered, 'db4')
            residual_wavelet = residual_wavelet[:image.shape[0], :image.shape[1]]
            
            return residual_wavelet
        
        try:
            residual_wavelet = wavelet_residual(img_normalized)
        except:
            # إذا فشل Wavelet، استخدم Wiener بدلاً منه
            print("⚠️ Wavelet failed, using Wiener instead")
            residual_wavelet = residual_wiener
    
    if method == 'guided' or method == 'combined':
        # Guided Filter
        def guided_filter_residual(image, radius=8, epsilon=0.01):
            mean_I = cv2.boxFilter(image, cv2.CV_32F, (radius, radius))
            mean_II = cv2.boxFilter(image * image, cv2.CV_32F, (radius, radius))
            var_I = mean_II - mean_I * mean_I
            
            a = var_I / (var_I + epsilon)
            b = mean_I - a * mean_I
            
            mean_a = cv2.boxFilter(a, cv2.CV_32F, (radius, radius))
            mean_b = cv2.boxFilter(b, cv2.CV_32F, (radius, radius))
            
            q = mean_a * image + mean_b
            return image - q
        
        try:
            residual_guided = guided_filter_residual(img_normalized)
        except:
            print("⚠️ Guided filter failed, using Wiener instead")
            residual_guided = residual_wiener
    
    if method == 'bm3d':
        try:
            import bm3d
            sigma_est = np.std(img_normalized - cv2.GaussianBlur(img_normalized, (5, 5), 0))
            denoised_bm3d = bm3d.bm3d(img_normalized, sigma_psd=sigma_est, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING)
            residual_bm3d = img_normalized - denoised_bm3d
            return residual_bm3d
        except ImportError:
            print("⚠️ BM3D غير مثبت. استخدام Wiener filter بدلاً منه")
            return residual_wiener
    
    if method == 'combined':
        # مزيج من الطرق المختلفة
        if residual_wavelet is None:
            residual_wavelet = residual_wiener
        if residual_guided is None:
            residual_guided = residual_wiener
        
        # تحليل خصائص الصورة لتعيين الأوزان
        edge_intensity = np.mean(cv2.Canny((img_normalized*255).astype(np.uint8), 50, 150)) / 255
        
        if edge_intensity > 0.1:
            weights = {'wavelet': 0.5, 'wiener': 0.3, 'guided': 0.2}
        else:
            weights = {'wiener': 0.5, 'wavelet': 0.3, 'guided': 0.2}
        
        residual_combined = (
            weights.get('wavelet', 0) * residual_wavelet +
            weights.get('wiener', 0) * residual_wiener +
            weights.get('guided', 0) * residual_guided
        )
        
        residual_combined = (residual_combined - np.mean(residual_combined)) / (np.std(residual_combined) + 1e-8)
        return residual_combined
    
    elif method == 'wavelet':
        return residual_wavelet if residual_wavelet is not None else residual_wiener
    elif method == 'guided':
        return residual_guided if residual_guided is not None else residual_wiener
    else:  # 'wiener' أو أي قيمة أخرى
        return residual_wiener

def extract_residual_adaptive(img_gray):
    """
    استخراج ضجيج تكيفي يختار الطريقة الأمثل بناءً على خصائص الصورة
    """
    # تحليل خصائص الصورة
    img_uint8 = cv2.normalize(img_gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    edge_intensity = np.mean(cv2.Canny(img_uint8, 50, 150)) / 255
    contrast = np.std(img_gray) / (np.mean(img_gray) + 1e-8)
    
    # اختيار الطريقة بناءً على الخصائص
    if edge_intensity < 0.05 and contrast < 0.1:
        return extract_residual_improved(img_gray, method='guided')
    elif edge_intensity > 0.15:
        return extract_residual_improved(img_gray, method='wavelet')
    elif contrast > 0.2:
        return extract_residual_improved(img_gray, method='combined')
    else:
        return extract_residual_improved(img_gray, method='wiener')

def extract_residual(img_gray, method='auto', **kwargs):
    """
    الدالة الرئيسية للتوافق مع الكود القديم
    """
    # التحقق من المدخلات
    if img_gray is None or img_gray.size == 0:
        raise ValueError("الصورة فارغة أو غير صالحة")
    
    if len(img_gray.shape) != 2:
        raise ValueError("الصورة يجب أن تكون رمادية (2D)")
    
    # التأكد من أن الصورة بالحجم المناسب
    if img_gray.shape[0] < 32 or img_gray.shape[1] < 32:
        # إذا كانت الصورة صغيرة جداً، استخدم الطريقة البسيطة
        if img_gray.dtype != np.float32:
            img = img_gray.astype(np.float32)
        else:
            img = img_gray.copy()
        smoothed = cv2.GaussianBlur(img, (5, 5), 0)
        return img - smoothed
    
    # اختيار الطريقة
    if method == 'auto':
        try:
            return extract_residual_adaptive(img_gray)
        except Exception as e:
            print(f"⚠️ الطريقة التكيفية فشلت: {e}. استخدام combined بدلاً منها")
            return extract_residual_improved(img_gray, method='combined')
    else:
        return extract_residual_improved(img_gray, method=method)

# نسخة مبسطة للتوافق المطلق مع الكود القديم
def extract_residual_simple(img_gray, blur_ksize=5):
    """
    نسخة مبسطة مطابقة تماماً للدالة الأصلية
    """
    if img_gray.dtype != np.float32 and img_gray.dtype != np.float64:
        img = img_gray.astype(np.float32)
    else:
        img = img_gray.copy().astype(np.float32)
    
    blurred = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)
    residual = img - blurred
    
    return residual