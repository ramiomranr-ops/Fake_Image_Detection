# noise_analyzer_ready.py
"""
خوارزمية Noise Analysis جاهزة للدمج
نسخة معدلة ومبسطة للاستخدام المشترك
"""

import numpy as np
import cv2
from scipy.stats import skew, kurtosis

class NoiseAnalyzerForFusion:
    """
    نسخة مبسطة من خوارزمية الضوضاء للدمج مع EfficientNet وJPEG
    """
    
    def __init__(self, grid_size=(8, 8)):
        """
        تهيئة المحلل
        
        Parameters:
        -----------
        grid_size : tuple
            حجم الشبكة لتقسيم الصورة (default: 8x8)
        """
        self.grid_size = grid_size
        
    def extract_residual_simple(self, img_gray):
        """
        استخراج مبسط للـ Residual
        
        Parameters:
        -----------
        img_gray : numpy array
            الصورة الرمادية (float32)
            
        Returns:
        --------
        residual : numpy array
            خريطة الضوضاء
        """
        # تأكد من نوع البيانات
        if img_gray.dtype != np.float32:
            img = img_gray.astype(np.float32)
        else:
            img = img_gray.copy()
        
        # Gaussian blur لاستخراج الضوضاء
        blurred = cv2.GaussianBlur(img, (5, 5), 0)
        residual = img - blurred
        
        return residual
    
    def compute_patch_rms(self, patch):
        """
        حساب RMS للباتش
        
        Parameters:
        -----------
        patch : numpy array
            باتش من الصورة
            
        Returns:
        --------
        rms : float
            قيمة RMS للباتش
        """
        if patch.size == 0:
            return 0.0
        
        patch_f = patch.astype(np.float64)
        rms = np.sqrt(np.mean(np.square(patch_f)))
        
        return float(rms)
    
    def split_image_grid(self, image):
        """
        تقسيم الصورة إلى باتشات
        
        Parameters:
        -----------
        image : numpy array
            الصورة لتقسيمها
            
        Returns:
        --------
        patches : list
            قائمة الباتشات
        coords : list
            إحداثيات الباتشات
        """
        h, w = image.shape[:2]
        gh, gw = self.grid_size
        
        patch_h = h // gh
        patch_w = w // gw
        
        # توزيع الباقي
        remainder_h = h % gh
        remainder_w = w % gw
        
        patches = []
        coords = []
        
        for i in range(gh):
            for j in range(gw):
                # حساب الإحداثيات مع توزيع الباقي
                y1 = i * patch_h + min(i, remainder_h)
                y2 = (i + 1) * patch_h + min(i + 1, remainder_h)
                
                x1 = j * patch_w + min(j, remainder_w)
                x2 = (j + 1) * patch_w + min(j + 1, remainder_w)
                
                # استخراج الباتش
                patch = image[y1:y2, x1:x2]
                
                if patch.shape[0] > 0 and patch.shape[1] > 0:
                    patches.append(patch)
                    coords.append((x1, y1, x2, y2))
        
        return patches, coords
    
    def analyze_image(self, img_gray):
        """
        تحليل الصورة الرئيسي - الواجهة للدمج
        
        Parameters:
        -----------
        img_gray : numpy array
            الصورة الرمادية (float32 أو uint8)
            
        Returns:
        --------
        features : dict
            قاموس الميزات المستخرجة
        metadata : dict
            بيانات وصفية إضافية
        """
        # التحقق من المدخلات
        if img_gray is None:
            raise ValueError("الصورة فارغة")
        
        # تحويل إلى float32 إذا لزم
        if img_gray.dtype != np.float32:
            img_float = img_gray.astype(np.float32)
        else:
            img_float = img_gray.copy()
        
        # 1. استخراج الـ Residual
        residual = self.extract_residual_simple(img_float)
        
        # 2. تقسيم الصورة وحساب RMS
        patches, coords = self.split_image_grid(residual)
        rms_values = [self.compute_patch_rms(p) for p in patches]
        rms_array = np.array(rms_values)
        
        # 3. استخراج الميزات الأساسية
        features = self.extract_basic_features(rms_array, residual)
        
        # 4. بيانات وصفية
        metadata = {
            'num_patches': len(patches),
            'image_shape': img_gray.shape,
            'grid_size': self.grid_size,
            'residual_shape': residual.shape,
            'rms_values_sample': rms_values[:5] if len(rms_values) > 5 else rms_values
        }
        
        return features, metadata
    
    def extract_basic_features(self, rms_values, residual):
        """
        استخراج الميزات الأساسية للدمج
        
        Parameters:
        -----------
        rms_values : numpy array
            قيم RMS للباتشات
        residual : numpy array
            خريطة الضوضاء
            
        Returns:
        --------
        features : dict
            الميزات الأساسية
        """
        features = {}
        
        # ============================================
        # أ) ميزات RMS الأساسية (الأهم)
        # ============================================
        if len(rms_values) > 0:
            features['rms_mean'] = float(np.mean(rms_values))
            features['rms_std'] = float(np.std(rms_values))
            features['rms_median'] = float(np.median(rms_values))
            features['rms_range'] = float(np.ptp(rms_values))
            
            if len(rms_values) > 1:
                features['rms_iqr'] = float(
                    np.percentile(rms_values, 75) - np.percentile(rms_values, 25)
                )
            
            if len(rms_values) > 2:
                features['rms_skewness'] = float(skew(rms_values))
                features['rms_kurtosis'] = float(kurtosis(rms_values))
        else:
            # قيم افتراضية
            for key in ['rms_mean', 'rms_std', 'rms_median', 'rms_range', 
                       'rms_iqr', 'rms_skewness', 'rms_kurtosis']:
                features[key] = 0.0
        
        # ============================================
        # ب) ميزات الـ Residual (مهمة للدمج)
        # ============================================
        if residual.size > 0:
            features['residual_mean'] = float(np.mean(residual))
            features['residual_std'] = float(np.std(residual))
            features['residual_variance'] = float(np.var(residual))
            features['residual_energy'] = float(np.mean(residual ** 2))
        else:
            for key in ['residual_mean', 'residual_std', 
                       'residual_variance', 'residual_energy']:
                features[key] = 0.0
        
        # ============================================
        # ج) ميزات مكانية بسيطة
        # ============================================
        if len(rms_values) >= self.grid_size[0] * self.grid_size[1]:
            try:
                rms_grid = rms_values.reshape(self.grid_size)
                
                # تدرج أفقي
                if rms_grid.shape[1] > 1:
                    grad_x = np.diff(rms_grid, axis=1)
                    features['spatial_grad_x'] = float(np.mean(np.abs(grad_x)))
                else:
                    features['spatial_grad_x'] = 0.0
                
                # تدرج عمودي
                if rms_grid.shape[0] > 1:
                    grad_y = np.diff(rms_grid, axis=0)
                    features['spatial_grad_y'] = float(np.mean(np.abs(grad_y)))
                else:
                    features['spatial_grad_y'] = 0.0
                
                features['spatial_grad_total'] = features['spatial_grad_x'] + features['spatial_grad_y']
                
            except:
                features['spatial_grad_x'] = 0.0
                features['spatial_grad_y'] = 0.0
                features['spatial_grad_total'] = 0.0
        else:
            features['spatial_grad_x'] = 0.0
            features['spatial_grad_y'] = 0.0
            features['spatial_grad_total'] = 0.0
        
        # ============================================
        # د) ميزات تفاعلية (مهمة للدمج)
        # ============================================
        features['noise_uniformity'] = float(features['rms_std'] / (features['rms_mean'] + 1e-8))
        
        # نسبة الإشارة إلى الضوضاء مبسطة
        if features['rms_mean'] > 0:
            features['simplified_snr'] = float(features['residual_energy'] / features['rms_mean'])
        else:
            features['simplified_snr'] = 0.0
        
        return features
    
    def get_feature_names(self):
        """
        الحصول على أسماء جميع الميزات
        
        Returns:
        --------
        feature_names : list
            قائمة بأسماء الميزات بالترتيب
        """
        # هذه القائمة يجب أن تطابق ترتيب extract_basic_features
        return [
            'rms_mean', 'rms_std', 'rms_median', 'rms_range', 'rms_iqr',
            'rms_skewness', 'rms_kurtosis', 'residual_mean', 'residual_std',
            'residual_variance', 'residual_energy', 'spatial_grad_x',
            'spatial_grad_y', 'spatial_grad_total', 'noise_uniformity',
            'simplified_snr'
        ]
    
    def extract_for_fusion(self, img_path):
        """
        واجهة مبسطة للدمج - تستقبل مسار الصورة مباشرة
        
        Parameters:
        -----------
        img_path : str
            مسار ملف الصورة
            
        Returns:
        --------
        fusion_features : numpy array
            مصفوفة الميزات جاهزة للدمج (1D array)
        feature_names : list
            أسماء الميزات بالترتيب
        """
        # تحميل الصورة
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"لا يمكن تحميل الصورة: {img_path}")
        
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # تحليل الصورة
        features_dict, metadata = self.analyze_image(img_gray)
        
        # تحويل إلى مصفوفة بالترتيب الصحيح
        feature_names = self.get_feature_names()
        fusion_features = np.array([features_dict[name] for name in feature_names])
        
        return fusion_features, feature_names

# ============================================
# دالة مساعدة للاستخدام السريع
# ============================================

def extract_noise_features(img_path, return_dict=False):
    """
    دالة مساعدة لاستخراج ميزات الضوضاء بسرعة
    
    Parameters:
    -----------
    img_path : str
        مسار الصورة
    return_dict : bool
        إذا True يرجع dict، إذا False يرجع numpy array
        
    Returns:
    --------
    features : dict or numpy array
        الميزات المستخرجة
    """
    analyzer = NoiseAnalyzerForFusion()
    
    if return_dict:
        img = cv2.imread(img_path)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        features_dict, _ = analyzer.analyze_image(img_gray)
        return features_dict
    else:
        features_array, feature_names = analyzer.extract_for_fusion(img_path)
        return features_array

# ============================================
# مثال للاستخدام
# ============================================

if __name__ == "__main__":
    # اختبار سريع
    print("🔧 اختبار خوارزمية الضوضاء للدمج")
    print("="*50)
    
    # إنشاء المحلل
    analyzer = NoiseAnalyzerForFusion()
    
    # عرض أسماء الميزات
    print(f"\n📋 أسماء الميزات ({len(analyzer.get_feature_names())}):")
    for i, name in enumerate(analyzer.get_feature_names(), 1):
        print(f"  {i:2d}. {name}")
    
    print("\n✅ الخوارزمية جاهزة للدمج!")
    print("\n📝 تعليمات الاستخدام:")
    print("   1. استيراد NoiseAnalyzerForFusion")
    print("   2. إنشاء كائن: analyzer = NoiseAnalyzerForFusion()")
    print("   3. استخراج الميزات: features, names = analyzer.extract_for_fusion(image_path)")
    print("   4. الميزات جاهزة للدمج مع EfficientNet وJPEG")