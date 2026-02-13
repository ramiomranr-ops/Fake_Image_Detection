import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.stats import skew, kurtosis, iqr, entropy
from scipy.ndimage import gaussian_filter, sobel
from scipy.signal import convolve2d
import pandas as pd
from tqdm import tqdm
import warnings
import random
from datetime import datetime
warnings.filterwarnings('ignore')

from utils.img_splitter import split_image_grid
from utils.residual_extractor import extract_residual
from utils.noise_rms import compute_rms_for_patches
from utils.feature_exporter import export_features_csv
from utils.anomaly_scorer import (
    load_rms_from_folder,
    compute_optimal_threshold
)

# في testW5.py، استبدل قسم تحميل الـ RMS بهذا:

# =====================================================
# 1) إعداد إحصائيات RMS (بدون تحميل قديم)
# =====================================================

print("📊 Setting up RMS statistics...")

# استخدام قيم من النتائج السابقة (من العينة 50+50)
REAL_RMS_MEAN = 48.44
REAL_RMS_STD = 9.14
FAKE_RMS_MEAN = 33.02
FAKE_RMS_STD = 15.14

# إنشاء بيانات محاكاة للاستخدام في الحسابات
n_samples = 10000
real_rms = np.random.normal(REAL_RMS_MEAN, REAL_RMS_STD, n_samples)
fake_rms = np.random.normal(FAKE_RMS_MEAN, FAKE_RMS_STD, n_samples)

# حساب الـ Threshold
threshold = (REAL_RMS_MEAN + FAKE_RMS_MEAN) / 2

real_mean = REAL_RMS_MEAN
real_std = REAL_RMS_STD + 1e-8

print(f"   Real: mean={real_mean:.2f}, std={real_std:.2f}")
print(f"   Fake: mean={FAKE_RMS_MEAN:.2f}, std={FAKE_RMS_STD:.2f}")
print(f"✔ Threshold = {threshold:.4f}")
print(f"   Expected RMS range: ~20-70")

# =====================================================
# 2) مسارات الصور
# =====================================================

real_images_dir = "D:/Python Project/FID/Noise Consistency Analysis/Data/Real"
fake_images_dir = "D:/Python Project/FID/Noise Consistency Analysis/Data/Fake"

# التحقق من وجود المجلدات
for dir_path, label in [(real_images_dir, "Real"), (fake_images_dir, "Fake")]:
    if not os.path.exists(dir_path):
        raise FileNotFoundError(f"Directory not found: {dir_path}")
    else:
        count = len([f for f in os.listdir(dir_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        print(f"📁 {label}: {count} images")

# جمع قائمة الصور
real_images = [f for f in os.listdir(real_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
fake_images = [f for f in os.listdir(fake_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

# استخدام عينة للاختبار أولاً
SAMPLE_SIZE = None # ضع None لمعالجة كل الصور، أو رقماً للاختبار
if SAMPLE_SIZE:
    real_images = real_images[:SAMPLE_SIZE]
    fake_images = fake_images[:SAMPLE_SIZE]
    print(f"\n🔬 Processing SAMPLE of {SAMPLE_SIZE} images from each category")
else:
    print(f"\n🔬 Processing ALL images: {len(real_images)} real + {len(fake_images)} fake")

csv_output = "results/final_features_enhanced_v2.csv"

# إنشاء مجلد النتائج
os.makedirs(os.path.dirname(csv_output), exist_ok=True)

# =====================================================
# 3) دوال مساعدة محسنة
# =====================================================

def prepare_image_for_canny(img_gray):
    """تحضير الصورة لدالة Canny"""
    if img_gray.dtype != np.uint8:
        if img_gray.max() <= 1.0:
            img_uint8 = (img_gray * 255).astype(np.uint8)
        else:
            img_normalized = cv2.normalize(img_gray, None, 0, 255, cv2.NORM_MINMAX)
            img_uint8 = img_normalized.astype(np.uint8)
    else:
        img_uint8 = img_gray
    
    return img_uint8

def adaptive_grid_selection(residual, img_gray):
    """اختيار تكيفي لحجم الشبكة"""
    height, width = residual.shape
    min_dim = min(height, width)
    
    if min_dim < 256:
        return (4, 4)
    elif min_dim < 512:
        return (8, 8)
    else:
        return (16, 16)

def compute_spatial_features(rms_values, grid_shape):
    """حساب الميزات المكانية"""
    try:
        if len(rms_values) != grid_shape[0] * grid_shape[1]:
            # إيجاد أقرب شكل ممكن
            total = len(rms_values)
            factors = []
            for i in range(1, int(np.sqrt(total)) + 1):
                if total % i == 0:
                    factors.append((i, total // i))
            if factors:
                grid_shape = factors[-1]
        
        rms_grid = rms_values.reshape(grid_shape)
        
        features = {
            'spatial_grad_x_mean': np.mean(np.abs(np.diff(rms_grid, axis=1))) if rms_grid.shape[1] > 1 else 0,
            'spatial_grad_y_mean': np.mean(np.abs(np.diff(rms_grid, axis=0))) if rms_grid.shape[0] > 1 else 0,
        }
        
        features['spatial_grad_mean'] = features['spatial_grad_x_mean'] + features['spatial_grad_y_mean']
        
        # حساب عدم الانتظام
        if grid_shape[0] > 2 and grid_shape[1] > 2:
            irregularities = []
            for i in range(1, grid_shape[0]-1):
                for j in range(1, grid_shape[1]-1):
                    neighbors = [rms_grid[i-1, j], rms_grid[i+1, j], 
                                 rms_grid[i, j-1], rms_grid[i, j+1]]
                    irregularities.append(abs(rms_grid[i, j] - np.mean(neighbors)))
            features['spatial_irregularity'] = np.mean(irregularities) if irregularities else 0
        else:
            features['spatial_irregularity'] = 0
        
        return features
        
    except Exception as e:
        return {
            'spatial_grad_mean': 0,
            'spatial_grad_x_mean': 0,
            'spatial_grad_y_mean': 0,
            'spatial_irregularity': 0
        }

def compute_texture_features(patch):
    """استخراج ميزات النسيج"""
    try:
        if patch.size == 0:
            return {}
        
        patch_norm = (patch - np.min(patch)) / (np.max(patch) - np.min(patch) + 1e-8)
        
        features = {
            'texture_contrast': np.std(patch_norm),
            'texture_energy': np.mean(patch_norm ** 2),
        }
        
        return features
    except:
        return {}

# =====================================================
# 4) دالة معالجة الصورة الرئيسية
# =====================================================

def process_image(img_path, label, debug=False):
    """معالجة الصورة مع تحسينات RMS"""
    
    # تحميل الصورة
    img = cv2.imread(img_path)
    if img is None:
        if debug:
            print(f"⚠️ Failed to load: {img_path}")
        return None
    
    img_name = os.path.basename(img_path)
    
    # التحويل إلى رمادي
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # حفظ نسخة uint8 لـ Canny
    img_gray_uint8 = img_gray if img_gray.dtype == np.uint8 else None
    
    # تحويل إلى float32
    if img_gray.dtype != np.float32:
        img_gray_float = img_gray.astype(np.float32)
    else:
        img_gray_float = img_gray.copy()
    
    # حفظ الإحصائيات الأصلية
    original_mean = np.mean(img_gray_float)
    original_std = np.std(img_gray_float)
    
    # --- استخراج الـ Residual مع تصحيح المقياس ---
    try:
        residual = extract_residual(img_gray_float, method='combined')
        
        # تصحيح المقياس إذا كان الـ residual مقيّد
        if abs(np.mean(residual)) < 0.1 and abs(np.std(residual) - 1.0) < 0.1:
            residual = residual * original_std
            if debug:
                print(f"✓ Scaled residual for {img_name}")
        
    except Exception as e:
        if debug:
            print(f"⚠️ Residual extraction failed: {e}")
        # بديل احتياطي
        blurred = cv2.GaussianBlur(img_gray_float, (5, 5), 0)
        residual = img_gray_float - blurred
    
    # --- اختيار Grid ---
    grid_size = adaptive_grid_selection(residual, img_gray_float)
    
    # تطبيق التقسيم
    try:
        patches, coords = split_image_grid(residual, grid_size)
        rms_values = compute_rms_for_patches(patches)
        
        if len(rms_values) == 0:
            if debug:
                print(f"⚠️ No RMS values for {img_name}")
            return None
            
    except Exception as e:
        if debug:
            print(f"⚠️ Grid splitting failed: {e}")
        return None
    
    # --- Edge Analysis ---
    if img_gray_uint8 is None:
        img_gray_uint8 = prepare_image_for_canny(img_gray_float)
    
    try:
        edges = cv2.Canny(img_gray_uint8, 50, 150)
    except:
        edges = np.zeros_like(img_gray_uint8)
    
    edge_density = []
    for (x1, y1, x2, y2) in coords:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        if x2 > x1 and y2 > y1:
            patch_edges = edges[y1:y2, x1:x2]
            density = np.mean(patch_edges > 0) if patch_edges.size > 0 else 0
        else:
            density = 0
        edge_density.append(density)
    
    edge_density = np.array(edge_density, dtype=np.float32)
    edge_weight = np.clip(1.0 - edge_density, 0.3, 1.0)
    
    # --- Z-scores ---
    if len(rms_values) > 0:
        z_scores = (rms_values - real_mean) / real_std
        z_scores = np.clip(z_scores, -3, 3)
        z_scores = np.maximum(z_scores, 0)
    else:
        z_scores = np.zeros(1, dtype=np.float32)
    
    # --- Spatial Irregularity ---
    spatial_irregularity = np.zeros_like(rms_values)
    try:
        if len(rms_values) == grid_size[0] * grid_size[1]:
            rms_grid = rms_values.reshape(grid_size)
            for i in range(grid_size[0]):
                for j in range(grid_size[1]):
                    neighbors = []
                    for di in [-1, 0, 1]:
                        for dj in [-1, 0, 1]:
                            if di == 0 and dj == 0:
                                continue
                            ni, nj = i + di, j + dj
                            if 0 <= ni < grid_size[0] and 0 <= nj < grid_size[1]:
                                neighbors.append(rms_grid[ni, nj])
                    if neighbors:
                        idx = i * grid_size[1] + j
                        spatial_irregularity[idx] = abs(rms_grid[i, j] - np.mean(neighbors))
    except:
        pass
    
    spatial_norm = spatial_irregularity / (np.max(spatial_irregularity) + 1e-8)
    
    # --- Fusion Scores ---
    if len(rms_values) > 0 and threshold > 0:
        rms_norm = np.clip(rms_values / threshold, 0, 3)
    else:
        rms_norm = np.zeros_like(rms_values)
    
    patch_scores = (
        0.5 * rms_norm +
        0.3 * z_scores +
        0.2 * spatial_norm
    ) * edge_weight[:len(rms_values)]
    
    # تطبيع
    min_score = np.min(patch_scores)
    max_score = np.max(patch_scores)
    if max_score - min_score > 1e-8:
        patch_scores = (patch_scores - min_score) / (max_score - min_score)
    else:
        patch_scores = np.zeros_like(patch_scores)
    
    # =====================================================
    # 🔹 Enhanced Feature Engineering
    # =====================================================
    
    # دوال آمنة للإحصائيات
    def safe_skew(values):
        try:
            return skew(values) if len(values) > 2 else 0
        except:
            return 0
    
    def safe_kurtosis(values):
        try:
            return kurtosis(values, fisher=False) if len(values) > 3 else 0
        except:
            return 0
    
    # 1. إحصائيات RMS
    rms_stats = {
        "rms_mean": np.mean(rms_values),
        "rms_std": np.std(rms_values),
        "rms_median": np.median(rms_values),
        "rms_min": np.min(rms_values),
        "rms_max": np.max(rms_values),
        "rms_range": np.ptp(rms_values),
        "rms_iqr": iqr(rms_values) if len(rms_values) > 1 else 0,
        "rms_skewness": safe_skew(rms_values),
        "rms_kurtosis": safe_kurtosis(rms_values),
    }
    
    # حساب الانتروبيا
    try:
        hist, _ = np.histogram(rms_values, bins=min(20, len(rms_values)//2), density=True)
        hist = hist[hist > 0]
        rms_stats["rms_entropy"] = entropy(hist)
    except:
        rms_stats["rms_entropy"] = 0
    
    # 2. إحصائيات الـ Residual
    residual_stats = {
        "residual_mean": np.mean(residual),
        "residual_std": np.std(residual),
        "residual_variance": np.var(residual),
        "residual_energy": np.mean(residual ** 2),
    }
    
    # 3. ميزات الاتساق بين الباتشات
    patch_features = {
        "patch_rms_cv": np.std(rms_values) / (np.mean(rms_values) + 1e-8),
        "patch_score_mean": np.mean(patch_scores),
        "patch_score_std": np.std(patch_scores),
        "patch_score_max": np.max(patch_scores),
    }
    
    # 4. ميزات الحواف
    edge_features = {
        "edge_density_mean": np.mean(edge_density),
        "edge_density_std": np.std(edge_density),
        "edge_noise_correlation": np.corrcoef(edge_density, rms_values)[0, 1] if len(rms_values) > 1 else 0,
    }
    
    # 5. ميزات الشذوذ
    anomaly_features = {
        "anomaly_area_ratio": np.mean(patch_scores > 0.6),
        "anomaly_peak_count": np.sum(patch_scores > 0.8),
        "anomaly_mean": np.mean(patch_scores),
        "anomaly_std": np.std(patch_scores),
    }
    
    # 6. ميزات مكانية
    spatial_features = compute_spatial_features(rms_values, grid_size)
    
    # 7. ميزات إضافية
    extra_features = {
        "image_width": img_gray_float.shape[1],
        "image_height": img_gray_float.shape[0],
        "original_std": original_std,
        "grid_size_h": grid_size[0],
        "grid_size_w": grid_size[1],
        "num_patches": len(rms_values),
    }
    
    # جمع كل الميزات
    all_features = {}
    all_features.update(rms_stats)
    all_features.update(residual_stats)
    all_features.update(patch_features)
    all_features.update(edge_features)
    all_features.update(anomaly_features)
    all_features.update(spatial_features)
    all_features.update(extra_features)
    
    # إضافة ميزات نسيجية من عينة عشوائية
    if len(patches) > 0:
        sample_idx = random.randint(0, len(patches)-1)
        texture_feat = compute_texture_features(patches[sample_idx])
        for k, v in texture_feat.items():
            all_features[f"texture_{k}"] = v
    
    # =====================================================
    # Export to CSV
    # =====================================================
    
    try:
        export_features_csv(
            csv_path=csv_output,
            image_name=img_name,
            rms_values=rms_values,
            z_scores=z_scores,
            edge_scores=edge_density,
            anomaly_scores=patch_scores,
            extra_features=all_features,
            label=label
        )
        
        if debug or random.random() < 0.01:  # 1% للعرض العشوائي
            print(f"✅ {img_name:30s} | Label={label} | "
                  f"RMS={rms_stats['rms_mean']:.1f} | "
                  f"Anomaly%={anomaly_features['anomaly_area_ratio']:.2f}")
        
        return True
        
    except Exception as e:
        if debug:
            print(f"❌ Failed to export {img_name}: {e}")
        return False

# =====================================================
# 5) التشغيل الرئيسي
# =====================================================

def main():
    print("\n" + "="*60)
    print("ENHANCED FEATURE EXTRACTION - WEEK 6 (FIXED)")
    print("="*60)
    
    # تاريخ البدء
    start_time = datetime.now()
    print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # إنشاء CSV جديد
    if os.path.exists(csv_output):
        backup_name = csv_output.replace('.csv', f'_backup_{start_time.strftime("%H%M")}.csv')
        os.rename(csv_output, backup_name)
        print(f"📁 Backed up existing file to: {backup_name}")
    
    # معالجة الصور الحقيقية
    print(f"\n🔵 PROCESSING {len(real_images)} REAL IMAGES")
    success_real = 0
    failed_real = []
    
    for img_name in tqdm(real_images, desc="Real images"):
        img_path = os.path.join(real_images_dir, img_name)
        try:
            result = process_image(img_path, label=0, debug=False)
            if result:
                success_real += 1
            else:
                failed_real.append(img_name)
        except Exception as e:
            failed_real.append(img_name)
            if len(failed_real) <= 5:  # عرض أول 5 أخطاء فقط
                print(f"⚠️ Error with {img_name}: {str(e)[:100]}")
    
    # معالجة الصور المزيفة
    print(f"\n🔴 PROCESSING {len(fake_images)} FAKE IMAGES")
    success_fake = 0
    failed_fake = []
    
    for img_name in tqdm(fake_images, desc="Fake images"):
        img_path = os.path.join(fake_images_dir, img_name)
        try:
            result = process_image(img_path, label=1, debug=False)
            if result:
                success_fake += 1
            else:
                failed_fake.append(img_name)
        except Exception as e:
            failed_fake.append(img_name)
            if len(failed_fake) <= 5:
                print(f"⚠️ Error with {img_name}: {str(e)[:100]}")
    
    # وقت الانتهاء
    end_time = datetime.now()
    duration = end_time - start_time
    
    # =====================================================
    # 📊 عرض النتائج
    # =====================================================
    
    print("\n" + "="*60)
    print("FEATURE EXTRACTION SUMMARY")
    print("="*60)
    
    print(f"\n⏰ Duration: {duration}")
    print(f"📁 Output file: {csv_output}")
    
    print(f"\n✅ Successfully processed:")
    print(f"   Real images: {success_real}/{len(real_images)} ({success_real/len(real_images)*100:.1f}%)")
    print(f"   Fake images: {success_fake}/{len(fake_images)} ({success_fake/len(fake_images)*100:.1f}%)")
    print(f"   Total: {success_real + success_fake}/{len(real_images) + len(fake_images)}")
    
    if failed_real or failed_fake:
        print(f"\n❌ Failed images: {len(failed_real) + len(failed_fake)}")
        if len(failed_real) > 0:
            print(f"   Real: {len(failed_real)} images")
        if len(failed_fake) > 0:
            print(f"   Fake: {len(failed_fake)} images")
    
    # تحليل البيانات المحفوظة
    if os.path.exists(csv_output):
        try:
            df = pd.read_csv(csv_output)
            
            print(f"\n📊 DATA ANALYSIS:")
            print(f"   Total samples: {len(df)}")
            print(f"   Real samples: {sum(df['label'] == 0)}")
            print(f"   Fake samples: {sum(df['label'] == 1)}")
            print(f"   Features per sample: {df.shape[1] - 2}")
            
            # تحليل الميزات المهمة
            important_features = ['rms_mean', 'rms_std', 'anomaly_area_ratio', 
                                  'spatial_grad_mean', 'edge_noise_correlation']
            
            print(f"\n🔍 KEY FEATURE STATISTICS:")
            for feat in important_features:
                if feat in df.columns:
                    real_data = df[df['label'] == 0][feat]
                    fake_data = df[df['label'] == 1][feat]
                    
                    if len(real_data) > 0 and len(fake_data) > 0:
                        real_mean = real_data.mean()
                        fake_mean = fake_data.mean()
                        diff = fake_mean - real_mean
                        diff_pct = (diff / real_mean * 100) if real_mean != 0 else 0
                        
                        print(f"\n  {feat}:")
                        print(f"    Real: {real_mean:.4f} ± {real_data.std():.4f}")
                        print(f"    Fake: {fake_mean:.4f} ± {fake_data.std():.4f}")
                        print(f"    Diff: {diff:.4f} ({diff_pct:+.1f}%)")
                        
                        # تقييم جودة الفصل
                        if abs(diff_pct) > 10:
                            print(f"    ✅ Good separation")
                        elif abs(diff_pct) > 5:
                            print(f"    ⚠️ Moderate separation")
                        else:
                            print(f"    ❌ Poor separation")
            
            # تحقق من قيم RMS
            print(f"\n📏 RMS VALUE CHECK:")
            rms_means = df['rms_mean'].values
            print(f"   Overall RMS range: [{np.min(rms_means):.1f}, {np.max(rms_means):.1f}]")
            print(f"   Overall RMS mean: {np.mean(rms_means):.1f}")
            
            if np.mean(rms_means) < 20:
                print("   ⚠️ WARNING: RMS values may be too low!")
                print("   Expected range: 30-60")
            elif np.mean(rms_means) > 100:
                print("   ⚠️ WARNING: RMS values may be too high!")
            else:
                print("   ✓ RMS values in expected range")
            
            # حفظ عينة للفحص
            sample_file = csv_output.replace('.csv', '_sample.csv')
            df.sample(min(100, len(df))).to_csv(sample_file, index=False)
            print(f"\n📋 Sample saved to: {sample_file}")
            
        except Exception as e:
            print(f"\n⚠️ Error analyzing CSV: {e}")
    
    print("\n" + "="*60)
    print("✅ Feature extraction completed successfully!")
    print("="*60)
    
    # نصائح للخطوة التالية
    print(f"\n💡 NEXT STEPS:")
    print(f"1. Check the CSV file: {csv_output}")
    print(f"2. Train model using: python train_model.py")
    print(f"3. For quick test: python quick_train_test.py")
    
    # حفظ تقرير
    report_file = "results/extraction_report.txt"
    with open(report_file, 'w') as f:
        f.write(f"Feature Extraction Report\n")
        f.write(f"Date: {end_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Duration: {duration}\n")
        f.write(f"Output: {csv_output}\n")
        f.write(f"\nSuccessfully processed:\n")
        f.write(f"  Real: {success_real}/{len(real_images)}\n")
        f.write(f"  Fake: {success_fake}/{len(fake_images)}\n")
        f.write(f"  Total: {success_real + success_fake}\n")
    
    print(f"\n📄 Report saved to: {report_file}")

# تشغيل البرنامج
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Process interrupted by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()