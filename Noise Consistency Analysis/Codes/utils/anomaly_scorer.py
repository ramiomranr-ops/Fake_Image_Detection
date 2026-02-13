import pandas as pd
import numpy as np
import glob
import os
from scipy import stats

def load_rms_from_folder(folder_path, max_files=None):
    """تحميل محسن لبيانات RMS"""
    all_rms = []
    
    csv_files = glob.glob(os.path.join(folder_path, "*_rms.csv"))
    
    if max_files:
        csv_files = csv_files[:max_files]
    
    print(f"📁 Loading {len(csv_files)} files from {folder_path}")
    
    for i, csv_file in enumerate(csv_files):
        try:
            df = pd.read_csv(csv_file)
            
            # البحث عن عمود RMS (حساسية لحالة الأحرف)
            rms_col = None
            for col in df.columns:
                if 'rms' in col.lower() or 'RMS' in col:
                    rms_col = col
                    break
            
            if rms_col is None and 'RMS' in df.columns:
                rms_col = 'RMS'
            
            if rms_col is None:
                print(f"⚠️ No RMS column in {os.path.basename(csv_file)}")
                continue
            
            rms_values = df[rms_col].values.astype(np.float64)
            
            # إزالة القيم المتطرفة
            if len(rms_values) > 10:
                q1, q3 = np.percentile(rms_values, [25, 75])
                iqr_val = q3 - q1
                lower_bound = q1 - 1.5 * iqr_val
                upper_bound = q3 + 1.5 * iqr_val
                
                mask = (rms_values >= lower_bound) & (rms_values <= upper_bound)
                filtered = rms_values[mask]
                
                # إذا كان التصفية تزيل الكثير، استخدم الأصل
                if len(filtered) > len(rms_values) * 0.5:
                    all_rms.extend(filtered.tolist())
                else:
                    all_rms.extend(rms_values.tolist())
            else:
                all_rms.extend(rms_values.tolist())
                
        except Exception as e:
            print(f"❌ Error loading {csv_file}: {e}")
            continue
    
    result = np.array(all_rms, dtype=np.float64)
    
    print(f"  Loaded {len(result):,} RMS values")
    print(f"  Stats: min={np.min(result):.4f}, max={np.max(result):.4f}, "
          f"mean={np.mean(result):.4f}, std={np.std(result):.4f}")
    
    return result

def compute_optimal_threshold(real_rms, fake_rms):
    """عتبة محسنة بناءً على توزيع البيانات"""
    
    if len(real_rms) == 0 or len(fake_rms) == 0:
        print("⚠️ Warning: Empty RMS arrays")
        return 5.0  # قيمة افتراضية
    
    mu_real = np.mean(real_rms)
    std_real = np.std(real_rms)
    
    mu_fake = np.mean(fake_rms)
    std_fake = np.std(fake_rms)
    
    # عدة استراتيجيات لحساب العتبة
    strategies = []
    
    # 1. الوسط الحسابي البسيط
    strategies.append(("simple_mean", (mu_real + mu_fake) / 2))
    
    # 2. مرجح بالانحراف المعياري
    strategies.append(("weighted_by_std", 
                      (mu_real * std_fake + mu_fake * std_real) / (std_real + std_fake)))
    
    # 3. بناءً على النقطة التي تفصل بين التوزيعين
    from scipy.stats import gaussian_kde
    
    try:
        kde_real = gaussian_kde(real_rms)
        kde_fake = gaussian_kde(fake_rms)
        
        # البحث عن النقطة التي تتساوى فيها الكثافات
        x_range = np.linspace(min(mu_real, mu_fake) - 3*min(std_real, std_fake),
                             max(mu_real, mu_fake) + 3*max(std_real, std_fake), 1000)
        
        density_real = kde_real(x_range)
        density_fake = kde_fake(x_range)
        
        # إيجاد نقطة التقاطع
        diff = density_real - density_fake
        sign_changes = np.where(np.diff(np.sign(diff)))[0]
        
        if len(sign_changes) > 0:
            intersection_idx = sign_changes[0]
            strategies.append(("kde_intersection", x_range[intersection_idx]))
    except:
        pass
    
    # 4. بناءً على الفرق بين الوسيطين
    strategies.append(("median_based", 
                      (np.median(real_rms) + np.median(fake_rms)) / 2))
    
    # اختيار أفضل استراتيجية (أعلى فصل بين المتوسطات)
    best_threshold = strategies[0][1]
    best_score = -1
    
    for name, threshold in strategies:
        # حساب مدى الفصل
        real_below = np.sum(real_rms < threshold) / len(real_rms)
        fake_above = np.sum(fake_rms > threshold) / len(fake_rms)
        
        score = real_below + fake_above  # مثالي: 2.0
        
        if score > best_score:
            best_score = score
            best_threshold = threshold
    
    print(f"\n📊 Threshold Analysis:")
    print(f"  Real mean: {mu_real:.4f}, std: {std_real:.4f}")
    print(f"  Fake mean: {mu_fake:.4f}, std: {std_fake:.4f}")
    print(f"  Selected threshold: {best_threshold:.4f}")
    print(f"  Separation score: {best_score:.3f}")
    
    return float(best_threshold)

def compute_anomaly_score(rms_values, threshold):
    """
    حساب درجات الشذوذ محسنة.
    """
    if len(rms_values) == 0:
        return np.array([])
    
    rms_array = np.array(rms_values, dtype=np.float64)
    
    # عدة طرق لحساب الشذوذ
    scores_methods = []
    
    # 1. الفرق عن العتبة
    scores1 = (rms_array - threshold).clip(min=0)
    scores_methods.append(("threshold_diff", scores1))
    
    # 2. Z-score مطلق
    mean_rms = np.mean(rms_array)
    std_rms = np.std(rms_array) + 1e-8
    z_scores = np.abs((rms_array - mean_rms) / std_rms)
    scores_methods.append(("z_score", z_scores))
    
    # 3. احتمال الشذوذ (افتراض توزيع طبيعي)
    try:
        from scipy.stats import norm
        prob_anomaly = 1 - norm.cdf(rms_array, loc=threshold, scale=std_rms/2)
        scores_methods.append(("probability", prob_anomaly))
    except:
        pass
    
    # 4. ترتيب نسبي
    rank_scores = (rms_array - np.min(rms_array)) / (np.max(rms_array) - np.min(rms_array) + 1e-8)
    scores_methods.append(("rank", rank_scores))
    
    # دمج الدرجات (متوسط موزون)
    final_scores = np.zeros_like(rms_array)
    weights = [0.4, 0.3, 0.2, 0.1]  # أوزان حسب الأهمية
    
    for i, (name, scores) in enumerate(scores_methods[:len(weights)]):
        weight = weights[i] if i < len(weights) else 0
        # تطبيع كل طريقة
        if np.max(scores) > 0:
            scores_norm = scores / np.max(scores)
        else:
            scores_norm = scores
        
        final_scores += weight * scores_norm
    
    # تطبيع نهائي
    if np.max(final_scores) > 0:
        final_scores = final_scores / np.max(final_scores)
    
    return final_scores