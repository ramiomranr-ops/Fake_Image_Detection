import os
import csv
import numpy as np
import pandas as pd
from datetime import datetime

def export_features_csv(
    csv_path,
    image_name,
    rms_values,
    z_scores,
    edge_scores,
    anomaly_scores,
    label,
    extra_features=None
):
    """
    Export enhanced image-level features to CSV.
    """
    
    if extra_features is None:
        extra_features = {}
    
    # التحقق من القيم
    if len(rms_values) == 0:
        print(f"⚠️ Warning: No RMS values for {image_name}")
        return
    
    # إحصائيات RMS المحسنة
    rms_array = np.array(rms_values)
    
    # ميزات أساسية محسنة
    features = {
        "image": image_name,
        
        # إحصائيات RMS
        "rms_mean": np.mean(rms_array),
        "rms_std": np.std(rms_array),
        "rms_median": np.median(rms_array),
        "rms_min": np.min(rms_array),
        "rms_max": np.max(rms_array),
        "rms_range": np.ptp(rms_array),
        "rms_iqr": np.percentile(rms_array, 75) - np.percentile(rms_array, 25),
        "rms_skewness": float(pd.Series(rms_array).skew()),
        "rms_kurtosis": float(pd.Series(rms_array).kurtosis()),
        
        # إحصائيات Z-scores
        "z_mean": np.mean(z_scores) if len(z_scores) > 0 else 0,
        "z_std": np.std(z_scores) if len(z_scores) > 0 else 0,
        "z_max": np.max(z_scores) if len(z_scores) > 0 else 0,
        "z_above_2": np.sum(np.array(z_scores) > 2) / len(z_scores) if len(z_scores) > 0 else 0,
        
        # إحصائيات الحواف
        "edge_mean": np.mean(edge_scores) if len(edge_scores) > 0 else 0,
        "edge_std": np.std(edge_scores) if len(edge_scores) > 0 else 0,
        "edge_max": np.max(edge_scores) if len(edge_scores) > 0 else 0,
        
        # إحصائيات الشذوذ
        "anomaly_mean": np.mean(anomaly_scores) if len(anomaly_scores) > 0 else 0,
        "anomaly_std": np.std(anomaly_scores) if len(anomaly_scores) > 0 else 0,
        "anomaly_max": np.max(anomaly_scores) if len(anomaly_scores) > 0 else 0,
        "anomaly_above_06": np.sum(np.array(anomaly_scores) > 0.6) / len(anomaly_scores) if len(anomaly_scores) > 0 else 0,
        "anomaly_above_08": np.sum(np.array(anomaly_scores) > 0.8) / len(anomaly_scores) if len(anomaly_scores) > 0 else 0,
        
        # الميزات الإضافية
        **extra_features,
        
        "label": int(label),
        "num_patches": len(rms_values)
    }
    
    technical_features = [
        'image_width', 'image_height', 'grid_size_h', 
        'grid_size_w', 'num_patches', 'original_std'
    ]
    
    for feat in technical_features:
        if feat in features:
            del features[feat]
            
    # التحقق من قيم RMS
    if features["rms_mean"] < 1.0:
        print(f"⚠️ Low RMS mean for {image_name}: {features['rms_mean']:.4f}")
    
    # إضافة إلى CSV
    file_exists = os.path.isfile(csv_path)
    
    try:
        with open(csv_path, mode="a", newline="", encoding='utf-8') as f:
            # الحصول على جميع المفاتيح
            fieldnames = list(features.keys())
            
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            
            if not file_exists:
                writer.writeheader()
            
            writer.writerow(features)
            
    except Exception as e:
        print(f"❌ Error exporting features for {image_name}: {e}")
        
        # محاولة بديلة
        try:
            df_new = pd.DataFrame([features])
            if file_exists:
                df_existing = pd.read_csv(csv_path)
                df_combined = pd.concat([df_existing, df_new], ignore_index=True)
                df_combined.to_csv(csv_path, index=False)
            else:
                df_new.to_csv(csv_path, index=False)
        except:
            pass