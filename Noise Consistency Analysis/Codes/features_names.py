# إذا لم يكن لديك ملف feature_names.pkl، أنشئه أولاً:
import joblib
import pandas as pd

# تحميل البيانات الأصلية لمعرفة أسماء الميزات
df = pd.read_csv("results/final_features_enhanced_v2.csv")

# استخراج أسماء الميزات (استبعاد 'image' و 'label')
feature_names = [col for col in df.columns if col not in ['image', 'label', 'timestamp']]

# حفظ أسماء الميزات
joblib.dump(feature_names, "models/feature_names.pkl")
print(f"✅ Saved {len(feature_names)} feature names")