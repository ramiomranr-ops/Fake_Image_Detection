# check_labels.py
import pandas as pd
import numpy as np

# تحميل البيانات
df = pd.read_csv("results/final_features_enhanced_v2.csv")

print("="*60)
print("LABEL VERIFICATION CHECK")
print("="*60)

# إحصائيات لكل فئة
print("\n📊 Statistics by label:")
for label in [0, 1]:
    subset = df[df['label'] == label]
    print(f"\nLabel {label} ({'REAL' if label==0 else 'FAKE'}):")
    print(f"  Count: {len(subset):,} images")
    print(f"  RMS mean: {subset['rms_mean'].mean():.2f}")
    print(f"  RMS std: {subset['rms_mean'].std():.2f}")
    print(f"  Sample images: {subset['image'].head(3).tolist()}")

# التحقق إذا كانت التسمية منطقية
real_mean = df[df['label']==0]['rms_mean'].mean()
fake_mean = df[df['label']==1]['rms_mean'].mean()

print(f"\n🔍 Analysis:")
print(f"  Real images (label=0) RMS: {real_mean:.2f}")
print(f"  Fake images (label=1) RMS: {fake_mean:.2f}")

if real_mean > fake_mean:
    print(f"\n❌ PROBLEM DETECTED!")
    print(f"  Real images have HIGHER noise than Fake images")
    print(f"  This is counter-intuitive!")
    print(f"  Possible causes:")
    print(f"  1. Labels are reversed in CSV file")
    print(f"  2. Fake images are very high quality")
    print(f"  3. Noise extraction method is flawed")
else:
    print(f"\n✅ Labels appear correct")
    print(f"  Fake images have HIGHER noise as expected")