import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# --------------------------------------------------
# 1) تحميل ملف الـ CSV الموحد
# --------------------------------------------------

csv_path = "D:/Python Project/FID/results/week5_features.csv"
df = pd.read_csv(csv_path)

print("✔ CSV loaded")
print(df.head())

# --------------------------------------------------
# 2) اختيار الفيتشرز فقط (بدون الاسم و الليبل)
# --------------------------------------------------

feature_cols = [
    "mean_rms",
    "std_rms",
    "mean_z",
    "max_z",
    "mean_edge",
    "mean_anomaly",
    "max_anomaly"
]

X = df[feature_cols].values
y = df["label"].values   # 1 fake | 0 real

print("✔ Feature matrix shape:", X.shape)

# --------------------------------------------------
# 3) Normalization (مهم جدا قبل الدمج)
# --------------------------------------------------

# خيار 1: Standardization (mean=0, std=1)
scaler = StandardScaler()
X_std = scaler.fit_transform(X)

# خيار 2: Min-Max (0 → 1) — مفيد للـ fusion
minmax = MinMaxScaler()
X_norm = minmax.fit_transform(X)

# --------------------------------------------------
# 4) حفظ النتائج
# --------------------------------------------------

df_std = pd.DataFrame(X_std, columns=[f"{c}_std" for c in feature_cols])
df_norm = pd.DataFrame(X_norm, columns=[f"{c}_norm" for c in feature_cols])

final_df = pd.concat(
    [df["image"], df_std, df_norm, df["label"]],
    axis=1
)

out_path = "D:/Python Project/FID/results/week6_noise_features_ready.csv"
final_df.to_csv(out_path, index=False)

print("✔ Week 6 Noise Features saved to:")
print(out_path)
