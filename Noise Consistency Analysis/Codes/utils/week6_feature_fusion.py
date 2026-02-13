import pandas as pd

# --------------------------------------------------
# 1) تحميل Features الضجيج (Noise)
# --------------------------------------------------

noise_csv = "D:/Python Project/FID/results/week6_noise_features_ready.csv"
df_noise = pd.read_csv(noise_csv)

print("✔ Noise features loaded:", df_noise.shape)

# --------------------------------------------------
# 2) تجهيز هيكل الدمج (Placeholder)
# --------------------------------------------------

# لاحقًا سيتم تحميل:
# df_jpeg = pd.read_csv("week6_jpeg_features_ready.csv")
# df_gan  = pd.read_csv("week6_gan_features_ready.csv")

# حاليا:
df_fused = df_noise.copy()

# --------------------------------------------------
# 3) التأكد من سلامة البيانات
# --------------------------------------------------

assert "label" in df_fused.columns, "Label missing!"
assert "image" in df_fused.columns, "Image name missing!"

print("✔ Feature vector length:", df_fused.shape[1] - 2)

# --------------------------------------------------
# 4) حفظ Features النهائية الجاهزة للتصنيف
# --------------------------------------------------

out_path = "D:/Python Project/FID/results/week6_fused_features.csv"
df_fused.to_csv(out_path, index=False)

print("✔ Final fused feature file saved:")
print(out_path)
