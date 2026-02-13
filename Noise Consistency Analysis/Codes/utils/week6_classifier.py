import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

# --------------------------------------------------
# 1) تحميل البيانات
# --------------------------------------------------

csv_path = "D:/Python Project/FID/results/week6_fused_features.csv"
df = pd.read_csv(csv_path)

print("✔ Dataset loaded:", df.shape)

# --------------------------------------------------
# 2) فصل الميزات عن الليبل
# --------------------------------------------------

X = df.drop(columns=["image", "label"])
y = df["label"]

print("✔ Feature vector size:", X.shape[1])

# --------------------------------------------------
# 3) تقسيم البيانات
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# 4) Standardization
# --------------------------------------------------

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# --------------------------------------------------
# 5) تدريب المصنف
# --------------------------------------------------

clf = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale"
)

clf.fit(X_train, y_train)

# --------------------------------------------------
# 6) التقييم
# --------------------------------------------------

y_pred = clf.predict(X_test)

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, digits=4))

print("\n🧩 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
