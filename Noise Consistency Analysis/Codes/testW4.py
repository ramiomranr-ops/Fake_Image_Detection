import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import csv

from utils.img_loader import select_image
from utils.img_splitter import split_image_grid
from utils.residual_extractor import extract_residual
from utils.noise_rms import compute_rms_for_patches
from utils.heatmap_module import create_inconsistency_heatmap

# ----------------------------------------------------
# 1) إنشاء مجلد لحفظ النتائج
# ----------------------------------------------------
def ensure_folder(path="results"):
    if not os.path.exists(path):
        os.makedirs(path)
    return path

# ----------------------------------------------------
# 2) حفظ الصور
# ----------------------------------------------------
def save_image(path, image):
    # إذا كانت الصورة 3 قنوات → RGB
    if len(image.shape) == 3 and image.shape[2] == 3:
        cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    else:
        # صورة قناة واحدة → نحولها لـ 8-bit
        img_norm = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        img_uint8 = img_norm.astype(np.uint8)
        cv2.imwrite(path, img_uint8)

# ----------------------------------------------------
# 2b) حفظ الهيتماب الملون باستخدام matplotlib
# ----------------------------------------------------
def save_heatmap(path, heatmap):
    plt.figure(figsize=(6, 4))
    plt.imshow(heatmap, cmap='hot')
    plt.axis("off")
    plt.colorbar()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()



# ----------------------------------------------------
# 3) حفظ ملف CSV
# ----------------------------------------------------
def save_rms_csv(filename, coords, rms_values):
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x1", "y1", "x2", "y2", "RMS"])
        for (x1, y1, x2, y2), rms in zip(coords, rms_values):
            writer.writerow([x1, y1, x2, y2, rms])

# ----------------------------------------------------
# 4) تجربة أحجام الباتشات و Threshold
# ----------------------------------------------------
def test_patch_sizes_and_thresholds(residual_map, img_rgb):

    grid_sizes = [(4,4), (8,8), (16,16), (32,32)]
    thresholds_k = [1.0, 1.5, 2.0]

    results_summary = []

    for grid in grid_sizes:
        patches, coords = split_image_grid(residual_map, grid)
        rms_values = compute_rms_for_patches(patches)

        rms_mean = np.mean(rms_values)
        rms_std = np.std(rms_values)

        score = rms_std  # كلما كان أكبر كلما كان الفصل أفضل

        results_summary.append((grid, score))

        print(f"\n🔷 Grid {grid} → RMS STD = {score:.4f}")

    # نختار أفضل Grid (أكبر STD)
    best_grid = max(results_summary, key=lambda x: x[1])[0]
    print("\n✔ أفضل حجم باتش هو:", best_grid)

    # الآن نطبق أفضل Grid بشكل نهائي
    patches, coords = split_image_grid(residual_map, best_grid)
    rms_values = compute_rms_for_patches(patches)

    # تجربة قيم k المختلفة
    final_thresholds = []
    mean_rms = np.mean(rms_values)
    std_rms = np.std(rms_values)

    for k in thresholds_k:
        thresh = mean_rms + k * std_rms
        num_detected = np.sum(np.array(rms_values) > thresh)
        final_thresholds.append((k, thresh, num_detected))
        print(f"k={k}: threshold={thresh:.4f}, detected={num_detected}")

    # اختر أفضل k (أكبر عدد من الباتشات المشبوهة بدون أن يصبح العدد كبيرًا جدًا)
    best_k = min(final_thresholds, key=lambda x: abs(x[2] - 2))[0]
    print("\n✔ أفضل قيمة k:", best_k)

    best_threshold = mean_rms + best_k * std_rms

    return best_grid, coords, rms_values, best_threshold


# ----------------------------------------------------
# 5) البرنامج الرئيسي
# ----------------------------------------------------
image_path = select_image()
if not image_path:
    print("لم يتم اختيار صورة")
    exit()

print("تم اختيار الصورة:", image_path)

# قراءة الصورة
img = cv2.imread(image_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# استخراج الضجيج
residual_map = extract_residual(img_gray)

# تجربة الباتشات والـ threshold
best_grid, coords, rms_values, threshold = test_patch_sizes_and_thresholds(
    residual_map, img_rgb
)

# إنشاء الهيتماب
rms_list = []
for idx, rms in enumerate(rms_values):
    x1, y1, x2, y2 = coords[idx]
    rms_list.append({"x": x1, "y": y1, "rms": rms})

heatmap = create_inconsistency_heatmap(
    rms_list=rms_list,
    grid_size=best_grid
)

# رسم المربعات المشبوهة
img_overlay = img_rgb.copy()
for idx, rms in enumerate(rms_values):
    if rms > threshold:
        x1, y1, x2, y2 = coords[idx]
        cv2.rectangle(img_overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)

# ----------------------------------------------------
# حفظ كل النتائج
# ----------------------------------------------------
folder = ensure_folder("results")
base = os.path.basename(image_path).split(".")[0]

save_image(f"{folder}/{base}_overlay.png", img_overlay)
save_image(f"{folder}/{base}_residual.png", residual_map)
save_heatmap(f"{folder}/{base}_heatmap.png", heatmap)

save_rms_csv(f"{folder}/{base}_rms.csv", coords, rms_values)

with open(f"{folder}/{base}_report.txt", "w") as f:
    f.write(f"Best Grid: {best_grid}\n")
    f.write(f"Threshold: {threshold}\n")

print("\n✔✔ تم حفظ كل النتائج في مجلد results")
