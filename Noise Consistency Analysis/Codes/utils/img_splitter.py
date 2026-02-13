import numpy as np

def split_image_grid(image, grid_size=(8, 8)):
    """
    تقسيم محسن للصور مع ضمان عدم فقدان المعلومات.
    """
    h, w = image.shape[:2]
    gh, gw = grid_size
    
    # حساب أحجام الباتشات
    patch_h = h // gh
    patch_w = w // gw
    
    # الباقي من التقسيم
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
            
            # تأكد من أن الإحداثيات صحيحة
            y1, y2 = max(0, y1), min(h, y2)
            x1, x2 = max(0, x1), min(w, x2)
            
            # استخراج الباتش
            patch = image[y1:y2, x1:x2]
            
            # تأكد من أن الباتش ليس فارغاً
            if patch.shape[0] > 0 and patch.shape[1] > 0:
                patches.append(patch)
                coords.append((x1, y1, x2, y2))
            else:
                # إذا كان الباتش صغير جداً، دمجه مع المجاور
                patches.append(np.zeros((max(10, patch_h), max(10, patch_w)), dtype=image.dtype))
                coords.append((x1, y1, x2, y2))
    
    return patches, coords

def split_image_with_overlap(image, grid_size=(8, 8), overlap_ratio=0.25):
    """
    تقسيم مع تداخل للحصول على معلومات أكثر.
    """
    h, w = image.shape[:2]
    gh, gw = grid_size
    
    patch_h = h // gh
    patch_w = w // gw
    
    overlap_h = int(patch_h * overlap_ratio)
    overlap_w = int(patch_w * overlap_ratio)
    
    patches = []
    coords = []
    
    for i in range(gh):
        for j in range(gw):
            # حساب الإحداثيات مع التداخل
            y1 = max(0, i * patch_h - overlap_h)
            y2 = min(h, (i + 1) * patch_h + overlap_h)
            
            x1 = max(0, j * patch_w - overlap_w)
            x2 = min(w, (j + 1) * patch_w + overlap_w)
            
            patch = image[y1:y2, x1:x2]
            
            if patch.shape[0] > 0 and patch.shape[1] > 0:
                patches.append(patch)
                coords.append((x1, y1, x2, y2))
    
    return patches, coords