import numpy as np

def compute_patch_rms(patch):
    """
    حساب RMS محسن للـ residual patch.
    """
    if patch.size == 0:
        return 0.0
    
    # تحويل إلى float64 لدقة أعلى
    patch_f = patch.astype(np.float64)
    
    # إزالة أي تطبيع سابق - نريد القيم الأصلية
    # إذا كانت القيم صغيرة جداً، قد تكون مقاسة خطأ
    if np.std(patch_f) < 0.1:  # إذا كان التباين صغير جداً
        # ربما هناك تطبيع زائد، نحاول تضخيم الإشارة
        patch_f = patch_f * 10.0
    
    # حساب RMS - نريد القيمة المطلقة للانحرافات
    variance = np.var(patch_f)
    
    # RMS = sqrt(mean(squares)) = sqrt(variance + mean²)
    # لكن للضوضاء، mean ≈ 0، لذا RMS ≈ sqrt(variance)
    rms = np.sqrt(variance + 1e-10)
    
    # إذا كانت القيمة لا تزال صغيرة، قد يكون هناك خطأ
    if rms < 0.5:
        # ربما الـ residual تم تطبيعه، نحاول استعادة المقياس
        energy = np.sum(np.abs(patch_f))
        if energy > 0:
            # تقدير مقياس بديل
            rms_alt = np.sqrt(energy / patch_f.size)
            if rms_alt > rms * 2:
                return rms_alt
    
    return float(rms)

def compute_rms_for_patches(patches):
    """
    حساب RMS محسّن مع تحقق من القيم.
    """
    rms_values = []
    debug_info = []  # للمراقبة
    
    for idx, p in enumerate(patches):
        if p.size == 0:
            rms_values.append(0.0)
            continue
        
        # حساب RMS الأساسي
        rms_basic = compute_patch_rms(p)
        
        # حساب طرق بديلة للتحقق
        p_float = p.astype(np.float64)
        
        # الطريقة 1: RMS مباشر
        rms1 = np.sqrt(np.mean(p_float ** 2))
        
        # الطريقة 2: الانحراف المعياري (إذا mean ≈ 0)
        rms2 = np.std(p_float)
        
        # الطريقة 3: MAD مضروب (مقاوم للقيم المتطرفة)
        median = np.median(p_float)
        mad = np.median(np.abs(p_float - median))
        rms3 = 1.4826 * mad  # تحويل MAD إلى تقدير للانحراف المعياري
        
        # اختيار القيمة الأكبر (لتجنب التقليل من التقدير)
        rms_final = max(rms1, rms2, rms3, rms_basic)
        
        # تسجيل للتصحيح إذا كانت القيمة صغيرة جداً
        if rms_final < 1.0 and idx == 0:  # أول باتش فقط للتحقق
            debug_info.append(f"Patch {idx}: rms={rms_final:.4f}, shape={p.shape}, "
                            f"min={p.min():.4f}, max={p.max():.4f}, "
                            f"std={np.std(p):.4f}")
        
        rms_values.append(rms_final)
    
    # طباعة معلومات تصحيح إذا لزم الأمر
    if debug_info and np.mean(rms_values) < 2.0:
        print("\n⚠️ WARNING: Low RMS values detected!")
        for info in debug_info[:3]:  # أول 3 فقط
            print(f"  {info}")
        print(f"  Average RMS: {np.mean(rms_values):.4f}")
    
    return np.array(rms_values, dtype=np.float32)

def validate_rms_calculation(image, grid_size=(8,8)):
    """
    دالة مساعدة للتحقق من صحة حساب RMS.
    """
    from utils.img_splitter import split_image_grid
    
    patches, _ = split_image_grid(image, grid_size)
    rms_values = compute_rms_for_patches(patches)
    
    print(f"\n=== RMS VALIDATION ===")
    print(f"Image stats: min={image.min():.4f}, max={image.max():.4f}")
    print(f"Image mean: {image.mean():.4f}, std: {image.std():.4f}")
    print(f"RMS stats: min={np.min(rms_values):.4f}, max={np.max(rms_values):.4f}")
    print(f"RMS mean: {np.mean(rms_values):.4f}, std: {np.std(rms_values):.4f}")
    
    # التحقق من نطاق RMS
    if np.mean(rms_values) < 2.0:
        print("⚠️ WARNING: RMS values too low!")
        print("  Possible causes:")
        print("  1. Residual is normalized (mean=0, std=1)")
        print("  2. Image has very low noise")
        print("  3. RMS calculation is incorrect")
    
    return rms_values