import win32ui
import win32con

def select_image():
    dlg = win32ui.CreateFileDialog(
        1,  # اختيار ملف
        None,
        "",
        win32con.OFN_FILEMUSTEXIST,
        "Images (*.jpg;*.jpeg;*.png;*.bmp;*.tiff)|*.jpg;*.jpeg;*.png;*.bmp;*.tiff||"
    )
    dlg.SetOFNTitle("اختر صورة")
    if dlg.DoModal() == win32con.IDOK:
        return dlg.GetPathName()
    return None