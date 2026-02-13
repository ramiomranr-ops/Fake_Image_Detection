# simple_test_gui.py
import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
import numpy as np
import cv2
import joblib
from PIL import Image, ImageTk
import warnings
warnings.filterwarnings('ignore')

class SimpleFakeDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("Simple Fake Image Detector")
        self.root.geometry("800x600")
        
        # تحميل النماذج
        self.load_models()
        
        # واجهة بسيطة
        tk.Button(root, text="📁 Select Image", command=self.select_image,
                 font=('Arial', 14), bg='blue', fg='white').pack(pady=20)
        
        self.image_label = tk.Label(root)
        self.image_label.pack()
        
        self.result_label = tk.Label(root, text="", font=('Arial', 16))
        self.result_label.pack(pady=20)
        
        self.details_label = tk.Label(root, text="", font=('Arial', 10))
        self.details_label.pack()
    
    def load_models(self):
        try:
            self.rf_model = joblib.load('models/xgboost.pkl')
            self.scaler = joblib.load('models/scaler.pkl')
            
            # محاولة تحميل أسماء الميزات
            try:
                self.feature_names = joblib.load('models/feature_names.pkl')
            except:
                # إذا فشل، استخدم أسماء من النموذج
                if hasattr(self.rf_model, 'feature_names_in_'):
                    self.feature_names = self.rf_model.feature_names_in_.tolist()
                else:
                    # قائمة افتراضية
                    self.feature_names = ['rms_mean', 'rms_std', 'rms_median', 'rms_min', 'rms_max']
            
            print(f"✅ Loaded model with {len(self.feature_names)} features")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")
    
    def select_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png")]
        )
        
        if file_path:
            self.analyze_image(file_path)
    
    def analyze_image(self, file_path):
        try:
            # تحميل الصورة
            img = cv2.imread(file_path)
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            
            # عرض الصورة
            self.display_image(file_path)
            
            # استخراج ميزات مبسطة
            features = self.extract_simple_features(img_gray)
            
            # التنبؤ
            probability = self.predict(features)
            
            # عرض النتائج
            if probability > 0.5:
                result = f"⚠️ FAKE IMAGE ({probability*100:.1f}% probability)"
                color = "red"
            else:
                result = f"✅ REAL IMAGE ({(1-probability)*100:.1f}% probability)"
                color = "green"
            
            self.result_label.config(text=result, fg=color)
            self.details_label.config(text=f"Features extracted: {len(features)}\nModel: Random Forest")
            
        except Exception as e:
            messagebox.showerror("Error", str(e))
    
    def extract_simple_features(self, img_gray):
        """استخراج ميزات مبسطة"""
        features = {}
        
        # ميزات بسيطة للاختبار
        features['rms_mean'] = np.mean(img_gray)
        features['rms_std'] = np.std(img_gray)
        features['rms_median'] = np.median(img_gray)
        features['rms_min'] = np.min(img_gray)
        features['rms_max'] = np.max(img_gray)
        
        # إضافة قيم افتراضية للميزات الأخرى
        for name in self.feature_names:
            if name not in features:
                features[name] = 0.0
        
        # ترتيب الميزات بنفس ترتيب التدريب
        ordered_features = {name: features.get(name, 0.0) for name in self.feature_names}
        
        return ordered_features
    
    def predict(self, features):
        """التنبؤ باستخدام النموذج"""
        # تحويل إلى DataFrame
        df = pd.DataFrame([features])[self.feature_names]
        
        # التطبيع
        scaled = self.scaler.transform(df)
        
        # التنبؤ
        probability = self.rf_model.predict_proba(scaled)[0, 1]
        
        return probability
    
    def display_image(self, file_path):
        """عرض الصورة في الواجهة"""
        img = Image.open(file_path)
        img.thumbnail((400, 400))
        photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=photo)
        self.image_label.image = photo  # حفظ المرجع

# تشغيل البرنامج
if __name__ == "__main__":
    root = tk.Tk()
    app = SimpleFakeDetector(root)
    root.mainloop()