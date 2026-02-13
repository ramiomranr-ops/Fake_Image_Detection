import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

def quick_train_test(csv_path):
    """اختبار سريع للتدريب"""
    
    print("🚀 QUICK TRAINING TEST")
    print("="*50)
    
    # تحميل البيانات
    df = pd.read_csv(csv_path)
    
    # فصل الميزات والهدف
    X = df.drop(['image', 'label'], axis=1, errors='ignore')
    y = df['label']
    
    print(f"Dataset shape: {X.shape}")
    print(f"Features: {X.columns.tolist()}")
    
    # التطبيع
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # تقسيم البيانات
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # التدريب
    print("\n🔧 Training RandomForest...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # التقييم
    y_pred = model.predict(X_test)
    
    print("\n📊 EVALUATION RESULTS:")
    print("="*50)
    print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))
    
    # مصفوفة الارتباك
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"  True Real:  {cm[0,0]} (correct), {cm[0,1]} (wrong)")
    print(f"  True Fake:  {cm[1,0]} (wrong), {cm[1,1]} (correct)")
    
    # دقة عامة
    accuracy = np.mean(y_pred == y_test)
    print(f"\n🎯 Overall Accuracy: {accuracy*100:.2f}%")
    
    # أهمية الميزات
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n🏆 TOP 10 IMPORTANT FEATURES:")
    print(feature_importance.head(10).to_string(index=False))
    
    # رسم أهمية الميزات
    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance['feature'].head(15)[::-1], 
             feature_importance['importance'].head(15)[::-1])
    plt.xlabel('Importance')
    plt.title('Top 15 Feature Importances')
    plt.tight_layout()
    plt.savefig('results/feature_importance.png', dpi=300)
    print(f"\n📈 Feature importance plot saved to: results/feature_importance.png")
    
    return model, accuracy

if __name__ == "__main__":
    # استخدم ملف CSV الناتج
    csv_file = "results/final_features_enhanced_v2.csv"
    
    try:
        model, accuracy = quick_train_test(csv_file)
        
        if accuracy > 0.7:
            print("\n✅ Model shows good performance!")
        elif accuracy > 0.6:
            print("\n⚠️ Model needs improvement")
        else:
            print("\n❌ Model performance is poor")
            
    except Exception as e:
        print(f"❌ Error: {e}")