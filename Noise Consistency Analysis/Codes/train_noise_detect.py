# train_noise_detect_fixed.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                           roc_auc_score, roc_curve, precision_recall_curve,
                           accuracy_score, precision_score, recall_score, f1_score)
import joblib
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime

def compare_models_academic(csv_path, test_size=0.2, random_state=42):
    """
    مقارنة أكاديمية شاملة بين Random Forest و XGBoost - مصحح
    """
    
    print("="*80)
    print("🎓 ACADEMIC COMPARISON: Random Forest vs XGBoost")
    print("="*80)
    
    # 1. تحميل وتجهيز البيانات
    print("\n📂 1. Loading and preparing dataset...")
    df = pd.read_csv(csv_path)
    
    # تنظيف البيانات
    non_numeric = df.select_dtypes(include=['object']).columns.tolist()
    if non_numeric:
        df = df.drop(columns=non_numeric)
    
    X = df.drop(['label'], axis=1, errors='ignore')
    y = df['label']
    feature_names = X.columns.tolist()
    
    print(f"   Dataset: {X.shape[0]:,} samples, {X.shape[1]} features")
    print(f"   Class distribution: Real={sum(y==0):,}, Fake={sum(y==1):,}")
    
    # 2. التطبيع
    print("\n🔧 2. Feature scaling...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. تقسيم البيانات
    print("\n📊 3. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"   Training set: {X_train.shape[0]:,} samples")
    print(f"   Test set:     {X_test.shape[0]:,} samples")
    
    # 4. تعريف النماذج
    print("\n🤖 4. Initializing models...")
    
    models_config = {
        'Random Forest': {
            'model': RandomForestClassifier(
                n_estimators=300,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                bootstrap=True,
                random_state=random_state,
                n_jobs=-1,
                verbose=0
            ),
            'color': 'blue',
            'abbr': 'RF'
        },
        'XGBoost': {
            'model': XGBClassifier(
                n_estimators=500,
                max_depth=10,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=random_state,
                n_jobs=-1,
                eval_metric='logloss',
                verbosity=0
            ),
            'color': 'green',
            'abbr': 'XGB'
        }
    }
    
    # 5. تدريب وتقييم النماذج
    print("\n🔥 5. Training and evaluating models...")
    
    results = {}
    
    for name, config in models_config.items():
        print(f"\n   📈 Training {name}...")
        model = config['model']
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(model, X_scaled, y, cv=cv, 
                                   scoring='accuracy', n_jobs=-1)
        
        # التدريب
        model.fit(X_train, y_train)
        
        # التنبؤ
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # حساب المقاييس
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        
        # حفظ النتائج
        results[name] = {
            'model': model,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cv_scores': cv_scores,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'y_pred': y_pred,
            'y_prob': y_prob,
            'y_test': y_test,
            'color': config['color'],
            'abbr': config['abbr']
        }
        
        print(f"     ✓ CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"     ✓ Test Accuracy: {accuracy:.4f}")
        print(f"     ✓ AUC: {auc:.4f}")
    
    # 6. عرض النتائج النصية
    print("\n" + "="*80)
    print("📊 6. COMPREHENSIVE RESULTS COMPARISON")
    print("="*80)
    
    comparison_df = pd.DataFrame({
        'Model': list(results.keys()),
        'CV Accuracy': [f"{results[m]['cv_mean']:.4f}±{results[m]['cv_std']:.4f}" 
                       for m in results.keys()],
        'Test Accuracy': [f"{results[m]['accuracy']:.4f}" for m in results.keys()],
        'Precision': [f"{results[m]['precision']:.4f}" for m in results.keys()],
        'Recall': [f"{results[m]['recall']:.4f}" for m in results.keys()],
        'F1-Score': [f"{results[m]['f1']:.4f}" for m in results.keys()],
        'AUC': [f"{results[m]['auc']:.4f}" for m in results.keys()]
    })
    
    print("\n📋 Performance Metrics Comparison:")
    print(comparison_df.to_string(index=False))
    
    # أفضل نموذج
    best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
    best_accuracy = results[best_model_name]['accuracy']
    
    print(f"\n🏆 BEST PERFORMING MODEL: {best_model_name}")
    print(f"   Test Accuracy: {best_accuracy*100:.2f}%")
    
    # 7. التقارير التفصيلية
    print("\n" + "="*80)
    print("📄 7. DETAILED CLASSIFICATION REPORTS")
    print("="*80)
    
    for name in results.keys():
        print(f"\n🔍 {name} Classification Report:")
        print("-"*50)
        print(classification_report(results[name]['y_test'], 
                                   results[name]['y_pred'],
                                   target_names=['Real', 'Fake']))
    
    # 8. مصفوفات الارتباك
    print("\n" + "="*80)
    print("📊 8. CONFUSION MATRICES")
    print("="*80)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    for idx, (name, result) in enumerate(results.items()):
        ax = axes[idx]
        cm = confusion_matrix(result['y_test'], result['y_pred'])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Real', 'Fake'], 
                   yticklabels=['Real', 'Fake'])
        
        ax.set_title(f'{name} Confusion Matrix\nAccuracy: {result["accuracy"]*100:.1f}%')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
    
    plt.tight_layout()
    plt.savefig('results/confusion_matrices_comparison.png', dpi=300, bbox_inches='tight')
    print("   ✅ Saved: results/confusion_matrices_comparison.png")
    
    # 9. رسوم بيانية مقارنة
    print("\n" + "="*80)
    print("📈 9. COMPREHENSIVE VISUAL COMPARISON")
    print("="*80)
    
    plt.figure(figsize=(20, 12))
    
    # 9.1 ROC Curves
    plt.subplot(2, 3, 1)
    for name, result in results.items():
        fpr, tpr, _ = roc_curve(result['y_test'], result['y_prob'])
        plt.plot(fpr, tpr, label=f'{name} (AUC = {result["auc"]:.3f})', 
                linewidth=2, color=result['color'])
    
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    # 9.2 Precision-Recall Curves
    plt.subplot(2, 3, 2)
    for name, result in results.items():
        precision, recall, _ = precision_recall_curve(result['y_test'], result['y_prob'])
        plt.plot(recall, precision, label=f'{name}', 
                linewidth=2, color=result['color'])
    
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curves', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 9.3 Cross-validation Scores
    plt.subplot(2, 3, 3)
    x_pos = np.arange(len(results))
    cv_means = [results[name]['cv_mean'] for name in results.keys()]
    cv_stds = [results[name]['cv_std'] for name in results.keys()]
    colors = [results[name]['color'] for name in results.keys()]
    
    bars = plt.bar(x_pos, cv_means, yerr=cv_stds, capsize=10, 
                  color=colors, alpha=0.7)
    
    plt.xticks(x_pos, [f"{name}\n({results[name]['abbr']})" for name in results.keys()])
    plt.ylabel('Cross-validation Accuracy', fontsize=12)
    plt.title('5-Fold Cross-validation Performance', fontsize=14, fontweight='bold')
    plt.ylim([0, 1])
    
    for bar, mean, std in zip(bars, cv_means, cv_stds):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{mean:.3f}±{std:.3f}', ha='center', va='bottom', fontsize=10)
    
    # 9.4 Metric Comparison Bar Chart
    plt.subplot(2, 3, 4)
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
    metric_values = {
        'Random Forest': [
            results['Random Forest']['accuracy'],
            results['Random Forest']['precision'],
            results['Random Forest']['recall'],
            results['Random Forest']['f1'],
            results['Random Forest']['auc']
        ],
        'XGBoost': [
            results['XGBoost']['accuracy'],
            results['XGBoost']['precision'],
            results['XGBoost']['recall'],
            results['XGBoost']['f1'],
            results['XGBoost']['auc']
        ]
    }
    
    x = np.arange(len(metrics))
    width = 0.35
    
    plt.bar(x - width/2, metric_values['Random Forest'], width, 
           label='Random Forest', color='blue', alpha=0.7)
    plt.bar(x + width/2, metric_values['XGBoost'], width, 
           label='XGBoost', color='green', alpha=0.7)
    
    plt.xlabel('Metrics', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
    plt.xticks(x, metrics)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.ylim([0, 1])
    
    # 9.5 Prediction Distribution
    plt.subplot(2, 3, 5)
    for name, result in results.items():
        # Real images
        plt.hist(result['y_prob'][result['y_test'] == 0], bins=30, 
                alpha=0.5, label=f'{name} - Real', 
                color=result['color'], density=True)
        # Fake images
        plt.hist(result['y_prob'][result['y_test'] == 1], bins=30, 
                alpha=0.5, label=f'{name} - Fake', 
                color=result['color'], density=True, histtype='step', linewidth=2)
    
    plt.xlabel('Predicted Probability (Fake)', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.title('Prediction Probability Distributions', fontsize=14, fontweight='bold')
    plt.legend(ncol=2)
    plt.grid(True, alpha=0.3)
    
    # 9.6 Feature Importance Comparison (مصحح)
    plt.subplot(2, 3, 6)
    
    try:
        # الحصول على أهمية الميزات من كلا النموذجين
        rf_model = results['Random Forest']['model']
        xgb_model = results['XGBoost']['model']
        
        # Random Forest feature importance
        rf_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False).head(10)
        
        # XGBoost feature importance
        xgb_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': xgb_model.feature_importances_
        }).sort_values('importance', ascending=False).head(10)
        
        # جمع أهم الميزات من كلا النموذجين
        top_features = list(set(
            rf_importance['feature'].tolist() + 
            xgb_importance['feature'].tolist()
        ))[:10]  # أول 10 ميزات فريدة
        
        # تحضير البيانات للرسم
        importance_data = []
        for feature in top_features:
            rf_val = rf_importance[rf_importance['feature'] == feature]['importance']
            xgb_val = xgb_importance[xgb_importance['feature'] == feature]['importance']
            
            importance_data.append({
                'feature': feature,
                'RF': rf_val.values[0] if len(rf_val) > 0 else 0,
                'XGB': xgb_val.values[0] if len(xgb_val) > 0 else 0
            })
        
        importance_df = pd.DataFrame(importance_data).sort_values('RF', ascending=True)
        
        y_pos = np.arange(len(importance_df))
        
        plt.barh(y_pos - 0.2, importance_df['RF'], 0.4, 
                label='Random Forest', color='blue', alpha=0.7)
        plt.barh(y_pos + 0.2, importance_df['XGB'], 0.4, 
                label='XGBoost', color='green', alpha=0.7)
        
        plt.xlabel('Feature Importance', fontsize=12)
        plt.title('Top Feature Importances Comparison', fontsize=14, fontweight='bold')
        plt.yticks(y_pos, importance_df['feature'])
        plt.legend()
        plt.grid(True, alpha=0.3, axis='x')
        
    except Exception as e:
        print(f"   ⚠️ Feature importance plotting failed: {e}")
        plt.text(0.5, 0.5, 'Feature Importance\nNot Available', 
                ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Feature Importances (Error)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/comprehensive_model_comparison.png', dpi=300, bbox_inches='tight')
    print("   ✅ Saved: results/comprehensive_model_comparison.png")
    
    # 10. حفظ النماذج
    print("\n" + "="*80)
    print("💾 10. SAVING MODELS AND RESULTS")
    print("="*80)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for name in results.keys():
        model_path = f"models/{name.lower().replace(' ', '_')}_{timestamp}.pkl"
        joblib.dump(results[name]['model'], model_path)
        print(f"   ✅ {name} saved: {model_path}")
    
    scaler_path = f"models/scaler_{timestamp}.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"   ✅ Scaler saved: {scaler_path}")
    
    # 11. الخلاصة
    print("\n" + "="*80)
    print("🎯 11. FINAL CONCLUSION")
    print("="*80)
    
    rf_acc = results['Random Forest']['accuracy']
    xgb_acc = results['XGBoost']['accuracy']
    
    print(f"\n📊 Model Performance Summary:")
    print(f"   Random Forest: {rf_acc*100:.2f}% accuracy")
    print(f"   XGBoost:       {xgb_acc*100:.2f}% accuracy")
    
    difference = abs(xgb_acc - rf_acc)
    
    if difference < 0.01:
        print(f"\n🔍 Models perform similarly (difference < 1%)")
        print(f"   Recommendation: Use Random Forest for simplicity and speed")
    elif xgb_acc > rf_acc:
        improvement = ((xgb_acc - rf_acc) / rf_acc) * 100
        print(f"\n✅ XGBoost performs better by {improvement:.2f}%")
        print(f"   Recommendation: Use XGBoost for maximum accuracy")
    else:
        improvement = ((rf_acc - xgb_acc) / xgb_acc) * 100
        print(f"\n✅ Random Forest performs better by {improvement:.2f}%")
        print(f"   Recommendation: Use Random Forest")
    
    print(f"\n📈 Visualizations saved in 'results/' folder")
    print(f"💾 Models saved in 'models/' folder")
    
    # تقييم الأداء العام
    print("\n" + "="*80)
    print("📈 OVERALL PERFORMANCE ASSESSMENT")
    print("="*80)
    
    final_accuracy = max(rf_acc, xgb_acc)
    
    if final_accuracy > 0.80:
        print("🎉 EXCELLENT! Model is highly effective")
        print("   Suitable for production deployment")
    elif final_accuracy > 0.70:
        print("✅ GOOD! Model is effective")
        print("   Can be used with confidence")
    elif final_accuracy > 0.60:
        print("⚠️ FAIR! Model needs improvement")
        print("   Consider feature engineering")
    else:
        print("❌ POOR! Model needs significant improvement")
        print("   Review data quality and feature extraction")
    
    return results, best_model_name, results[best_model_name]['model']

if __name__ == "__main__":
    csv_file = "results/final_features_enhanced_v2.csv"
    
    print("\n🚀 Starting academic comparison with 15,080 samples...")
    print(f"📁 Dataset: {csv_file}")
    
    try:
        results, best_name, best_model = compare_models_academic(csv_file)
        
        print("\n✨ Comparison completed successfully!")
        print(f"   Best model: {best_name}")
        print(f"   Ready for deployment")
        
    except Exception as e:
        print(f"\n❌ Error during comparison: {e}")
        import traceback
        traceback.print_exc()