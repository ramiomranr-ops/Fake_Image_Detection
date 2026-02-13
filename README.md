
----------|The Smart Three-Stage System for Fake Image Detection|----------

With the rapid advancement of artificial intelligence technologies, especially image generation models, distinguishing between real and fake images has become increasingly challenging. This project aims to detect AI-generated fake images by employing digital image forensics techniques.
Three main algorithms were implemented in this work: JPEG Artifact Analysis, the deep learning model EfficientNet-B0, and Noise Consistency analysis based on sensor fingerprinting (PRNU). JPEG Artifact Analysis focuses on analyzing Discrete Cosine Transform (DCT) coefficients to detect anomalies caused by multiple compression processes. EfficientNet-B0 is utilized to extract deep features and perform image classification using convolutional neural networks. 
Noise Consistency analysis examines noise patterns and sensor fingerprints within images to identify inconsistencies introduced by image manipulation.
The models were trained and evaluated on a dataset consisting of original and tampered images. Performance was assessed using accuracy, precision, recall, and confusion matrix metrics. Experimental results demonstrate that combining multiple detection approaches improves detection performance and enhances the reliability of the proposed system compared to using a single method.

=====================SCREENSHOTS=====================

Main Page:
![Main page](Web/screenshots/FID_w1.png)

Local image test:
![Main page](Web/screenshots/FID_w2.png)
Image details:
![Main page](Web/screenshots/FID_w3.png)
Image heatmap:
![Main page](Web/screenshots/FID_w5.png)

Image link test:
![Main page](Web/screenshots/FID_w4.png)

يلاحظ بأن الواجهة بسيطة مع خيارين لتحميل الصورة سواء كانت صورة محلية أم رابط صورة من أي موقع ، يظهر على يمين الواجهة مستطيل النتيجة مع زر التفاصيل الذي ينتقل الى واجهةأخرى . في واجهة التفاصيل تظهر نسب القرار لكل خوارزمية مع الخريطة الحرارية.

في هذا النظام تم دراسة طريقتين لدمج الخوارزميات الثلاث ، هما الدمج المبكر والمتأخر ، ومع مقارنة نتائج الدمجين تم اعتماد الدمج المتأخر (نتائج كل دمج موجودة في ملفين مستقلين [results_early_fusion] & [results_late_fusion_ABBROVED]).

آلية عمل النظام: صورة مدخلة للخوارزميات الثلاثة ثم كل خوارزمية تعطي قرارها عن الصورة إن كانت مزيفة أم لا ، بعدها يتم حساب المتوسط الحسابي للقرارات وبناءاً عليه يتخذ القرار النهائي.

استخدمت Python بشكل أساسي في بناء النظام، ولبناء الواجهة استخدم HTML, CSS, JavaScript