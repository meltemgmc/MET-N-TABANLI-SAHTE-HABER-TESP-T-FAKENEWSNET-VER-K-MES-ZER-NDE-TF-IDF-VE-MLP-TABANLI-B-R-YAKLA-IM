import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 1. Veri ve Model Yükleme (ilgili klasörlerden)
main_df = pd.read_csv("../data/main_df_clean.csv")
# pac_model.pkl adıyla kaydettiğimiz güncel SGD modelini yüklüyoruz
sgd_model = joblib.load("../models/pac_model.pkl")
tfidf_vectorizer = joblib.load("../models/tfidf_vectorizer.pkl")

X = main_df['clean_text'].fillna("")
y = main_df['label']

# Aynı random_state ile aynı test setini elde et
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
tfidf_test = tfidf_vectorizer.transform(X_test)
y_pred = sgd_model.predict(tfidf_test)

# 2. Detaylı Rapor
print("--- DETAYLI SINIFLANDIRMA RAPORU (SGD - Temel Model) ---")
print(classification_report(y_test, y_pred, target_names=['Gerçek (0)', 'Sahte (1)']))

# 3. Normalized Confusion Matrix -> outputs klasörüne kaydediliyor
cm = confusion_matrix(y_test, y_pred, normalize='true')
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Gerçek (0)', 'Sahte (1)'])

fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(cmap='Blues', ax=ax, values_format='.2f')
plt.title('Normalize Edilmiş Confusion Matrix')

os.makedirs('../outputs', exist_ok=True)
plt.savefig('../outputs/normalized_confusion_matrix.png', dpi=150)
plt.show()

print("✓ Normalize edilmiş grafik '../outputs/normalized_confusion_matrix.png' olarak kaydedildi.")
