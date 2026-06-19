import pandas as pd
import re
import string
import numpy as np
from textblob import TextBlob
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import scipy.sparse as sp
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Çalışma dizinini script'in bulunduğu yere sabitle
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 1. VERİ YÜKLEME (data klasöründen)
print("Veriler yükleniyor...")
pf_fake = pd.read_csv("../data/politifact_fake.csv");
pf_fake['label'] = 1
pf_real = pd.read_csv("../data/politifact_real.csv");
pf_real['label'] = 0
gc_fake = pd.read_csv("../data/gossipcop_fake.csv");
gc_fake['label'] = 1
gc_real = pd.read_csv("../data/gossipcop_real.csv");
gc_real['label'] = 0

df = pd.concat([pf_fake, pf_real, gc_fake, gc_real], ignore_index=True)

# 2. TEMİZLİK VE SENTIMENT
print("Temizlik ve Sentiment Analizi yapılıyor...")


def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


df['clean_text'] = df['title'].apply(clean_text)
df.drop_duplicates(subset=['clean_text'], inplace=True)
df = df[df['clean_text'].str.len() > 0].reset_index(drop=True)
df['sentiment'] = df['clean_text'].apply(lambda x: TextBlob(x).sentiment.polarity)

# 3. VEKTÖRLEŞTİRME
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X_tfidf = tfidf.fit_transform(df['clean_text'])
X_sentiment = df['sentiment'].values.reshape(-1, 1)
X_final = sp.hstack((X_tfidf, X_sentiment))
y = df['label']

# VERİYİ BÖLME (Veri Sızıntısını Önlemek İçin)
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y, test_size=0.2, random_state=42, stratify=y
)

# Sadece Cross-Validation kıyaslamasında kullanılacak ham TF-IDF eğitim kümesi
X_train_tfidf, X_test_tfidf, _, _ = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42, stratify=y
)

# SMOTE UYGULANMASI (SADECE EĞİTİM VERİSİNE)
try:
    from imblearn.over_sampling import SMOTE

    print("Sınıf dengesizliği EĞİTİM SETİNDE gideriliyor (SMOTE)...")
    smote = SMOTE(random_state=42)

    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    X_train_tfidf_res, _ = smote.fit_resample(X_train_tfidf, y_train)

    print(f"  Orijinal Eğitim Seti: {len(y_train)}, SMOTE Sonrası Eğitim Seti: {len(y_train_res)}")
    print(f"  Dokunulmamış Test Seti: {len(y_test)} (Sızıntı başarıyla engellendi!)")
except ImportError:
    print("⚠ imbalanced-learn bulunamadı, SMOTE adımı atlanıyor.")
    X_train_res, y_train_res = X_train, y_train
    X_train_tfidf_res = X_train_tfidf

# 4. CROSS VALIDATION (Kilitlenmeyi önlemek için n_jobs=1 yapıldı)
print("\n--- 5-Fold Cross Validation Sonuçları (Eğitim Seti Üzerinde) ---")
models = {
    "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
    "SGD (Temel Model)": SGDClassifier(loss='hinge', penalty=None, learning_rate='pa1', eta0=1.0, max_iter=3000,
                                       tol=1e-3, class_weight='balanced', random_state=42),
    "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=42),
}

for name, model in models.items():
    print(f"  {name} çapraz doğrulaması hesaplanıyor (Lütfen bekleyin)...")
    scores = cross_val_score(model, X_train_res, y_train_res, cv=5, scoring='accuracy', n_jobs=1)
    print(f"  {name}: Ort. Accuracy: %{scores.mean() * 100:.2f} (+/- %{scores.std() * 100:.2f})")

# 5. HYPERPARAMETER TUNING (GridSearch - Canlı Takip İçin verbose=2 ve optimize parametreler)
print("\n--- MLP Hyperparameter Tuning (GridSearch) ---")
param_grid = {
    'hidden_layer_sizes': [(100,)],
    'alpha': [0.0001, 0.001],
    'learning_rate_init': [0.001, 0.01],
}
grid = GridSearchCV(
    MLPClassifier(max_iter=200, random_state=42),
    param_grid,
    cv=3,
    scoring='accuracy',
    n_jobs=-1,
    verbose=2
)
print("  GridSearch optimizasyonu başlatıldı...")
grid.fit(X_train_res, y_train_res)
print(f"  En İyi Parametreler: {grid.best_params_}")
print(f"  En İyi Skor (Eğitim): %{grid.best_score_ * 100:.2f}")

# 6. H3 TESTİ — Sentiment Etkisi
print("\n--- H3 Testi (Sentiment Etkisi) ---")
best_mlp = MLPClassifier(max_iter=200, random_state=42, **grid.best_params_)
score_without = cross_val_score(best_mlp, X_train_tfidf_res, y_train_res, cv=3, scoring='accuracy', n_jobs=1).mean()
score_with = grid.best_score_

print(f"  Sentiment Olmadan (Sadece Metin): %{score_without * 100:.2f}")
print(f"  Sentiment İle (Metin + Duygu):   %{score_with * 100:.2f}")
diff = (score_with - score_without) * 100
if diff > 0:
    print(f"  → Sentiment (duygu) özniteliklerinin eklenmesi %{diff:.2f} puan iyileştirme sağladı.")
else:
    print(f"  → Sentiment eklenmesi anlamlı bir fark yaratmadı ({diff:+.2f} puan).")

# 7. FINAL MODEL DEĞERLENDİRME (Temiz ve Dokunulmamış Test Seti ile)
print("\n--- FINAL MODEL DEĞERLENDİRME (Gerçekçi Performans) ---")
final_model = MLPClassifier(max_iter=300, random_state=42, **grid.best_params_)
final_model.fit(X_train_res, y_train_res)

y_pred = final_model.predict(X_test)
print(f"  Final Test Accuracy (Genel Doğruluk): %{accuracy_score(y_test, y_pred) * 100:.2f}")
print(classification_report(y_test, y_pred, target_names=['Gerçek (0)', 'Sahte (1)']))

# 8. RAPOR İÇİN GÜNCEL CONFUSION MATRIX -> outputs klasörüne gidiyor
print("\nRapor için Confusion Matrix grafiği üretiliyor...")
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Gerçek (0)', 'Sahte (1)'],
            yticklabels=['Gerçek (0)', 'Sahte (1)'])
plt.title('Final MLP Model - Confusion Matrix')
plt.ylabel('Gerçek Etiket')
plt.xlabel('Tahmin Edilen Etiket')
plt.tight_layout()

os.makedirs('../outputs', exist_ok=True)
plt.savefig('../outputs/final_mlp_confusion_matrix.png', dpi=150)
plt.show()
print("✓ Rapor grafiği '../outputs/final_mlp_confusion_matrix.png' olarak başarıyla kaydedildi.")