import pandas as pd
import re
import string
import numpy as np
from textblob import TextBlob
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier 
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score
import scipy.sparse as sp
import matplotlib.pyplot as plt
import os

# Çalışma dizinini script'in bulunduğu yere ayarla
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 1. VERİ YÜKLEME (data klasöründen)
print("Veriler yükleniyor...")
pf_fake = pd.read_csv("../data/politifact_fake.csv");  pf_fake['label'] = 1
pf_real = pd.read_csv("../data/politifact_real.csv");   pf_real['label'] = 0  
gc_fake = pd.read_csv("../data/gossipcop_fake.csv");    gc_fake['label'] = 1  
gc_real = pd.read_csv("../data/gossipcop_real.csv");     gc_real['label'] = 0

df = pd.concat([pf_fake, pf_real, gc_fake, gc_real], ignore_index=True)

# 2. FEATURE ENGINEERING & TEMİZLİK
print("Özellik çıkarımı ve temizlik...")

def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text)  
    return text.strip()

df['clean_text'] = df['title'].apply(clean_text)
df = df[df['clean_text'].str.len() > 0].reset_index(drop=True)

print("Sentiment skorları hesaplanıyor...")
df['sentiment'] = df['clean_text'].apply(lambda x: TextBlob(x).sentiment.polarity)

# 3. VEKTÖRLEŞTİRME & BÖLME
y = df['label']
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X_tfidf = tfidf.fit_transform(df['clean_text'])

X_sentiment = df['sentiment'].values.reshape(-1, 1)
X_final = sp.hstack((X_tfidf, X_sentiment))

# Veri sızıntısını önlemek için önce bölüyoruz
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y, test_size=0.2, random_state=42, stratify=y
)

# 4. SMOTE ENTEGRASYONU (Sadece Eğitim Setine)
try:
    from imblearn.over_sampling import SMOTE
    print("Sınıf dengesizliği EĞİTİM SETİNDE SMOTE ile gideriliyor...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print(f"  Orijinal Eğitim: {X_train.shape[0]} -> SMOTE Sonrası Dengelenmiş Eğitim: {X_train_res.shape[0]}")
except ImportError:
    print("⚠ imbalanced-learn kütüphanesi bulunamadı! Yedek olarak ham eğitim verisi kullanılacak.")
    X_train_res, y_train_res = X_train, y_train

# 5. MODEL KARŞILAŞTIRMASI (Dengelenmiş Veriyle Eğitim)
print("\nModeller eğitiliyor...")
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "SGD (Temel Model)":   SGDClassifier(loss='hinge', penalty='l2', max_iter=3000, tol=1e-3, random_state=42),
    "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=42),
}

results = []
for name, model in models.items():
    print(f"   Eğitiliyor: {name}...")
    # Modeller SMOTE'lu veriyle eğitiliyor
    model.fit(X_train_res, y_train_res)
    # Doğal dağılımdaki izole test setiyle tahmin yapılıyor
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    results.append({"Model": name, "Accuracy": f"{acc:.4f}", "F1-Score": f"{f1:.4f}"})

results_df = pd.DataFrame(results)
print("\n--- MODEL KARŞILAŞTIRMA SONUCU (SMOTE ENTEGRELİ) ---")
print(results_df.to_string(index=False))

# 6. Karşılaştırma Grafiğinin Güncellenmesi
fig, ax = plt.subplots(figsize=(8, 5))
res_plot = pd.DataFrame(results)
res_plot['Accuracy'] = res_plot['Accuracy'].astype(float)
res_plot['F1-Score'] = res_plot['F1-Score'].astype(float)
x = range(len(res_plot))
ax.bar([i - 0.15 for i in x], res_plot['Accuracy'], 0.3, label='Accuracy')
ax.bar([i + 0.15 for i in x], res_plot['F1-Score'], 0.3, label='F1-Score')
ax.set_xticks(list(x))
ax.set_xticklabels(res_plot['Model'], rotation=15, ha='right')
ax.set_ylim(0.5, 1.0)
ax.set_ylabel('Skor')
ax.set_title('Model Karşılaştırma (SMOTE Sonrası)')
ax.legend()
plt.tight_layout()

os.makedirs('../outputs', exist_ok=True)
plt.savefig('../outputs/model_comparison.png', dpi=150)
plt.show()
print("\n✓ Yeni grafik '../outputs/model_comparison.png' adıyla kaydedildi.")
