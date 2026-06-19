import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
# PassiveAggressiveClassifier yerine SGDClassifier import ediyoruz
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 1. Veri Yükleme (data klasöründen)
main_df = pd.read_csv("../data/main_df_clean.csv")
print(f"Yüklenen veri: {len(main_df)} satır")

X = main_df['clean_text'].fillna("")
y = main_df['label']

# 2. Train/Test Split 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Eğitim: {len(X_train)}, Test: {len(X_test)}")

# 3. TF-IDF Vektörleştirme

tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7, max_features=5000)
tfidf_train = tfidf_vectorizer.fit_transform(X_train)
tfidf_test  = tfidf_vectorizer.transform(X_test)

# 4. Model Eğitimi 

model = SGDClassifier(
    loss='hinge',          # Passive-Aggressive mantığı için hinge loss
    penalty='l2',
    learning_rate='optimal',
    max_iter=3000,         # Yakınsama (ConvergenceWarning) hatasını önlemek için artırıldı
    tol=1e-3,              # Erken durma toleransı
    class_weight='balanced', # Sahte(1) sınıfının düşük performansını (imbalance) çözmek için
    random_state=42
)
model.fit(tfidf_train, y_train)

# 5. Tahmin ve Değerlendirme
y_pred = model.predict(tfidf_test)
score = accuracy_score(y_test, y_pred)
print(f"\nModel Doğruluk Oranı (Accuracy): %{score*100:.2f}")

# Confusion Matrix -> outputs klasörüne gidiyor
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Gerçek (0)', 'Sahte (1)'],
            yticklabels=['Gerçek (0)', 'Sahte (1)'])
plt.ylabel('Gerçek Etiket')
plt.xlabel('Tahmin Edilen Etiket')
plt.title('Confusion Matrix')
plt.tight_layout()

# Eğer outputs klasörü yoksa için otomatik oluşturma adımı
os.makedirs('../outputs', exist_ok=True)
plt.savefig('../outputs/confusion_matrix.png', dpi=150)
plt.show()

# 6. Detaylı Sınıflandırma Raporu
print("\n--- DETAYLI SINIFLANDIRMA RAPORU ---")
print(classification_report(y_test, y_pred, target_names=['Gerçek (0)', 'Sahte (1)']))

# 7. Model ve Vectorizer'ı kaydet -> models klasörüne gidiyor
# Klasör kontrolü
os.makedirs('../models', exist_ok=True)
joblib.dump(model, '../models/pac_model.pkl') 
joblib.dump(tfidf_vectorizer, '../models/tfidf_vectorizer.pkl')
print("\n✓ Model ve vectorizer ../models/ klasörüne kaydedildi.")
