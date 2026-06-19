import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# data klasöründen temiz veriyi yükle
main_df = pd.read_csv("../data/main_df_clean.csv")
print(f"Yüklenen veri: {len(main_df)} satır")

# Kelime sayısı hesapla
main_df['word_count'] = main_df['clean_text'].apply(lambda x: len(str(x).split()))

# 1. Grafik: Haber Uzunluk Dağılımı (Histogram) 
plt.figure(figsize=(10, 6))
sns.histplot(data=main_df, x='word_count', hue='label', bins=50, kde=True, element="step")
plt.title('Haber Başlıklarının Kelime Sayısı Dağılımı (Gerçek vs Sahte)')
plt.xlabel('Kelime Sayısı')
plt.ylabel('Frekans')
plt.legend(labels=['Gerçek (0)', 'Sahte (1)'])
plt.tight_layout()
plt.savefig('../outputs/length_dist.png', dpi=150)
plt.show()

# 2. WordCloud — Sahte Haberler 
fake_text = " ".join(main_df.loc[main_df['label'] == 1, 'clean_text'].dropna())
if fake_text.strip():
    wc_fake = WordCloud(width=800, height=400, background_color='black', colormap='Reds').generate(fake_text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wc_fake, interpolation='bilinear')
    plt.axis('off')
    plt.title('Sahte Haberlerde En Çok Geçen Kelimeler')
    plt.savefig('../outputs/wordcloud_fake.png', dpi=150)
    plt.show()

# 3. WordCloud — Gerçek Haberler 
real_text = " ".join(main_df.loc[main_df['label'] == 0, 'clean_text'].dropna())
if real_text.strip():
    wc_real = WordCloud(width=800, height=400, background_color='white', colormap='Blues').generate(real_text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wc_real, interpolation='bilinear')
    plt.axis('off')
    plt.title('Gerçek Haberlerde En Çok Geçen Kelimeler')
    plt.savefig('../outputs/wordcloud_real.png', dpi=150)
    plt.show()

# 4. Ek: Sınıf dağılımı bar chart 
plt.figure(figsize=(6, 4))
main_df['label'].value_counts().plot(kind='bar', color=['steelblue', 'tomato'])
plt.xticks([0, 1], ['Gerçek (0)', 'Sahte (1)'], rotation=0)
plt.title('Sınıf Dağılımı')
plt.ylabel('Örnek Sayısı')
plt.tight_layout()
plt.savefig('../outputs/class_distribution.png', dpi=150)
plt.show()

print("✓ Grafikler ../outputs/ klasörüne kaydedildi.")
