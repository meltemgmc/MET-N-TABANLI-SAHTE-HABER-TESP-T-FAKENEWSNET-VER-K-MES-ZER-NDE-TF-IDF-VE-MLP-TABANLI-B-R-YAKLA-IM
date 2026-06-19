import pandas as pd
import re
import string
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 1. Metin Temizleme Fonksiyonu
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text)  # Birden fazla boşluğu teke indir
    return text.strip()

# 2. Yükle ve Etiketle (data klasöründen okunuyor)
pf_fake = pd.read_csv("../data/politifact_fake.csv");  pf_fake['label'] = 1
pf_real = pd.read_csv("../data/politifact_real.csv");   pf_real['label'] = 0
gc_fake = pd.read_csv("../data/gossipcop_fake.csv");    gc_fake['label'] = 1
gc_real = pd.read_csv("../data/gossipcop_real.csv");     gc_real['label'] = 0

# 3. Kaynak bilgisi ekle
pf_fake['source'] = 'politifact'
pf_real['source'] = 'politifact'
gc_fake['source'] = 'gossipcop'
gc_real['source'] = 'gossipcop'

# 4. Birleştir — sadece title ve label al
frames = [pf_fake, pf_real, gc_fake, gc_real]
main_df = pd.concat([f[['title', 'label', 'source']] for f in frames], ignore_index=True)

# 5. Temizlik
print("Temizlik başlıyor...")
main_df['clean_text'] = main_df['title'].apply(clean_text)

# Tekrarlı satırları kaldır
before_dedup = len(main_df)
main_df.drop_duplicates(subset=['clean_text'], inplace=True)

# Boş satırları kaldır
before_empty = len(main_df)
main_df = main_df[main_df['clean_text'].str.len() > 0].reset_index(drop=True)

print(f"--- İŞLEM SONUCU ---")
print(f"Başlangıç:           {before_dedup}")
print(f"Tekrar kaldırıldı:   {before_dedup - before_empty}")
print(f"Boş satır atıldı:    {before_empty - len(main_df)}")
print(f"Final veri sayısı:   {len(main_df)}")
print(f"\nSınıf Dağılımı:\n{main_df['label'].value_counts()}")
print(f"\nKaynak Dağılımı:\n{main_df['source'].value_counts()}")

# 6. Diske Kaydet — data klasörü
main_df.to_csv("../data/main_df_clean.csv", index=False)
print("\n✓ ../data/main_df_clean.csv kaydedildi.")
