import pandas as pd
import os

def print_stats(name, df):
    print(f"--- {name} ---")
    print(f"Örnek Sayısı: {len(df)}")
    print(f"Sütunlar: {list(df.columns)}")
    print(f"Boş (null) değerler:\n{df.isnull().sum()}")
    print(f"Tekrar eden satır: {df.duplicated().sum()}")
    print("-" * 40)

# Çalışma dizinini script'in bulunduğu yere ayarla
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 1. FakeNewsNet Yükleme (Veriler data klasöründen okunuyor)
pf_fake = pd.read_csv("../data/politifact_fake.csv")
pf_real = pd.read_csv("../data/politifact_real.csv")
gc_fake = pd.read_csv("../data/gossipcop_fake.csv")
gc_real = pd.read_csv("../data/gossipcop_real.csv")

print_stats("Politifact Fake", pf_fake)
print_stats("Politifact Real", pf_real)
print_stats("Gossipcop Fake", gc_fake)
print_stats("Gossipcop Real", gc_real)

# Genel Özet
print("=== GENEL ÖZET ===")
print(f"Toplam Sahte: {len(pf_fake) + len(gc_fake)}")
print(f"Toplam Gerçek: {len(pf_real) + len(gc_real)}")
print(f"Toplam Veri:   {len(pf_fake) + len(pf_real) + len(gc_fake) + len(gc_real)}")
