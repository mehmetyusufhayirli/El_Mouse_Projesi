import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# 1. Veri setini yükle
df = pd.read_csv("el_veriseti.csv")
X = df.iloc[:, 1:].values.astype(np.float32)  # 63 öznitelik
y = df.iloc[:, 0].values.astype(np.int64)     # Sınıf etiketleri (0-5)

print(f"Toplam ornek sayisi: {len(df)} | Sinif dagilimi:\n{df['etiket'].value_counts()}\n")

# %80 Eğitim, %20 Test olarak ayır (Stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)), batch_size=32, shuffle=True)
test_loader = DataLoader(TensorDataset(torch.tensor(X_test), torch.tensor(y_test)), batch_size=32)

# 2. Özel Yapay Sinir Ağı Mimarisi (MLP)
class ElHareketiAgi(nn.Module):
    def __init__(self, giris_boyutu=63, sinif_sayisi=6):
        super().__init__()
        self.ag = nn.Sequential(
            nn.Linear(giris_boyutu, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, sinif_sayisi)
        )

    def forward(self, x):
        return self.ag(x)

cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ElHareketiAgi().to(cihaz)

kriter = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 3. Eğitim Döngüsü
epoch_sayisi = 40
for epoch in range(1, epoch_sayisi + 1):
    model.train()
    toplam_kayip = 0.0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(cihaz), batch_y.to(cihaz)
        optimizer.zero_grad()
        cikti = model(batch_x)
        kayip = kriter(cikti, batch_y)
        kayip.backward()
        optimizer.step()
        toplam_kayip += kayip.item()

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch [{epoch}/{epoch_sayisi}] - Kayip (Loss): {toplam_kayip/len(train_loader):.4f}")

# 4. Test Değerlendirmesi (Hocaya sunacağın metrikler)
model.eval()
tum_tahminler, tum_gercekler = [], []
with torch.no_grad():
    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(cihaz)
        cikti = model(batch_x)
        tahminler = torch.argmax(cikti, dim=1).cpu().numpy()
        tum_tahminler.extend(tahminler)
        tum_gercekler.extend(batch_y.numpy())

print("\n=== SINIFLANDIRMA RAPORU (TEST SETI) ===")
print(classification_report(tum_gercekler, tum_tahminler))
print("=== HATA MATRISI (CONFUSION MATRIX) ===")
print(confusion_matrix(tum_gercekler, tum_tahminler))

# 5. Eğitilmiş modeli kaydet
torch.save(model.state_dict(), "el_modeli.pth")
print("\nModel basariyla 'el_modeli.pth' olarak kaydedildi!")