# 🖐️ Hand Gesture Virtual Mouse (El Hareketleri ile Sanal Mouse)

[![Turkish](https://img.shields.io/badge/Language-T%C3%BCrk%C3%A7e-red)](#t%C3%BCrk%C3%A7e)
[![English](https://img.shields.io/badge/Language-English-blue)](#english)

---

## Türkçe

Kamera görüntüsü üzerinden gerçek zamanlı el iskelet noktalarını (landmarks) tespit eden ve **özel eğitilmiş bir Makine Öğrenmesi (Machine Learning) / Derin Öğrenme modeli** kullanarak el hareketlerini sınıflandıran sanal fare projesidir. Toplanan özel veri seti ile eğitilen model, imleç hareketi ve temel fare komutlarını (sol tık, sağ tık, kaydırma, sürükleme) gerçek zamanlı olarak gerçekleştirir.

### 🎯 Desteklenen El Hareketleri ve Komutlar

| Sınıf ID | Hareket Etiketi | El Pozisyonu | Fare İşlevi |
| :--- | :--- | :--- | :--- |
| `0` | `Imlec_Basparmak` | Başparmak açık | İmleç hareketi |
| `1` | `Sol_Tik` | Başparmak + İşaret parmağı birleşik | Sol tıklama |
| `2` | `Sag_Tik` | Başparmak + Orta parmak birleşik | Sağ tıklama |
| `3` | `Scroll_V` | İşaret + Orta parmak açık (V işareti) | Sayfa kaydırma (Scroll) |
| `4` | `Surukle_Yumruk` | Tam yumruk | Sürükle ve bırak |
| `5` | `Duraklat_AcikEl` | 5 parmak açık | Kontrolü duraklatma |

### 📂 Proje Dosya Yapısı

* **`1_veri_topla.py`**: Kamera üzerinden özel el hareketi koordinatlarını toplayarak `el_veriseti.csv` veri setini oluşturur.
* **`2_model_egit.py`**: Toplanan veri seti üzerinde makine öğrenmesi/derin öğrenme modelini eğitir ve eğitilmiş ağırlıkları `el_modeli.pth` olarak kaydeder.
* **`3_ozel_el_mouse.py`**: Eğitilen özel modeli (`el_modeli.pth`) kullanarak gerçek zamanlı el hareketi tahmini ve fare kontrolü yapar.
* **`el_mouse.py`**: Temel kural tabanlı el takibi ve imleç kontrol modülü.
* **`hand_landmarker.task`**: MediaPipe el iskelet noktası (landmark) tespit modeli.
* **`requirements.txt`**: Projenin çalışması için gerekli Python kütüphaneleri.

### ⚙️ Kurulum ve Çalıştırma

1. **Depoyu bilgisayarınıza klonlayın:**
   ```bash
   git clone [https://github.com/mehmetyusufhayirli/El_Mouse_Projesi.git](https://github.com/mehmetyusufhayirli/El_Mouse_Projesi.git)
   cd El_Mouse_Projesi