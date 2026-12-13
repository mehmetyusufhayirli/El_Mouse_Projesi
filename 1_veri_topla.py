import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import csv
import os

# Sınıf tanımları (Klavyeden basılacak tuş -> Sınıf Adı)
SINIFLAR = {
    0: "Imlec_Basparmak",   # Başparmak açık, imleç hareketi
    1: "Sol_Tik",           # Başparmak + İşaret parmağı birleşik
    2: "Sag_Tik",           # Başparmak + Orta parmak birleşik
    3: "Scroll_V",          # İşaret + Orta parmak açık (V işareti)
    4: "Surukle_Yumruk",    # Tam yumruk
    5: "Duraklat_AcikEl"    # 5 parmak açık
}

CSV_DOSYASI = "el_veriseti.csv"

# MediaPipe kurulumu
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

def koordinatlari_normalize_et(lm):
    """21 eklem noktasını bileğe (0. nokta) göre merkezler ve [-1, 1] aralığına ölçekler."""
    koordinatlar = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
    bilek = koordinatlar[0]
    merkezlenmis = koordinatlar - bilek  # Bileği (0,0,0) orijinine taşı
    maks_mesafe = np.max(np.linalg.norm(merkezlenmis, axis=1))
    if maks_mesafe > 0:
        merkezlenmis /= maks_mesafe      # El büyüklüğünden/uzaklığından bağımsız yap
    return merkezlenmis.flatten()        # 21x3 = 63 boyutlu vektör

# CSV dosyası yoksa başlık satırını oluştur
if not os.path.exists(CSV_DOSYASI):
    with open(CSV_DOSYASI, mode="w", newline="") as f:
        yazici = csv.writer(f)
        baslik = ["etiket"] + [f"f_{i}" for i in range(63)]
        yazici.writerow(baslik)

cap = cv2.VideoCapture(0)
kayit_sayaci = {k: 0 for k in SINIFLAR}

print("=== VERI TOPLAMA BASLADI ===")
print("Kameraya hareketi gosterirken ilgili rakam tusuna (0-5) basili tutun. Cikis: Q")

while True:
    basarili, frame = cap.read()
    if not basarili:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    sonuclar = detector.detect(mp_image)

    tus = cv2.waitKey(1) & 0xFF
    if tus == ord('q'):
        break

    durum_metni = "Hareket yapip 0-5 tuslarina basili tutun"

    if sonuclar.hand_landmarks:
        lm = sonuclar.hand_landmarks[0]
        for p in lm:
            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 5, (0, 255, 0), cv2.FILLED)

        # 0 ile 5 arası bir tuşa basıldıysa veriyqqi kaydet
        if ord('0') <= tus <= ord('5'):
            sinif_id = tus - ord('0')
            oznitelikler = koordinatlari_normalize_et(lm)

            with open(CSV_DOSYASI, mode="a", newline="") as f:
                yazici = csv.writer(f)
                yazici.writerow([sinif_id] + oznitelikler.tolist())

            kayit_sayaci[sinif_id] += 1
            durum_metni = f"KAYDEDILIYOR -> [{sinif_id}] {SINIFLAR[sinif_id]} ({kayit_sayaci[sinif_id]})"

    # Ekrana bilgi ve sayaçları yazdır
    cv2.rectangle(frame, (0, 0), (w, 40), (20, 20, 20), cv2.FILLED)
    cv2.putText(frame, durum_metni, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    y_pos = 70
    for k, ad in SINIFLAR.items():
        cv2.putText(frame, f"[{k}] {ad}: {kayit_sayaci[k]} ornek", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        y_pos += 25

    cv2.imshow("1. Asama: Veri Seti Toplama", frame)

cap.release()
cv2.destroyAllWindows()
print("Toplanan toplam ornek sayilari:", kayit_sayaci)