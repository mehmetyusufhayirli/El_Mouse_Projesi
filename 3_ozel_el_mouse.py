import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import torch
import torch.nn as nn
import pyautogui
import time

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

SINIF_ISIMLERI = [
    "Imlec_Basparmak",
    "Sol_Tik",
    "Sag_Tik",
    "Scroll_V",
    "Surukle_Yumruk",
    "Duraklat_AcikEl"
]

# Eğittiğimiz ağ ile birebir aynı mimari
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

# Model ağırlıklarını yükle
model = ElHareketiAgi()
model.load_state_dict(torch.load("el_modeli.pth", map_location="cpu"))
model.eval()

# MediaPipe kurulumu
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

def koordinatlari_normalize_et(lm):
    koordinatlar = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
    merkezlenmis = koordinatlar - koordinatlar[0]
    maks_mesafe = np.max(np.linalg.norm(merkezlenmis, axis=1))
    if maks_mesafe > 0:
        merkezlenmis /= maks_mesafe
    return merkezlenmis.flatten()

ekran_genislik, ekran_yukseklik = pyautogui.size()
cap = cv2.VideoCapture(0)

yumusatma = 5
onceki_x, onceki_y = 0, 0
cerceve_payi = 100
son_tiklama = 0
surukleme_aktif = False
onceki_scroll_y = None

while True:
    basarili, frame = cap.read()
    if not basarili:
        # Kamera anlık boş kare döndürürse programı kapatma, sonraki kareyi bekle
        cv2.waitKey(10)
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    sonuclar = detector.detect(mp_image)

    cv2.rectangle(frame, (cerceve_payi, cerceve_payi), (w - cerceve_payi, h - cerceve_payi), (255, 0, 255), 2)
    ekran_yazisi = "El Bekleniyor..."

    if sonuclar.hand_landmarks:
        lm = sonuclar.hand_landmarks[0]
        oznitelikler = koordinatlari_normalize_et(lm)

        # PyTorch modeli ile tahmin yap
        with torch.no_grad():
            girdi = torch.tensor(oznitelikler).unsqueeze(0)
            cikti = model(girdi)
            olasiliklar = torch.softmax(cikti, dim=1)
            guven, tahmin_id = torch.max(olasiliklar, dim=1)
            sinif_id = tahmin_id.item()
            guven_skoru = guven.item()

        bx, by = int(lm[4].x * w), int(lm[4].y * h)    # Başparmak
        ix, iy = int(lm[8].x * w), int(lm[8].y * h)    # İşaret
        ox, oy = int(lm[12].x * w), int(lm[12].y * h)  # Orta
        suanki_zaman = time.time()

        if guven_skoru > 0.80:  # En az %80 eminse komutu uygula
            sinif_adi = SINIF_ISIMLERI[sinif_id]
            ekran_yazisi = f"AI Tahmini: {sinif_adi} (%{guven_skoru*100:.1f})"

            # 0: Başparmak İmleç
            if sinif_id == 0:
                onceki_scroll_y = None
                if surukleme_aktif:
                    pyautogui.mouseUp()
                    surukleme_aktif = False
                hedef_x = max(0, min(ekran_genislik - 1, (bx - cerceve_payi) * ekran_genislik / (w - 2 * cerceve_payi)))
                hedef_y = max(0, min(ekran_yukseklik - 1, (by - cerceve_payi) * ekran_yukseklik / (h - 2 * cerceve_payi)))
                suanki_x = onceki_x + (hedef_x - onceki_x) / yumusatma
                suanki_y = onceki_y + (hedef_y - onceki_y) / yumusatma
                pyautogui.moveTo(suanki_x, suanki_y)
                onceki_x, onceki_y = suanki_x, suanki_y
                cv2.circle(frame, (bx, by), 10, (0, 255, 0), cv2.FILLED)

            # 1: Sol Tık
            elif sinif_id == 1:
                if suanki_zaman - son_tiklama > 0.45:
                    pyautogui.click()
                    son_tiklama = suanki_zaman

            # 2: Sağ Tık
            elif sinif_id == 2:
                if suanki_zaman - son_tiklama > 0.45:
                    pyautogui.rightClick()
                    son_tiklama = suanki_zaman

            # 3: Scroll
            elif sinif_id == 3:
                orta_y = (iy + oy) // 2
                if onceki_scroll_y is not None:
                    fark = onceki_scroll_y - orta_y
                    if abs(fark) > 4:
                        pyautogui.scroll(int(fark * 3))
                onceki_scroll_y = orta_y

            # 4: Sürükle & Bırak
            elif sinif_id == 4:
                if not surukleme_aktif:
                    pyautogui.mouseDown()
                    surukleme_aktif = True
                hedef_x = max(0, min(ekran_genislik - 1, (bx - cerceve_payi) * ekran_genislik / (w - 2 * cerceve_payi)))
                hedef_y = max(0, min(ekran_yukseklik - 1, (by - cerceve_payi) * ekran_yukseklik / (h - 2 * cerceve_payi)))
                suanki_x = onceki_x + (hedef_x - onceki_x) / yumusatma
                suanki_y = onceki_y + (hedef_y - onceki_y) / yumusatma
                pyautogui.moveTo(suanki_x, suanki_y)
                onceki_x, onceki_y = suanki_x, suanki_y

            # 5: Duraklat
            elif sinif_id == 5:
                onceki_scroll_y = None
                if surukleme_aktif:
                    pyautogui.mouseUp()
                    surukleme_aktif = False

    cv2.rectangle(frame, (0, 0), (w, 45), (25, 25, 25), cv2.FILLED)
    cv2.putText(frame, ekran_yazisi, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
    cv2.imshow("3. Asama: Ozel Egitilmis AI El Mouse (Cikis: Q)", frame)
    cv2.setWindowProperty("3. Asama: Ozel Egitilmis AI El Mouse (Cikis: Q)", cv2.WND_PROP_TOPMOST, 1)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

if surukleme_aktif:
    pyautogui.mouseUp()
cap.release()
cv2.destroyAllWindows()