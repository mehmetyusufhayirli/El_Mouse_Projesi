import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import urllib.request
import os
import math
import time

# Ekran köşelerine gidince programın kapanmasını önler
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

# Model dosyası yoksa otomatik indir
model_yolu = "hand_landmarker.task"
if not os.path.exists(model_yolu):
    print("El algılama modeli indiriliyor...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_yolu)

ekran_genislik, ekran_yukseklik = pyautogui.size()

# MediaPipe HandLandmarker ayarları
base_options = python.BaseOptions(model_asset_path=model_yolu)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

EL_BAGLANTILARI = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

cap = cv2.VideoCapture(0)

# Hareket ve zamanlama ayarları
yumusatma = 5
onceki_x, onceki_y = 0, 0
cerceve_payi = 100

son_tiklama_zamani = 0
tiklama_bekleme = 0.45

surukleme_aktif = False
onceki_scroll_y = None

def parmak_durumlari(lm):
    """Hangi parmakların açık (1) veya kapalı (0) olduğunu döndürür: [Baş, İşaret, Orta, Yüzük, Serçe]"""
    parmaklar = []

    # Başparmak açıklığı (Serçe parmak köküne olan mesafeye göre - sağ ve sol el uyumlu)
    bas_uc_mesafe = math.hypot(lm[4].x - lm[17].x, lm[4].y - lm[17].y)
    bas_bogum_mesafe = math.hypot(lm[3].x - lm[17].x, lm[3].y - lm[17].y)
    parmaklar.append(1 if bas_uc_mesafe > bas_bogum_mesafe else 0)

    # Diğer 4 parmak (uç nokta orta boğumdan yukarıdaysa açıktır)
    uclar = [8, 12, 16, 20]
    bogumlar = [6, 10, 14, 18]
    for uc, bogum in zip(uclar, bogumlar):
        parmaklar.append(1 if lm[uc].y < lm[bogum].y else 0)

    return parmaklar

def imlec_tasi(hedef_x_ham, hedef_y_ham, w, h):
    global onceki_x, onceki_y
    hedef_x = max(0, min(ekran_genislik - 1, (hedef_x_ham - cerceve_payi) * ekran_genislik / (w - 2 * cerceve_payi)))
    hedef_y = max(0, min(ekran_yukseklik - 1, (hedef_y_ham - cerceve_payi) * ekran_yukseklik / (h - 2 * cerceve_payi)))
    suanki_x = onceki_x + (hedef_x - onceki_x) / yumusatma
    suanki_y = onceki_y + (hedef_y - onceki_y) / yumusatma
    pyautogui.moveTo(suanki_x, suanki_y)
    onceki_x, onceki_y = suanki_x, suanki_y

while True:
    basarili, frame = cap.read()
    if not basarili:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    sonuclar = detector.detect(mp_image)

    # Aktif kontrol çerçevesi
    cv2.rectangle(
        frame,
        (cerceve_payi, cerceve_payi),
        (w - cerceve_payi, h - cerceve_payi),
        (255, 0, 255),
        2
    )

    aktif_komut = "El Bekleniyor..."
    komut_rengi = (200, 200, 200)

    if sonuclar.hand_landmarks:
        lm = sonuclar.hand_landmarks[0]

        # El iskeletini çiz
        for baslangic, bitis in EL_BAGLANTILARI:
            p1 = (int(lm[baslangic].x * w), int(lm[baslangic].y * h))
            p2 = (int(lm[bitis].x * w), int(lm[bitis].y * h))
            cv2.line(frame, p1, p2, (180, 180, 180), 2)

        parmaklar = parmak_durumlari(lm)
        # parmaklar: [0: Başparmak, 1: İşaret, 2: Orta, 3: Yüzük, 4: Serçe]

        # Parmak uçlarının piksel koordinatları
        bx, by = int(lm[4].x * w), int(lm[4].y * h)    # Başparmak (İmleç)
        ix, iy = int(lm[8].x * w), int(lm[8].y * h)    # İşaret
        ox, oy = int(lm[12].x * w), int(lm[12].y * h)  # Orta
        yx, yy = int(lm[16].x * w), int(lm[16].y * h)  # Yüzük

        suanki_zaman = time.time()

        # 1. DURAKLATMA MODU: 5 parmak açık
        if parmaklar == [1, 1, 1, 1, 1]:
            aktif_komut = "MOD: DURAKLATILDI (5 Parmak Acik)"
            komut_rengi = (0, 255, 255)
            onceki_scroll_y = None
            if surukleme_aktif:
                pyautogui.mouseUp()
                surukleme_aktif = False

        # 2. KAYDIRMA (SCROLL) MODU: İşaret ve Orta parmak açık, Yüzük ve Serçe kapalı
        elif parmaklar[1] == 1 and parmaklar[2] == 1 and parmaklar[3] == 0 and parmaklar[4] == 0:
            aktif_komut = "MOD: SAYFA KAYDIRMA (Isaret + Orta)"
            komut_rengi = (255, 255, 0)
            if surukleme_aktif:
                pyautogui.mouseUp()
                surukleme_aktif = False

            # İki parmağın orta noktasını takip et
            orta_nokta_x = (ix + ox) // 2
            orta_nokta_y = (iy + oy) // 2
            cv2.circle(frame, (ix, iy), 10, (255, 255, 0), cv2.FILLED)
            cv2.circle(frame, (ox, oy), 10, (255, 255, 0), cv2.FILLED)
            cv2.line(frame, (ix, iy), (ox, oy), (255, 255, 0), 2)

            if onceki_scroll_y is not None:
                fark_y = onceki_scroll_y - orta_nokta_y
                if abs(fark_y) > 4:
                    pyautogui.scroll(int(fark_y * 3))
            onceki_scroll_y = orta_nokta_y

        # 3. SÜRÜKLE VE BIRAK MODU: Tam yumruk (başparmak dahil tüm parmaklar kapalı)
        elif parmaklar == [0, 0, 0, 0, 0]:
            aktif_komut = "MOD: SURUKLE & BIRAK (Tam Yumruk)"
            komut_rengi = (0, 165, 255)
            onceki_scroll_y = None

            if not surukleme_aktif:
                pyautogui.mouseDown()
                surukleme_aktif = True

            cv2.circle(frame, (bx, by), 12, (0, 165, 255), cv2.FILLED)
            imlec_tasi(bx, by, w, h)

        # 4. BAŞPARMAK İMLEÇ + TIKLAMA MODU
        else:
            onceki_scroll_y = None
            if surukleme_aktif:
                pyautogui.mouseUp()
                surukleme_aktif = False

            # İmleci başparmak ucuna (bx, by) göre hareket ettir
            imlec_tasi(bx, by, w, h)

            aktif_komut = "MOD: BASPARMAK IMLEC"
            komut_rengi = (0, 255, 0)
            cv2.circle(frame, (bx, by), 11, (0, 255, 0), cv2.FILLED)

            # Başparmak ile diğer parmak uçları arasındaki mesafeler
            mesafe_sol = math.hypot(ix - bx, iy - by)
            mesafe_sag = math.hypot(ox - bx, oy - by)
            mesafe_cift = math.hypot(yx - bx, yy - by)

            # Sol Tık: Başparmak + İşaret
            if mesafe_sol < 32:
                aktif_komut = "KOMUT: SOL TIK!"
                komut_rengi = (0, 0, 255)
                cv2.circle(frame, (bx, by), 14, (0, 0, 255), cv2.FILLED)
                if suanki_zaman - son_tiklama_zamani > tiklama_bekleme:
                    pyautogui.click()
                    son_tiklama_zamani = suanki_zaman

            # Sağ Tık: Başparmak + Orta
            elif mesafe_sag < 32:
                aktif_komut = "KOMUT: SAG TIK!"
                komut_rengi = (255, 0, 0)
                cv2.circle(frame, (bx, by), 14, (255, 0, 0), cv2.FILLED)
                if suanki_zaman - son_tiklama_zamani > tiklama_bekleme:
                    pyautogui.rightClick()
                    son_tiklama_zamani = suanki_zaman

            # Çift Tık: Başparmak + Yüzük
            elif mesafe_cift < 32:
                aktif_komut = "KOMUT: CIFT TIK!"
                komut_rengi = (255, 0, 255)
                cv2.circle(frame, (bx, by), 14, (255, 0, 255), cv2.FILLED)
                if suanki_zaman - son_tiklama_zamani > tiklama_bekleme:
                    pyautogui.doubleClick()
                    son_tiklama_zamani = suanki_zaman

    # Üst bilgi paneli (HUD)
    cv2.rectangle(frame, (0, 0), (w, 45), (30, 30, 30), cv2.FILLED)
    cv2.putText(frame, aktif_komut, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, komut_rengi, 2)

    cv2.imshow("Basparmak El Mouse Kontrolu (Cikis: Q)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

if surukleme_aktif:
    pyautogui.mouseUp()
cap.release()
cv2.destroyAllWindows()