import cv2
import dlib
import numpy as np
import pyautogui
import sys
import time

# Ustawienia
CONSEC_FRAMES = 2
CALIBRATION_TIME = 5  # Czas trwania każdego etapu kalibracji w sekundach

# Inicjalizacja dlib
detector = dlib.get_frontal_face_detector()
try:
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
except RuntimeError:
    print("BŁĄD: Brak pliku 'shape_predictor_68_face_landmarks.dat' w folderze projektu!")
    sys.exit()


def calculate_ear(eye_points):
    A = np.linalg.norm(eye_points[1] - eye_points[5])
    B = np.linalg.norm(eye_points[2] - eye_points[4])
    C = np.linalg.norm(eye_points[0] - eye_points[3])
    return (A + B) / (2.0 * C)


def get_eye_coords(landmarks, points):
    return np.array([(landmarks.part(point).x, landmarks.part(point).y) for point in points])


pyautogui.FAILSAFE = True
cap = cv2.VideoCapture(0)


def kalibruj_etap(cap, detector, predictor, czas, komunikat1, komunikat2, kolor_tekstu):
    """Pomocnicza funkcja do zbierania danych z kamery przez określony czas."""
    left_values, right_values = [], []
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret: break

        czas_miniony = time.time() - start_time
        czas_pozostaly = max(0, czas - czas_miniony)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        # Komunikaty na ekranie
        cv2.putText(frame, komunikat1, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, kolor_tekstu, 2)
        cv2.putText(frame, komunikat2, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Koniec za: {czas_pozostaly:.1f} s", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255),
                    2)

        for face in faces:
            landmarks = predictor(gray, face)
            left_eye_pts = get_eye_coords(landmarks, range(36, 42))
            right_eye_pts = get_eye_coords(landmarks, range(42, 48))

            left_values.append(calculate_ear(left_eye_pts))
            right_values.append(calculate_ear(right_eye_pts))

            cv2.polylines(frame, [left_eye_pts], True, (0, 255, 0), 1)
            cv2.polylines(frame, [right_eye_pts], True, (0, 255, 0), 1)

        cv2.imshow("Eye Tracker - KALIBRACJA", frame)
        cv2.waitKey(1)

        if czas_miniony >= czas: break

    return left_values, right_values


def zaawansowana_kalibracja(cap, detector, predictor):
    print("\n--- ROZPOCZĘCIE KALIBRACJI ---")

    # ETAP 1: Oczy otwarte
    print("ETAP 1: Patrz naturalnie w kamerę i NIE MRUGAJ.")
    open_l, open_r = kalibruj_etap(
        cap, detector, predictor, CALIBRATION_TIME,
        "ETAP 1: OCZY OTWARTE", "Patrz naturalnie i NIE MRUGAJ", (0, 255, 0)
    )

    # Przejście
    for i in range(3, 0, -1):
        print(f"Przygotuj się na mruganie za... {i}")
        time.sleep(1)

    # ETAP 2: Oczy zamknięte / mruganie
    print("ETAP 2: Mrugnij powoli kilka razy.")
    closed_l, closed_r = kalibruj_etap(
        cap, detector, predictor, CALIBRATION_TIME,
        "ETAP 2: MRUGANIE", "Mrugnij mocno i powoli 3 razy!", (0, 0, 255)
    )

    if not open_l or not closed_l:
        print("Nie wykryto twarzy. Wczytuję ustawienia awaryjne.")
        return 0.20, 0.20, 0.035

    # Obliczenia:
    # 1. Średnia dla otwartego oka
    avg_open_l = np.mean(open_l)
    avg_open_r = np.mean(open_r)

    # 2. Dla zamkniętego oka bierzemy "5 percentyl" (czyli odrzucamy szumy i bierzemy wartości najniższe - moment pełnego zamknięcia)
    min_closed_l = np.percentile(closed_l, 5)
    min_closed_r = np.percentile(closed_r, 5)

    # 3. IDEALNY PRÓG to dokładnie środek między okiem otwartym a zamkniętym
    thresh_l = (avg_open_l + min_closed_l) / 2.0
    thresh_r = (avg_open_r + min_closed_r) / 2.0

    # 4. Próg asymetrii (ile różnicy między oczami to u Ciebie niezależne mrugnięcie)
    dynamic_wink_diff = abs(avg_open_l - min_closed_l) * 0.4

    print("\n✅ KALIBRACJA ZAKOŃCZONA!")
    print(f"Lewe oko: Otwarte {avg_open_l:.3f} | Zamknięte {min_closed_l:.3f} -> PRÓG: {thresh_l:.3f}")
    print(f"Prawe oko: Otwarte {avg_open_r:.3f} | Zamknięte {min_closed_r:.3f} -> PRÓG: {thresh_r:.3f}")
    print(f"Dynamiczny próg asymetrii: {dynamic_wink_diff:.3f}\n")

    time.sleep(2)
    return thresh_l, thresh_r, dynamic_wink_diff


# ==========================================
# 1. URUCHOMIENIE NOWEJ KALIBRACJI
# ==========================================
LEFT_THRESHOLD, RIGHT_THRESHOLD, WINK_DIFF_THRESHOLD = zaawansowana_kalibracja(cap, detector, predictor)

# ==========================================
# 2. GŁÓWNA PĘTLA PROGRAMU
# ==========================================
left_waiting = right_waiting = both_waiting = False
left_counter = right_counter = both_counter = 0

print("--- STEROWANIE AKTYWNE ---")

while True:
    ret, frame = cap.read()
    if not ret: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    for face in faces:
        landmarks = predictor(gray, face)

        left_eye_pts = get_eye_coords(landmarks, range(36, 42))
        right_eye_pts = get_eye_coords(landmarks, range(42, 48))

        left_ear = calculate_ear(left_eye_pts)
        right_ear = calculate_ear(right_eye_pts)

        ear_diff = abs(left_ear - right_ear)

        # 1. Sprawdzamy asymetrię (jedno oko mruga)
        if ear_diff > WINK_DIFF_THRESHOLD:
            if left_ear < right_ear and left_ear < LEFT_THRESHOLD:
                left_counter += 1
                right_counter = both_counter = 0
                if left_counter >= CONSEC_FRAMES and not left_waiting:
                    print(f">>> LEWE OKO (LPM)")
                    pyautogui.click(button='left')
                    left_waiting = True

            elif right_ear < left_ear and right_ear < RIGHT_THRESHOLD:
                right_counter += 1
                left_counter = both_counter = 0
                if right_counter >= CONSEC_FRAMES and not right_waiting:
                    print(f">>> PRAWE OKO (PPM)")
                    pyautogui.click(button='right')
                    right_waiting = True

        # 2. Sprawdzamy czy OBA są zamknięte
        elif left_ear < LEFT_THRESHOLD and right_ear < RIGHT_THRESHOLD:
            both_counter += 1
            left_counter = right_counter = 0
            if both_counter >= CONSEC_FRAMES and not both_waiting:
                print(f">>> OBA OCZY (ENTER)")
                pyautogui.press('enter')
                both_waiting = True

        # 3. RESET
        else:
            left_counter = right_counter = both_counter = 0
            left_waiting = right_waiting = both_waiting = False

        # Kolorowe wskaźniki na ekranie
        col_l = (0, 0, 255) if left_ear < LEFT_THRESHOLD else (0, 255, 0)
        col_r = (0, 0, 255) if right_ear < RIGHT_THRESHOLD else (0, 255, 0)

        cv2.putText(frame, f"L: {left_ear:.2f} / {LEFT_THRESHOLD:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col_l,
                    2)
        cv2.putText(frame, f"R: {right_ear:.2f} / {RIGHT_THRESHOLD:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    col_r, 2)
        cv2.putText(frame, f"Diff: {ear_diff:.3f} / {WINK_DIFF_THRESHOLD:.3f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 0), 2)

    cv2.imshow("Eye Tracker - Gotowy", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()