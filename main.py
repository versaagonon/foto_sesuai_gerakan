import os
import cv2
import mediapipe as mp
import math
import numpy as np
import logging
import absl.logging
import imageio

# 🔇 Matikan semua log & warning
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
logging.getLogger("tensorflow").setLevel(logging.ERROR)
absl.logging.set_verbosity(absl.logging.ERROR)

# Inisialisasi mediapipe
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1)
face_mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True)

# Buka kamera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Gagal membuka kamera! Pastikan kamera terhubung dan tidak sedang digunakan oleh aplikasi lain.")
    exit()

def load_media(path):
    if not os.path.exists(path):
        return None
    if path.endswith('.mp4'):
        video_cap = cv2.VideoCapture(path)
        if not video_cap.isOpened():
            return None
        return {'type': 'video', 'cap': video_cap}
    elif path.endswith('.gif'):
        try:
            reader = imageio.get_reader(path)
            frames = [cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) for frame in reader]
            return {'type': 'gif', 'frames': frames, 'index': 0}
        except:
            return None
    else:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        return {'type': 'image', 'img': img} if img is not None else None
overlays = {
    'nunjuk': load_media('images/nunjuk.png'),
    'mikir': load_media('images/mikir.png'),
    'lidah': load_media('images/lidah.png'),
    'tutupmata': load_media('images/tutupmata.png'),
    'shock': load_media('images/shock.gif'),
    'diam': load_media('images/diam.png'),
    'bahlil': load_media('images/bahlil.png')
}

if any(v is None for v in overlays.values()):
    print("Gagal memuat beberapa media overlay! Pastikan file ada di folder yang sama.")
    exit()

while True:
    success, frame = cap.read()
    if not success:
        print("Gagal membaca frame dari kamera. Menutup program.")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    hands_result = hands.process(rgb)
    face_result = face_mesh.process(rgb)

    kondisi = "diam"
    target_pos_kiri = None
    target_pos_kanan = None

    if face_result.multi_face_landmarks:
        face_landmarks = face_result.multi_face_landmarks[0]
        lm = face_landmarks.landmark

        # Titik target diubah ke samping mulut (landmark 78 & 308)
        target_pos_kiri = (int(lm[78].x * w), int(lm[78].y * h))
        target_pos_kanan = (int(lm[308].x * w), int(lm[308].y * h))
        bibir_atas = (int(lm[13].x * w), int(lm[13].y * h))
        bibir_bawah = (int(lm[14].x * w), int(lm[14].y * h))

        # Deteksi mata tertutup
        mata_kiri_atas = (int(lm[159].x * w), int(lm[159].y * h))
        mata_kiri_bawah = (int(lm[145].x * w), int(lm[145].y * h))
        mata_kanan_atas = (int(lm[386].x * w), int(lm[386].y * h))
        mata_kanan_bawah = (int(lm[374].x * w), int(lm[374].y * h))

        jarak_mata_kiri = math.dist(mata_kiri_atas, mata_kiri_bawah)
        jarak_mata_kanan = math.dist(mata_kanan_atas, mata_kanan_bawah)

        if jarak_mata_kiri < 5 and jarak_mata_kanan < 5:
            kondisi = "tutupmata"

        jarak_mulut = math.dist(bibir_atas, bibir_bawah)
        if jarak_mulut > 20:
            x1, y1 = max(bibir_atas[0]-10, 0), max(bibir_atas[1]-10, 0)
            x2, y2 = min(bibir_bawah[0]+10, w), min(bibir_bawah[1]+10, h)
            mouth_roi = frame[y1:y2, x1:x2]

            if mouth_roi.size > 0:
                hsv = cv2.cvtColor(mouth_roi, cv2.COLOR_BGR2HSV)
                # Rentang warna untuk mendeteksi lidah (merah/pink)
                # Rentang Hue diperlebar lagi, Saturation/Value floor diturunkan lagi
                lower_red1 = np.array([0, 30, 30])
                upper_red1 = np.array([25, 255, 255])
                mask1 = cv2.inRange(hsv, lower_red1, upper_red1)

                lower_red2 = np.array([155, 30, 30])
                upper_red2 = np.array([180, 255, 255])
                mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

                # Gabungkan kedua hasil mask
                mask = cv2.add(mask1, mask2)

                red_ratio = cv2.countNonZero(mask) / mask.size

                if red_ratio > 0.15:
                    kondisi = "lidah"

    if hands_result.multi_hand_landmarks:
        for handLms in hands_result.multi_hand_landmarks:
            lm = handLms.landmark
            x_t, y_t = int(lm[8].x * w), int(lm[8].y * h)
            x_m, y_m = int(lm[5].x * w), int(lm[5].y * h)

            # Hitung jumlah jari yang terangkat
            finger_tips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky
            finger_pips = [6, 10, 14, 18]
            thumb_tip = 4
            thumb_ip = 2

            count = 0
            # Thumb
            if lm[thumb_tip].x < lm[thumb_ip].x:  # Asumsi tangan kanan, thumb ke kiri
                count += 1
            # Other fingers
            for tip, pip in zip(finger_tips, finger_pips):
                if lm[tip].y < lm[pip].y:
                    count += 1

            # Logika baru untuk gestur
            if count == 3:
                kondisi = "bahlil"
            # Cek gestur 'mikir' sebelum 'nunjuk' dan periksa kedua sisi wajah
            elif target_pos_kiri and (math.dist((x_t, y_t), target_pos_kiri) < 50 or math.dist((x_t, y_t), target_pos_kanan) < 50):
                kondisi = "mikir"
            elif y_t < y_m - 40:  # Jari telunjuk di atas pangkalnya (menunjuk)
                kondisi = "nunjuk"
            elif face_result.multi_face_landmarks and y_t < face_result.multi_face_landmarks[0].landmark[10].y * h - 20:
                kondisi = "shock"
            # Hapus `if` yang berlebihan untuk `mikir` karena sudah ditangani di atas
            # if target_pos_kiri and target_pos_kanan:
            #     jarak_kiri = math.dist((x_t, y_t), target_pos_kiri)
            #     jarak_kanan = math.dist((x_t, y_t), target_pos_kanan)
            #     if jarak_kiri < 35 or jarak_kanan < 35:
            #         kondisi = "mikir"

            # mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
    overlay_media = overlays.get(kondisi, overlays['diam'])
    panel_w = int(w * 0.75)
    panel_h = h

    dark_panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)

    if overlay_media['type'] == 'image':
        overlay_img = overlay_media['img']
        resized_overlay = cv2.resize(overlay_img, (panel_w, panel_h))
        if resized_overlay.shape[2] == 4:
            alpha_mask = resized_overlay[:, :, 3] / 255.0
            bgr_channels = resized_overlay[:, :, :3]

            inv_alpha_mask = 1.0 - alpha_mask
            for c in range(3):
                dark_panel[:, :, c] = (bgr_channels[:, :, c] * alpha_mask + dark_panel[:, :, c] * inv_alpha_mask)
        else:
            dark_panel = cv2.resize(resized_overlay, (panel_w, panel_h))
    elif overlay_media['type'] == 'gif':
        frames = overlay_media['frames']
        current_frame = frames[overlay_media['index']]
        resized_frame = cv2.resize(current_frame, (panel_w, panel_h))
        dark_panel = resized_frame
        overlay_media['index'] = (overlay_media['index'] + 1) % len(frames)

    elif overlay_media['type'] == 'video':
        ret, video_frame = overlay_media['cap'].read()
        if ret:
            resized_video = cv2.resize(video_frame, (panel_w, panel_h))
            dark_panel = resized_video
        else:
            # Jika video selesai, ulang dari awal
            overlay_media['cap'].set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, video_frame = overlay_media['cap'].read()
            if ret:
                resized_video = cv2.resize(video_frame, (panel_w, panel_h))
                dark_panel = resized_video

    cv2.putText(frame, f"Kondisi: {kondisi}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    if hands_result.multi_hand_landmarks:
        for handLms in hands_result.multi_hand_landmarks:
            lm = handLms.landmark
            x_t, y_t = int(lm[8].x * w), int(lm[8].y * h)
            cv2.putText(frame, f"Jari: ({x_t}, {y_t})", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if target_pos_kiri and target_pos_kanan:
        cv2.putText(frame, f"Target L: {target_pos_kiri}, R: {target_pos_kanan}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    combined = cv2.hconcat([frame, dark_panel])

    scale_factor = 1.5
    width = int(combined.shape[1] * scale_factor)
    height = int(combined.shape[0] * scale_factor)

    bigger_combined = cv2.resize(combined, (width, height), interpolation=cv2.INTER_LINEAR)

    cv2.imshow("Deteksi Gerakan", bigger_combined)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
