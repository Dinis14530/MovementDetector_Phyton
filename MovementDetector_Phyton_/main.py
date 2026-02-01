import cv2
import mediapipe as mp
import time
import math
from pathlib import Path
import vlc

# CONFIGURAÇÃO
VIDEO_PATH = Path("./assets/skyrim-skeleton.mp4").resolve()
HIT_DISTANCE = 0.22
MIN_HITS_PER_SEC = 1
HIT_WINDOW = 1.5

def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def main():
    if not VIDEO_PATH.exists():
        print("Vídeo não encontrado:", VIDEO_PATH)
        return

    # MediaPipe Holistic
    mp_holistic = mp.solutions.holistic
    holistic = mp_holistic.Holistic(min_detection_confidence=0.5,
                                    min_tracking_confidence=0.5)

    # Webcam
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Não foi possível abrir a webcam")
        return

    # VLC player
    player = vlc.MediaPlayer(str(VIDEO_PATH))
    video_playing = False

    # Detecção de batidas
    hit_times = []
    hand_inside = False

    while True:
        ret, frame = cam.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb_frame)
        now = time.time()

        # DETEÇÃO DE BATIDAS NO PEITO
        hand_detected = False
        if results.pose_landmarks:
            ls = results.pose_landmarks.landmark[mp_holistic.PoseLandmark.LEFT_SHOULDER]
            rs = results.pose_landmarks.landmark[mp_holistic.PoseLandmark.RIGHT_SHOULDER]
            chest = ((ls.x + rs.x)/2, (ls.y + rs.y)/2)

            # Checa mão esquerda
            if results.left_hand_landmarks:
                wrist = results.left_hand_landmarks.landmark[mp_holistic.HandLandmark.WRIST]
                hand = (wrist.x, wrist.y)
                d = distance(hand, chest)
                hand_detected = True
            # Checa mão direita se esquerda não está detectada
            elif results.right_hand_landmarks:
                wrist = results.right_hand_landmarks.landmark[mp_holistic.HandLandmark.WRIST]
                hand = (wrist.x, wrist.y)
                d = distance(hand, chest)
                hand_detected = True

            if hand_detected:
                if d < HIT_DISTANCE and not hand_inside:
                    hit_times.append(now)
                    hand_inside = True
                elif d >= HIT_DISTANCE:
                    hand_inside = False

            hit_times = [t for t in hit_times if now - t <= HIT_WINDOW]
        else:
            hit_times.clear()
            hand_inside = False

        # Ativa vídeo se houver batidas suficientes
        active = len(hit_times) >= MIN_HITS_PER_SEC

        # CONTROLO DO VÍDEO VLC LOOP
        if active:
            if not video_playing:
                player.play()
                time.sleep(0.1)
                video_playing = True
            else:
                if not player.is_playing():
                    player.stop()
                    time.sleep(0.05)
                    player.play()
        else:
            if video_playing:
                player.stop()
                video_playing = False

        # Mostrar apenas a webcam (sem overlay)
        cv2.imshow("Webcam", frame)
        if cv2.waitKey(1) == 27:
            break

    if video_playing:
        player.stop()
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
