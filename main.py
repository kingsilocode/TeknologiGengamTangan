import time
import math
import cv2
import mediapipe as mp
import pyautogui

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Setting
CAM_INDEX = 0
TRANSITION_COOLDOWN = 1.0  # detik antar aksi biar ga spam
OPEN_THRESHOLD = 1.3       # ambang telapak terbuka
FIST_THRESHOLD = 0.7       # ambang genggaman

def euclid(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def hand_openness(landmarks, w, h):
    """
    Menghitung 'openness' tangan:
    rata-rata jarak fingertip ke wrist dibanding jarak wrist-index_mcp.
    """
    WRIST = 0
    INDEX_MCP = 5
    tips = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky tips

    def to_px(lm):
        return (lm.x * w, lm.y * h)

    wrist = to_px(landmarks[WRIST])
    index_mcp = to_px(landmarks[INDEX_MCP])
    ref_dist = euclid(wrist, index_mcp)
    if ref_dist == 0:
        return 0

    dists = [euclid(to_px(landmarks[t]), wrist) for t in tips]
    avg = sum(dists)/len(dists)
    return avg/ref_dist

def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("Tidak bisa membuka kamera")
        return

    last_state = None   # "open" atau "fist"
    last_action_time = 0

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6) as hands:

        print("Gerakan:")
        print("👉 Open → Fist  = minimize semua jendela")
        print("👉 Fist → Open  = restore semua jendela")
        print("Tekan Q untuk keluar.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    openness = hand_openness(hand_landmarks.landmark, w, h)

                    state = None
                    if openness > OPEN_THRESHOLD:
                        state = "open"
                        cv2.putText(frame, "OPEN", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)
                    elif openness < FIST_THRESHOLD:
                        state = "fist"
                        cv2.putText(frame, "FIST", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
                    else:
                        cv2.putText(frame, "Partial", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,0), 2)

                    now = time.time()
                    if state and last_state and state != last_state and (now - last_action_time) > TRANSITION_COOLDOWN:
                        if last_state == "open" and state == "fist":
                            # minimize
                            pyautogui.hotkey('win', 'm')
                            print("👉 Transisi Open → Fist: MINIMIZE semua")
                            last_action_time = now
                        elif last_state == "fist" and state == "open":
                            # restore
                            pyautogui.hotkey('win', 'shift', 'm')
                            print("👉 Transisi Fist → Open: RESTORE semua")
                            last_action_time = now

                    if state:
                        last_state = state

            cv2.imshow("Gesture Control (Q untuk keluar)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
