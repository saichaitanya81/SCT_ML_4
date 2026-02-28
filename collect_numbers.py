import cv2
import mediapipe as mp
import numpy as np
import os

DATA_DIR = "dataset"
os.makedirs(DATA_DIR, exist_ok=True)

number = input("Enter number (0-9): ")

gesture_path = os.path.join(DATA_DIR, number)
os.makedirs(gesture_path, exist_ok=True)

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            np.save(f"{gesture_path}/{count}.npy", landmarks)
            count += 1

    cv2.putText(frame, f"Collecting Number: {number} ({count})",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.imshow("Collecting Numbers", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()