from constants import LEFT_EYE, RIGHT_EYE
from utils import draw_eye, find_distance
from constants import LEFT_EYE, RIGHT_EYE, UPPER_LIP, LOWER_LIP

import cv2
import mediapipe as mp
import time
import os
import numpy as np
import pygame

pygame.mixer.init()
pygame.mixer.music.load("alarm.wav")

# MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Drawing
mp_drawing = mp.solutions.drawing_utils

drawing_spec = mp_drawing.DrawingSpec(
    color=(0, 255, 0),
    thickness=1,
    circle_radius=1
)

# Webcam
cap = cv2.VideoCapture(0)
if not os.path.exists("screenshots"):
    os.makedirs("screenshots")

# FPS
pTime = time.time()

# Blink Variables
blink_count = 0
blink_detected = False

eye_closed_start = None
driver_status = "ALERT"

# Default values (VERY IMPORTANT)
head_pose = "NO FACE"
mouth_status = "CLOSED"
eye_status = "OPEN"

mouth_open_start = None
yawn_status = "NO"


while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=drawing_spec,
                connection_drawing_spec=drawing_spec
            )
            h, w, _ = frame.shape

            image_points = np.array([
                (face_landmarks.landmark[1].x * w, face_landmarks.landmark[1].y * h),     # nose
                (face_landmarks.landmark[33].x * w, face_landmarks.landmark[33].y * h),    # left eye
                (face_landmarks.landmark[263].x * w, face_landmarks.landmark[263].y * h),  # right eye
                (face_landmarks.landmark[61].x * w, face_landmarks.landmark[61].y * h),    # left mouth
                (face_landmarks.landmark[291].x * w, face_landmarks.landmark[291].y * h),  # right mouth
                (face_landmarks.landmark[199].x * w, face_landmarks.landmark[199].y * h)   # chin
                ], dtype="double")

            model_points = np.array([
                (0.0, 0.0, 0.0),        # nose
                (-30.0, -30.0, -30.0),  # left eye
                (30.0, -30.0, -30.0),   # right eye
                (-25.0, 30.0, -30.0),   # mouth left
                (25.0, 30.0, -30.0),    # mouth right
                (0.0, 60.0, -30.0)      # chin
            ])
            #camera matrix
            focal_length = w
            center = (w / 2, h / 2)

            camera_matrix = np.array([
    [focal_length, 0, center[0]],
    [0, focal_length, center[1]],
    [0, 0, 1]
], dtype="double")
            #solve pose
            dist_coeffs = np.zeros((4,1))

            success, rotation_vector, translation_vector = cv2.solvePnP(
    model_points,
    image_points,
    camera_matrix,
    dist_coeffs
)
            #get direction of head pose
            rmat, _ = cv2.Rodrigues(rotation_vector)
            angles = cv2.RQDecomp3x3(rmat)[0]

            x = angles[0]
            y = angles[1]

            if y < -15:
                head_pose = "LEFT"
            elif y > 15:
                head_pose = "RIGHT"
            elif x < -15:
                head_pose = "DOWN"
            elif x > 15:
                head_pose = "UP"
            else:
                head_pose = "FORWARD"
            # Draw Eye Points
            draw_eye(frame, face_landmarks, LEFT_EYE)
            draw_eye(frame, face_landmarks, RIGHT_EYE)

            # Eye Distance
            left_eye_distance = find_distance(
                159,
                145,
                face_landmarks,
                frame
        )
            right_eye_distance = find_distance(
            386,
            374,
            face_landmarks,
            frame
        )
            eye_distance = (left_eye_distance + right_eye_distance) / 2
            
            BLINK_THRESHOLD = 7

            if eye_distance < BLINK_THRESHOLD:
                eye_status = "CLOSED"

                if not blink_detected:
                    blink_count += 1
                    blink_detected = True

            else:
                eye_status = "OPEN"
                blink_detected = False
            mouth_distance = find_distance(
            UPPER_LIP,
            LOWER_LIP,
            face_landmarks,
            frame
        )
            
            
            
            if mouth_distance > 12:
                mouth_status = "OPEN"

                if mouth_open_start is None:
                    mouth_open_start = time.time()

                mouth_open_time = time.time() - mouth_open_start

                if mouth_open_time >= 2:
                    yawn_status = "YES"

            else:
                mouth_status = "CLOSED"
                mouth_open_start = None
                yawn_status = "NO"
            eye_distance = (left_eye_distance + right_eye_distance) / 2
            # Blink Logic
            
            THRESHOLD = 7   # Adjust if needed

            if eye_distance > THRESHOLD:
                eye_status = "OPEN"
                eye_closed_start = None
                driver_status = "ALERT"

    # Stop alarm when eyes are open
                pygame.mixer.music.stop()

            else:
                eye_status = "CLOSED"

                if eye_closed_start is None:
                    eye_closed_start = time.time()

                closed_time = time.time() - eye_closed_start

                if closed_time >= 2:
                    driver_status = "DROWSY"
                    filename = f"screenshots/drowsy_{int(time.time())}.png"
                    cv2.imwrite(filename, frame)

        # Play alarm only once
                    if not pygame.mixer.music.get_busy():
                        pygame.mixer.music.play(-1)
            cv2.putText(
                frame,
                f"Mouth : {mouth_status}",
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 255),
                2
        )
            

    # FPS
    cTime = time.time()
    fps = int(1 / (cTime - pTime))
    pTime = cTime

    # UI
    cv2.putText(
        frame,
        f"FPS : {fps}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Eye : {eye_status}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    closed_time_display = 0

    if eye_closed_start is not None:
        closed_time_display = round(time.time() - eye_closed_start, 1)

    cv2.putText(
    frame,
    f"Eyes Closed : {closed_time_display}s",
    (20, 240),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0,255,255),
    2
)
    
    color = (0,255,0)

    if driver_status == "DROWSY":
        color = (0,0,255)

    cv2.putText(
    frame,
    f"Driver : {driver_status}",
    (20,280),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    color,
    2
)

    cv2.putText(
        frame,
        f"Blinks : {blink_count}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
    frame,
    f"Head : {head_pose}",
    (20, 200),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 255),
    2
)
    cv2.putText(
    frame,
    f"Yawn : {yawn_status}",
    (20,320),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0,165,255),
    2
)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):

        filename = f"screenshots/img_{int(time.time())}.png"
        cv2.imwrite(filename, frame)

        print("Screenshot Saved:", filename)

    cv2.imshow("AI Driver Drowsiness Detection System", frame)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()