import cv2
import math


def draw_eye(frame, landmarks, eye_points):

    h, w, _ = frame.shape

    for point in eye_points:

        landmark = landmarks.landmark[point]

        x = int(landmark.x * w)
        y = int(landmark.y * h)

        cv2.circle(frame, (x, y), 2, (255, 0, 0), -1)


def find_distance(p1, p2, landmarks, frame):

    h, w, _ = frame.shape

    x1 = int(landmarks.landmark[p1].x * w)
    y1 = int(landmarks.landmark[p1].y * h)

    x2 = int(landmarks.landmark[p2].x * w)
    y2 = int(landmarks.landmark[p2].y * h)

    return math.hypot(x2 - x1, y2 - y1)