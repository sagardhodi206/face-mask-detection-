import cv2
import mediapipe as mp
import numpy as np

# -------------------------------------------------------------
# 1. INITIALIZE MEDIAPIPE FACE MESH & OPENCV
# -------------------------------------------------------------
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=2,                 # Detect up to 2 faces
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# Open Webcam
cap = cv2.VideoCapture(0)

# Threshold for color difference between forehead skin and lower face
COLOR_DIFF_THRESHOLD = 30.0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Flip horizontally for a natural mirror view
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Convert BGR frame to RGB for MediaPipe processing
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            # Calculate full face bounding box coordinates
            x_coords = [int(lm.x * w) for lm in landmarks]
            y_coords = [int(lm.y * h) for lm in landmarks]
            x_min, x_max = max(0, min(x_coords)), min(w, max(x_coords))
            y_min, y_max = max(0, min(y_coords)), min(h, max(y_coords))

            # -------------------------------------------------------------
            # 2. EXTRACT REGIONS OF INTEREST (ROI)
            # -------------------------------------------------------------
            # Landmark 10: Forehead Center (Uncovered Skin Reference)
            fx, fy = int(landmarks[10].x * w), int(landmarks[10].y * h)

            # Landmark 164: Lower Face / Nose-Lip Region (Mask Zone)
            mx, my = int(landmarks[164].x * w), int(landmarks[164].y * h)

            # Define crop boundaries safely within image frame
            forehead_crop = frame[max(0, fy - 12):min(h, fy + 12), max(0, fx - 12):min(w, fx + 12)]
            mask_crop = frame[max(0, my - 18):min(h, my + 18), max(0, mx - 18):min(w, mx + 18)]

            has_mask = False

            if forehead_crop.size > 0 and mask_crop.size > 0:
                # Convert ROI patches to HSV color space
                forehead_hsv = cv2.cvtColor(forehead_crop, cv2.COLOR_BGR2HSV)
                mask_hsv = cv2.cvtColor(mask_crop, cv2.COLOR_BGR2HSV)

                # Calculate average HSV colors
                avg_forehead = np.mean(forehead_hsv, axis=(0, 1))
                avg_mask = np.mean(mask_hsv, axis=(0, 1))

                # Calculate Euclidean distance between forehead and lower face colors
                color_diff = np.linalg.norm(avg_forehead[:2] - avg_mask[:2])

                # If color/hue differs significantly, lower face is covered by a mask
                if color_diff > COLOR_DIFF_THRESHOLD:
                    has_mask = True

            # -------------------------------------------------------------
            # 3. DRAW UI BOUNDING BOX & STATUS TEXT
            # -------------------------------------------------------------
            if has_mask:
                label = "MASK DETECTED"
                color = (0, 255, 0)  # Green for Mask
            else:
                label = "NO MASK"
                color = (0, 0, 255)  # Red for No Mask

            # Draw face bounding box
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)

            # Draw status label box above face
            cv2.rectangle(frame, (x_min, y_min - 40), (x_min + 210, y_min), color, cv2.FILLED)
            cv2.putText(frame, label, (x_min + 10, y_min - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Draw ROI sampling markers
            cv2.circle(frame, (fx, fy), 4, (255, 255, 0), cv2.FILLED)
            cv2.circle(frame, (mx, my), 4, (0, 255, 255), cv2.FILLED)

    # Display video stream
    cv2.imshow("Face Mask Detector", frame)

    # Press 'q' to exit application
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()