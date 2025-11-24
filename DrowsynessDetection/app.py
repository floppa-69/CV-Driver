import cv2
import numpy as np
import mediapipe as mp
import time
from pygame import mixer
from utils import calculate_avg_ear, denormalize_coords
import os

#############################
# Constants & Setup
#############################

EAR_THRESHOLD = 0.25
CONSECUTIVE_FRAMES = 15

# Landmarks indices
chosen_left_eye_idxs = [362, 385, 387, 263, 373, 380]
chosen_right_eye_idxs = [33, 160, 158, 133, 153, 144]
all_chosen_eye_idxs = chosen_left_eye_idxs + chosen_right_eye_idxs

# Mediapipe face mesh setup
mp_facemesh = mp.solutions.face_mesh

def run_drowsiness_detection():
    # Initialize Mixer for Audio
    try:
        mixer.init()
        # Adjusted path logic: Looks in "../media/" first, falls back to local folder
        sound_path = os.path.join('..', 'media', 'alarm.mp3')
        if not os.path.exists(sound_path):
            # Fallback: try looking in the same directory
            sound_path = "alarm.mp3"
        
        if os.path.exists(sound_path):
            alarm_sound = mixer.Sound(sound_path)
            sound_loaded = True
        else:
            print(f"Warning: 'alarm.mp3' not found at {sound_path}. Audio alert disabled.")
            sound_loaded = False
            alarm_sound = None
    except Exception as e:
        print(f"Audio init error: {e}")
        sound_loaded = False
        alarm_sound = None

    # State variables
    frame_count = 0
    status = "AWAKE"
    alert_triggered = False

    # Start video capture
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    # Window setup
    window_name = "Drowsiness Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("Starting detection... Press 'q' to quit.")

    with mp_facemesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True, 
        min_detection_confidence=0.5, 
        min_tracking_confidence=0.5
    ) as face_mesh:
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame.")
                break

            imgH, imgW, _ = frame.shape
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Process frame for face landmarks
            results = face_mesh.process(frame_rgb)
            
            # Default color (Green for safe)
            color = (0, 255, 0) 

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    landmarks = face_landmarks.landmark
                    
                    # Calculate EAR using utility function
                    avg_ear, _ = calculate_avg_ear(
                        landmarks, 
                        chosen_left_eye_idxs, 
                        chosen_right_eye_idxs, 
                        imgW, 
                        imgH
                    )

                    # --- Logic Check ---
                    if avg_ear < EAR_THRESHOLD:
                        frame_count += 1
                        
                        if frame_count >= CONSECUTIVE_FRAMES:
                            status = "DROWSY"
                            color = (0, 0, 255)  # Red
                            
                            if not alert_triggered:
                                alert_triggered = True
                                if sound_loaded:
                                    alarm_sound.play(-1) # Loop sound
                    else:
                        frame_count = 0
                        status = "AWAKE"
                        color = (0, 255, 0)  # Green
                        
                        if alert_triggered:
                            alert_triggered = False
                            if sound_loaded:
                                alarm_sound.stop()

                    # --- Drawing ---
                    # 1. Status Text
                    cv2.putText(frame, f"EAR: {avg_ear:.2f}", (30, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(frame, f"Status: {status}", (30, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                    # 2. Alert Banner if Drowsy
                    if status == "DROWSY":
                        cv2.rectangle(frame, (0, imgH // 2 - 50), 
                                      (imgW, imgH // 2 + 50), 
                                      (0, 0, 255), -1)
                        cv2.putText(frame, "ALERT: DROWSY!", 
                                    (imgW // 2 - 150, imgH // 2 + 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, 
                                    (255, 255, 255), 3)

                    # 3. Eye Landmarks
                    for idx in all_chosen_eye_idxs:
                        landmark = landmarks[idx]
                        coord = denormalize_coords(landmark.x, landmark.y, imgW, imgH)
                        if coord:
                            cv2.circle(frame, coord, 2, color, -1)

            # Show the frame
            cv2.imshow(window_name, frame)

            # Exit on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    if sound_loaded:
        alarm_sound.stop()
        mixer.quit()

if __name__ == "__main__":
    run_drowsiness_detection()
