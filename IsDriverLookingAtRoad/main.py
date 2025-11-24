import cv2
import mediapipe as mp
import numpy as np
import time

# --- CONFIGURATION ---
SMOOTHING_FACTOR = 0.6  # 0.0 to 1.0 (Higher = smoother but more lag)
EYE_SENSITIVITY = 1.5   # Multiplier for eye movement impact
CALIBRATION_FRAMES = 60 # Frames to capture baseline

class DriverMonitor:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True, # CRITICAL: Enables Iris landmarks
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )
        
        self.calibrated = False
        self.calibration_buffer = []
        self.baseline_yaw = 0
        self.baseline_pitch = 0
        
        # Smoothing state
        self.curr_yaw = 0
        self.curr_pitch = 0

    def get_gaze_ratio(self, eye_points, facial_landmarks):
        # Extract points
        # Eye corners: [left, right, top, bottom]
        left = np.array([facial_landmarks[eye_points[0]].x, facial_landmarks[eye_points[0]].y])
        right = np.array([facial_landmarks[eye_points[1]].x, facial_landmarks[eye_points[1]].y])
        top = np.array([facial_landmarks[eye_points[2]].x, facial_landmarks[eye_points[2]].y])
        bottom = np.array([facial_landmarks[eye_points[3]].x, facial_landmarks[eye_points[3]].y])
        
        # Iris center
        iris = np.array([facial_landmarks[eye_points[4]].x, facial_landmarks[eye_points[4]].y])
        
        # Dimensions
        eye_width = np.linalg.norm(right - left)
        eye_height = np.linalg.norm(bottom - top)
        
        if eye_width == 0 or eye_height == 0: return 0, 0

        # Normalized Iris Position (0.5 is center)
        # Horizontal: < 0.5 is Right (from camera view), > 0.5 is Left
        # Vertical: < 0.5 is Up, > 0.5 is Down
        
        # Project iris onto the horizontal vector
        eye_vec = right - left
        iris_vec = iris - left
        proj = np.dot(iris_vec, eye_vec) / (np.linalg.norm(eye_vec) ** 2)
        x_ratio = proj
        
        # Project iris onto vertical vector
        eye_vec_v = bottom - top
        iris_vec_v = iris - top
        proj_v = np.dot(iris_vec_v, eye_vec_v) / (np.linalg.norm(eye_vec_v) ** 2)
        y_ratio = proj_v
        
        return x_ratio, y_ratio

    def process_frame(self, image):
        img_h, img_w, _ = image.shape
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)

        if not results.multi_face_landmarks:
            return image, "NO DRIVER"

        face_landmarks = results.multi_face_landmarks[0].landmark
        
        # --- 1. HEAD POSE ESTIMATION (PnP) ---
        # 3D Model Points (Generic Face)
        face_3d = []
        face_2d = []
        
        # Nose(1), Chin(152), Left Eye(33), Right Eye(263), Mouth Left(61), Mouth Right(291)
        points_idx = [1, 152, 33, 263, 61, 291]
        
        for idx in points_idx:
            lm = face_landmarks[idx]
            x, y = int(lm.x * img_w), int(lm.y * img_h)
            face_2d.append([x, y])
            face_3d.append([x, y, lm.z])

        face_2d = np.array(face_2d, dtype=np.float64)
        face_3d = np.array(face_3d, dtype=np.float64)

        focal_length = 1 * img_w
        cam_matrix = np.array([[focal_length, 0, img_h / 2],
                               [0, focal_length, img_w / 2],
                               [0, 0, 1]])
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_coeffs)
        rmat, jac = cv2.Rodrigues(rot_vec)
        angles, mtxR, mtxQ, Qx, Qy, Qz = cv2.RQDecomp3x3(rmat)

        # Raw Head Angles
        head_pitch = angles[0] * 360
        head_yaw = angles[1] * 360

        # --- 2. IRIS TRACKING ---
        # Left Eye: [33, 133, 159, 145, 468] (L, R, T, B, Iris)
        # Right Eye: [362, 263, 386, 374, 473]
        left_x, left_y = self.get_gaze_ratio([33, 133, 159, 145, 468], face_landmarks)
        right_x, right_y = self.get_gaze_ratio([362, 263, 386, 374, 473], face_landmarks)
        
        # Average Gaze Ratios (Center is ~0.5)
        avg_gaze_x = (left_x + right_x) / 2
        avg_gaze_y = (left_y + right_y) / 2

        # Convert Gaze Ratio to approximate degrees offset
        # This is an approximation: 0.5 deviation ~ 30 degrees
        eye_yaw_offset = (avg_gaze_x - 0.5) * 60 * EYE_SENSITIVITY
        eye_pitch_offset = (avg_gaze_y - 0.5) * 40 * EYE_SENSITIVITY # Eyes don't move as much vertically

        # --- 3. FUSION & CALIBRATION ---
        
        # Combined Angle = Head + Eyes
        total_yaw = head_yaw + eye_yaw_offset
        total_pitch = head_pitch + eye_pitch_offset

        # Calibration Routine
        if not self.calibrated:
            self.calibration_buffer.append((total_yaw, total_pitch))
            cv2.putText(image, f"CALIBRATING... {len(self.calibration_buffer)}/{CALIBRATION_FRAMES}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            if len(self.calibration_buffer) >= CALIBRATION_FRAMES:
                # Calculate average "Road" position
                buf = np.array(self.calibration_buffer)
                self.baseline_yaw = np.mean(buf[:, 0])
                self.baseline_pitch = np.mean(buf[:, 1])
                self.calibrated = True
            return image, "CALIBRATING"

        # Normalize to Baseline
        rel_yaw = total_yaw - self.baseline_yaw
        rel_pitch = total_pitch - self.baseline_pitch

        # --- 4. SMOOTHING (Low Pass Filter) ---
        self.curr_yaw = (SMOOTHING_FACTOR * self.curr_yaw) + ((1 - SMOOTHING_FACTOR) * rel_yaw)
        self.curr_pitch = (SMOOTHING_FACTOR * self.curr_pitch) + ((1 - SMOOTHING_FACTOR) * rel_pitch)

        # --- 5. CLASSIFICATION ---
        status = "ON ROAD"
        color = (0, 255, 0)

        # Tighter thresholds for "precise" detection
        if self.curr_yaw < -12: 
            status = "LOOKING LEFT" # Driver right side; <0 is usually left
            color = (0, 0, 255)
        elif self.curr_yaw > 12: 
            status = "LOOKING RIGHT"
            color = (0, 0, 255)
        elif self.curr_pitch < -10:
            status = "LOOKING DOWN"
            color = (0, 0, 255)
        elif self.curr_pitch > 10:
            status = "LOOKING UP"
            color = (0, 255, 255)

        # --- VISUALIZATION ---
        # Project Nose
        nose_pt = (int(face_2d[0][0]), int(face_2d[0][1]))
        
        # Draw Gaze Vector
        gaze_len = 100
        # We use the RELATIVE angles to draw the line, showing where they look relative to road
        end_pt = (
            int(nose_pt[0] + (self.curr_yaw * 4)), 
            int(nose_pt[1] - (self.curr_pitch * 4))
        )
        
        cv2.line(image, nose_pt, end_pt, color, 3)
        cv2.circle(image, end_pt, 5, (255,0,255), -1)
        
        cv2.putText(image, f"Status: {status}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(image, f"Y: {self.curr_yaw:.1f} | P: {self.curr_pitch:.1f}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        return image, status

# --- MAIN LOOP ---
cap = cv2.VideoCapture(0)
monitor = DriverMonitor()

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    
    # Flip for selfie view (mirror effect)
    frame = cv2.flip(frame, 1)
    
    frame, status = monitor.process_frame(frame)
    
    cv2.imshow('Advanced Driver Monitor', frame)
    
    if cv2.waitKey(5) & 0xFF == 27: # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
