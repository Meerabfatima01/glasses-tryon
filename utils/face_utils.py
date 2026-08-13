"""
Core computer vision logic for the Virtual Glasses Try-On app.

Pipeline:
1. MediaPipe Face Mesh detects 468 facial landmarks.
2. We use a handful of key landmarks (eye outer corners, nose bridge)
   to compute scale, rotation and position for the glasses overlay.
3. The glasses PNG (RGBA, transparent background) is rotated + scaled
   with OpenCV and alpha-blended onto the frame.
4. A simple geometric heuristic classifies the face shape.
"""

import cv2
import numpy as np
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

# Key landmark indices (MediaPipe Face Mesh topology)
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
NOSE_BRIDGE = 168
CHIN = 152
FOREHEAD = 10
LEFT_CHEEK = 234
RIGHT_CHEEK = 454
JAW_LEFT = 172
JAW_RIGHT = 397


class FaceMeshDetector:
    """Thin wrapper around MediaPipe Face Mesh for single-image / per-frame use."""

    def __init__(self, static_mode=True, max_faces=1, min_detection_confidence=0.5):
        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=static_mode,
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

    def get_landmarks(self, image_bgr):
        """Returns list of (x, y) pixel coords for all landmarks, or None if no face found."""
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return None
        landmarks = results.multi_face_landmarks[0].landmark
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        return pts

    def close(self):
        self.face_mesh.close()


def overlay_glasses(frame_bgr, glasses_rgba, landmarks, width_scale=2.35, y_offset_ratio=0.15):
    """
    Overlays glasses_rgba onto frame_bgr aligned to the detected face landmarks.

    width_scale: multiplier applied to the eye-to-eye distance to get final
                 glasses width (glasses are always a bit wider than the eyes).
    y_offset_ratio: fine-tune vertical position as a fraction of glasses height.
    """
    left_eye = np.array(landmarks[LEFT_EYE_OUTER], dtype=np.float64)
    right_eye = np.array(landmarks[RIGHT_EYE_OUTER], dtype=np.float64)
    nose_bridge = np.array(landmarks[NOSE_BRIDGE], dtype=np.float64)

    eye_dist = np.linalg.norm(right_eye - left_eye)
    target_width = eye_dist * width_scale

    gh, gw = glasses_rgba.shape[:2]
    scale = target_width / gw
    target_height = gh * scale

    angle_rad = np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])
    angle_deg = np.degrees(angle_rad)

    resized = cv2.resize(glasses_rgba, (int(target_width), int(target_height)), interpolation=cv2.INTER_AREA)

    rh, rw = resized.shape[:2]
    center = (rw // 2, rh // 2)
    rot_mat = cv2.getRotationMatrix2D(center, -angle_deg, 1.0)

    cos = abs(rot_mat[0, 0])
    sin = abs(rot_mat[0, 1])
    new_w = int(rh * sin + rw * cos)
    new_h = int(rh * cos + rw * sin)
    rot_mat[0, 2] += (new_w / 2) - center[0]
    rot_mat[1, 2] += (new_h / 2) - center[1]

    rotated = cv2.warpAffine(
        resized, rot_mat, (new_w, new_h),
        flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
    )

    anchor_x = int(nose_bridge[0] - new_w / 2)
    anchor_y = int(nose_bridge[1] - new_h / 2 + y_offset_ratio * new_h)

    return alpha_blend(frame_bgr, rotated, anchor_x, anchor_y)


def alpha_blend(background_bgr, overlay_rgba, x, y):
    """Alpha-blends overlay_rgba onto background_bgr at position (x, y). Handles edge clipping."""
    bh, bw = background_bgr.shape[:2]
    oh, ow = overlay_rgba.shape[:2]

    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + ow, bw), min(y + oh, bh)
    if x1 >= x2 or y1 >= y2:
        return background_bgr

    ox1, oy1 = x1 - x, y1 - y
    ox2, oy2 = ox1 + (x2 - x1), oy1 + (y2 - y1)

    overlay_crop = overlay_rgba[oy1:oy2, ox1:ox2]
    if overlay_crop.shape[2] < 4:
        return background_bgr

    alpha = overlay_crop[:, :, 3:4].astype(np.float32) / 255.0
    overlay_rgb = overlay_crop[:, :, :3].astype(np.float32)

    roi = background_bgr[y1:y2, x1:x2].astype(np.float32)
    blended = overlay_rgb * alpha + roi * (1 - alpha)
    background_bgr[y1:y2, x1:x2] = blended.astype(np.uint8)
    return background_bgr


def classify_face_shape(landmarks):
    """
    Very lightweight heuristic classifier (not deep-learning based).
    Uses ratios between face length, jaw width, and cheekbone width.
    """
    forehead = np.array(landmarks[FOREHEAD])
    chin = np.array(landmarks[CHIN])
    left_cheek = np.array(landmarks[LEFT_CHEEK])
    right_cheek = np.array(landmarks[RIGHT_CHEEK])
    jaw_left = np.array(landmarks[JAW_LEFT])
    jaw_right = np.array(landmarks[JAW_RIGHT])

    face_length = np.linalg.norm(forehead - chin)
    cheekbone_width = np.linalg.norm(left_cheek - right_cheek)
    jaw_width = np.linalg.norm(jaw_left - jaw_right)

    length_ratio = face_length / cheekbone_width
    jaw_ratio = jaw_width / cheekbone_width

    if length_ratio > 1.55:
        shape = "Oblong"
    elif jaw_ratio > 0.9 and length_ratio < 1.25:
        shape = "Square"
    elif length_ratio > 1.35 and jaw_ratio < 0.85:
        shape = "Oval"
    elif jaw_ratio < 0.75:
        shape = "Heart"
    else:
        shape = "Round"

    recommendations = {
        "Oblong": ["Round", "Oversized", "Cat-eye"],
        "Square": ["Round", "Aviator"],
        "Oval": ["Wayfarer", "Cat-eye", "Aviator", "Round"],
        "Heart": ["Aviator", "Round", "Rimless"],
        "Round": ["Wayfarer", "Square", "Cat-eye"],
    }
    return shape, recommendations.get(shape, [])