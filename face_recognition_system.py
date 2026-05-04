# -*- coding: utf-8 -*-
"""
=============================================================================
  Face Detection & Recognition System
  Author: AI Engineer
  Description: Real-time face detection and recognition using webcam input
               with attendance logging, FPS display, and unknown face saving.
=============================================================================
"""

import cv2
import face_recognition
import numpy as np
import os
import csv
import time
import logging
from datetime import datetime
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
#  Constants & Configuration
# ─────────────────────────────────────────────────────────────────────────────
DATASET_DIR      = "dataset"           # Root folder for known faces
ATTENDANCE_FILE  = "attendance.csv"    # CSV log file
UNKNOWN_DIR      = "unknown_faces"     # Folder for saving unknown faces
LOG_DIR          = "logs"              # Folder for application logs
FRAME_SCALE      = 0.5                 # Resize factor for faster processing
PROCESS_EVERY_N  = 2                   # Process every N-th frame (frame skip)
ATTENDANCE_COOLDOWN = 60               # Seconds before re-logging same person
MATCH_TOLERANCE  = 0.50               # Lower = stricter matching (0.0–1.0)
UNKNOWN_SAVE_COOLDOWN = 10             # Seconds before saving another unknown

# Colours (BGR format for OpenCV)
COLOR_KNOWN    = (0, 220, 100)         # Green for recognised faces
COLOR_UNKNOWN  = (0, 80, 220)          # Red-ish for unknown faces
COLOR_TEXT_BG  = (20, 20, 20)         # Dark background behind name label
COLOR_FPS      = (255, 220, 0)        # Cyan for FPS counter

# ─────────────────────────────────────────────────────────────────────────────
#  Logging Setup
# ─────────────────────────────────────────────────────────────────────────────
Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
log_filename = os.path.join(LOG_DIR, f"system_{datetime.now().strftime('%Y%m%d')}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  1. load_images()
#     Walks the dataset folder and returns raw images + labels.
# ─────────────────────────────────────────────────────────────────────────────
def load_images(dataset_path: str) -> tuple[list, list]:
    """
    Load all images from the dataset directory.

    Expected folder structure:
        dataset/
            PersonName/
                img1.jpg
                img2.png
                ...

    Returns:
        images (list[np.ndarray]): List of loaded BGR images.
        labels (list[str]):        Corresponding person names.
    """
    images: list = []
    labels: list = []

    if not os.path.exists(dataset_path):
        logger.warning(f"Dataset folder '{dataset_path}' not found. "
                       "Starting with no known faces.")
        return images, labels

    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for person_name in os.listdir(dataset_path):
        person_dir = os.path.join(dataset_path, person_name)
        if not os.path.isdir(person_dir):
            continue  # Skip stray files

        for img_file in os.listdir(person_dir):
            ext = Path(img_file).suffix.lower()
            if ext not in supported_exts:
                continue

            img_path = os.path.join(person_dir, img_file)
            try:
                img = cv2.imread(img_path)
                if img is None:
                    raise ValueError("cv2.imread returned None")
                images.append(img)
                labels.append(person_name)
                logger.info(f"Loaded: {img_path}  →  '{person_name}'")
            except Exception as exc:
                logger.error(f"Skipping corrupted image '{img_path}': {exc}")

    logger.info(f"Total images loaded: {len(images)} from {len(set(labels))} person(s).")
    return images, labels


# ─────────────────────────────────────────────────────────────────────────────
#  2. encode_faces()
#     Converts raw images into 128-d face encodings.
# ─────────────────────────────────────────────────────────────────────────────
def encode_faces(images: list, labels: list) -> tuple[list, list]:
    """
    Generate 128-dimensional face encodings for all loaded images.

    Args:
        images: BGR images loaded via OpenCV.
        labels: Corresponding person names.

    Returns:
        known_encodings: List of face encoding vectors.
        known_names:     Matching list of person name strings.
    """
    known_encodings: list = []
    known_names: list     = []

    for img, name in zip(images, labels):
        # Convert BGR → RGB (face_recognition expects RGB)
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        try:
            # Detect all face locations in the image
            face_locations = face_recognition.face_locations(rgb_img, model="hog")
            if not face_locations:
                logger.warning(f"No face detected in image for '{name}'. Skipping.")
                continue

            # Encode the first (or only) detected face
            encodings = face_recognition.face_encodings(rgb_img, face_locations)
            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(name)
                logger.info(f"Encoded face for: {name}")
        except Exception as exc:
            logger.error(f"Encoding failed for '{name}': {exc}")

    logger.info(f"Encoding complete: {len(known_encodings)} face(s) encoded.")
    return known_encodings, known_names


# ─────────────────────────────────────────────────────────────────────────────
#  3. mark_attendance()
#     Appends a timestamped attendance row to the CSV (with cooldown guard).
# ─────────────────────────────────────────────────────────────────────────────
def mark_attendance(name: str, last_logged: dict) -> dict:
    """
    Log a recognised person's attendance in attendance.csv.

    A cooldown period (ATTENDANCE_COOLDOWN seconds) prevents duplicate entries
    within a short time window for the same person.

    Args:
        name:        Recognised person's name.
        last_logged: Dict mapping name → last-logged datetime.

    Returns:
        Updated last_logged dict.
    """
    now = datetime.now()

    # Check cooldown
    if name in last_logged:
        elapsed = (now - last_logged[name]).total_seconds()
        if elapsed < ATTENDANCE_COOLDOWN:
            return last_logged  # Still within cooldown – skip

    # Write header if file is new / empty
    file_exists = os.path.isfile(ATTENDANCE_FILE)
    try:
        with open(ATTENDANCE_FILE, "a", newline="") as csvfile:
            writer = csv.writer(csvfile)
            if not file_exists or os.path.getsize(ATTENDANCE_FILE) == 0:
                writer.writerow(["Name", "Date", "Time"])
            writer.writerow([
                name,
                now.strftime("%Y-%m-%d"),
                now.strftime("%H:%M:%S")
            ])
        last_logged[name] = now
        logger.info(f"Attendance marked: {name} at {now.strftime('%H:%M:%S')}")
    except IOError as exc:
        logger.error(f"Could not write attendance: {exc}")

    return last_logged


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: save_unknown_face()
# ─────────────────────────────────────────────────────────────────────────────
def save_unknown_face(frame: np.ndarray, top: int, right: int,
                      bottom: int, left: int,
                      last_unknown_save: list) -> None:
    """
    Crop and save an unknown face to the unknown_faces directory.

    Args:
        frame:             Full video frame (BGR).
        top/right/bottom/left: Bounding box in *original* (non-scaled) coords.
        last_unknown_save: Single-element list used as a mutable timestamp.
    """
    now = time.time()
    if now - last_unknown_save[0] < UNKNOWN_SAVE_COOLDOWN:
        return

    Path(UNKNOWN_DIR).mkdir(parents=True, exist_ok=True)
    face_crop = frame[top:bottom, left:right]
    if face_crop.size == 0:
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename  = os.path.join(UNKNOWN_DIR, f"unknown_{timestamp}.jpg")
    cv2.imwrite(filename, face_crop)
    last_unknown_save[0] = now
    logger.info(f"Unknown face saved: {filename}")


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: draw_face_box()
# ─────────────────────────────────────────────────────────────────────────────
def draw_face_box(frame: np.ndarray, name: str,
                  top: int, right: int, bottom: int, left: int) -> None:
    """
    Draw a bounding box and name label on the frame for a detected face.

    Args:
        frame:             BGR frame to draw on (mutated in place).
        name:              Label text ("PersonName" or "Unknown").
        top/right/bottom/left: Pixel coordinates of the face bounding box.
    """
    color = COLOR_KNOWN if name != "Unknown" else COLOR_UNKNOWN

    # ── Outer rectangle (thick) ──────────────────────────────────────────────
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

    # ── Corner accents (decorative L-shapes) ─────────────────────────────────
    corner_len = 15
    thickness  = 3
    for (cx, cy, dx, dy) in [
        (left, top,    1,  1),
        (right, top,  -1,  1),
        (left, bottom, 1, -1),
        (right, bottom,-1,-1),
    ]:
        cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), color, thickness)
        cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), color, thickness)

    # ── Name label background ─────────────────────────────────────────────────
    label        = f"  {name}  "
    font         = cv2.FONT_HERSHEY_DUPLEX
    font_scale   = 0.6
    font_thick   = 1
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thick)

    label_top    = max(top - text_h - 10, 0)
    label_bottom = label_top + text_h + baseline + 6

    cv2.rectangle(frame,
                  (left, label_top),
                  (left + text_w, label_bottom),
                  color, cv2.FILLED)

    # ── Name text ─────────────────────────────────────────────────────────────
    text_color = (0, 0, 0) if name != "Unknown" else (255, 255, 255)
    cv2.putText(frame, label,
                (left, label_bottom - baseline - 2),
                font, font_scale, text_color, font_thick)


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: draw_hud()
# ─────────────────────────────────────────────────────────────────────────────
def draw_hud(frame: np.ndarray, fps: float,
             face_count: int, known_count: int) -> None:
    """
    Overlay HUD info (FPS, counts) on the top-right corner of the frame.
    """
    h, w = frame.shape[:2]
    hud_lines = [
        f"FPS   : {fps:5.1f}",
        f"Faces : {face_count}",
        f"Known : {known_count}",
    ]

    font       = cv2.FONT_HERSHEY_SIMPLEX
    scale      = 0.55
    thickness  = 1
    line_h     = 22
    padding    = 8
    box_w      = 155
    box_h      = len(hud_lines) * line_h + padding * 2

    # Semi-transparent HUD background
    overlay = frame.copy()
    cv2.rectangle(overlay,
                  (w - box_w - 10, 10),
                  (w - 10, 10 + box_h),
                  (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    for i, line in enumerate(hud_lines):
        y = 10 + padding + (i + 1) * line_h - 4
        cv2.putText(frame, line,
                    (w - box_w - 5, y),
                    font, scale, COLOR_FPS, thickness, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
#  4. recognize_faces()
#     Core recognition loop for one frame.
# ─────────────────────────────────────────────────────────────────────────────
def recognize_faces(frame: np.ndarray,
                    known_encodings: list,
                    known_names: list) -> tuple[list, list, list]:
    """
    Detect and recognise faces in a single frame.

    Args:
        frame:           BGR frame from webcam.
        known_encodings: Pre-computed 128-d encodings of known people.
        known_names:     Corresponding names.

    Returns:
        names:          List of recognised names (or "Unknown").
        locations:      List of (top, right, bottom, left) face bounding boxes
                        scaled back to the *original* frame resolution.
        distances:      List of minimum face distances (confidence proxy).
    """
    # Resize for speed
    small = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
    rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    # Detect faces (HOG is faster than CNN on CPU)
    face_locs = face_recognition.face_locations(rgb, model="hog")
    face_encs = face_recognition.face_encodings(rgb, face_locs)

    names:     list = []
    distances: list = []

    for enc in face_encs:
        name     = "Unknown"
        min_dist = 1.0

        if known_encodings:
            face_dists = face_recognition.face_distance(known_encodings, enc)
            best_idx   = int(np.argmin(face_dists))
            min_dist   = float(face_dists[best_idx])

            if min_dist < MATCH_TOLERANCE:
                name = known_names[best_idx]

        names.append(name)
        distances.append(min_dist)

    # Scale bounding boxes back to original resolution
    inv  = 1.0 / FRAME_SCALE
    locs = [(int(t * inv), int(r * inv), int(b * inv), int(l * inv))
            for (t, r, b, l) in face_locs]

    return names, locs, distances


# ─────────────────────────────────────────────────────────────────────────────
#  5. capture_new_face()
#     Interactive flow: press 'N' → type name → capture + save snapshot.
# ─────────────────────────────────────────────────────────────────────────────
def capture_new_face(frame: np.ndarray) -> tuple[str | None, np.ndarray | None]:
    """
    Show a dialog (in a separate window) asking for a name, then return it.
    The caller is responsible for saving the image.

    Returns:
        (person_name, face_frame) or (None, None) if cancelled.
    """
    dialog = np.zeros((120, 480, 3), dtype=np.uint8)
    cv2.putText(dialog, "Enter name in TERMINAL, then press ENTER",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.putText(dialog, "Press ESC to cancel",
                (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 80, 200), 1)
    cv2.imshow("Add New Face", dialog)
    cv2.waitKey(500)
    cv2.destroyWindow("Add New Face")

    # Collect name from terminal (simpler than in-frame keyboard input)
    try:
        name = input("\n>>> Enter name for new face (blank to cancel): ").strip()
    except EOFError:
        return None, None

    if not name:
        return None, None

    return name, frame.copy()


# ─────────────────────────────────────────────────────────────────────────────
#  5. main()
#     Entry point: webcam loop with all features wired together.
# ─────────────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 60)
    logger.info("  Face Detection & Recognition System  Starting...")
    logger.info("=" * 60)

    # ── Load & encode known faces ─────────────────────────────────────────────
    images, labels       = load_images(DATASET_DIR)
    known_encodings, known_names = encode_faces(images, labels)

    # ── Open webcam ───────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.critical("Cannot open webcam. Check device connection.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    logger.info("Webcam opened. Press [Q] to quit | [N] to add new face | [S] to save frame")

    # ── State variables ───────────────────────────────────────────────────────
    last_logged:      dict = {}      # {name: datetime} — attendance cooldown
    last_unknown_save = [0.0]        # mutable timestamp for unknown saves
    frame_idx:        int  = 0       # frame counter for skipping

    # FPS tracking
    fps_start  = time.time()
    fps_frames = 0
    fps        = 0.0

    # Cache from last processed frame (shown on skipped frames)
    cached_names: list = []
    cached_locs:  list = []

    # ── Main loop ─────────────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            logger.error("Failed to read frame from webcam. Exiting.")
            break

        frame_idx  += 1
        fps_frames += 1

        # ── FPS calculation (updated every second) ────────────────────────────
        elapsed = time.time() - fps_start
        if elapsed >= 1.0:
            fps        = fps_frames / elapsed
            fps_frames = 0
            fps_start  = time.time()

        # ── Face processing (every N frames) ─────────────────────────────────
        if frame_idx % PROCESS_EVERY_N == 0:
            cached_names, cached_locs, _ = recognize_faces(
                frame, known_encodings, known_names
            )

            # Mark attendance & save unknowns
            known_count = 0
            for name, (top, right, bottom, left) in zip(cached_names, cached_locs):
                if name != "Unknown":
                    known_count += 1
                    last_logged = mark_attendance(name, last_logged)
                else:
                    save_unknown_face(frame, top, right, bottom, left,
                                      last_unknown_save)
        else:
            known_count = sum(1 for n in cached_names if n != "Unknown")

        # ── Draw results on frame ─────────────────────────────────────────────
        for name, (top, right, bottom, left) in zip(cached_names, cached_locs):
            draw_face_box(frame, name, top, right, bottom, left)

        draw_hud(frame, fps, len(cached_locs), known_count)

        # ── Key Bindings legend (bottom-left) ─────────────────────────────────
        legend = "[Q] Quit  [N] Add Face  [S] Screenshot"
        cv2.putText(frame, legend,
                    (10, frame.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        cv2.imshow("Face Recognition System", frame)

        # ── Key Handling ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:          # Q or ESC → quit
            logger.info("Quit key pressed. Shutting down.")
            break

        elif key == ord('s'):                      # S → screenshot
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"screenshot_{ts}.jpg"
            cv2.imwrite(path, frame)
            logger.info(f"Screenshot saved: {path}")

        elif key == ord('n'):                      # N → add new face
            person_name, face_frame = capture_new_face(frame)
            if person_name and face_frame is not None:
                # Save image to dataset
                person_dir = os.path.join(DATASET_DIR, person_name)
                Path(person_dir).mkdir(parents=True, exist_ok=True)
                ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
                img_path = os.path.join(person_dir, f"{ts}.jpg")
                cv2.imwrite(img_path, face_frame)
                logger.info(f"New face saved: {img_path}")

                # Re-encode all faces (including the new one)
                logger.info("Re-loading and encoding all faces...")
                images, labels           = load_images(DATASET_DIR)
                known_encodings, known_names = encode_faces(images, labels)
                logger.info(f"Known faces updated: {len(known_encodings)}")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    logger.info("System shut down cleanly.")


# ─────────────────────────────────────────────────────────────────────────────
#  Entry
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
