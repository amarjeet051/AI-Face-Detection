"""
=============================================================================
  add_face.py  –  Utility script to add a new person to the dataset
  
  Usage:
      python add_face.py --name "John Doe" --image path/to/photo.jpg
      python add_face.py --name "Jane Doe" --webcam
      
  This is a standalone helper; the main system also supports pressing [N]
  during live recognition to capture from webcam interactively.
=============================================================================
"""

import argparse
import cv2
import os
import logging
from datetime import datetime
from pathlib import Path

DATASET_DIR = "dataset"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def add_from_image(name: str, img_path: str) -> None:
    """Copy/save a supplied image into the dataset folder for `name`."""
    if not os.path.isfile(img_path):
        logger.error(f"Image not found: {img_path}")
        return

    img = cv2.imread(img_path)
    if img is None:
        logger.error(f"Could not read image: {img_path}")
        return

    person_dir = os.path.join(DATASET_DIR, name)
    Path(person_dir).mkdir(parents=True, exist_ok=True)

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(person_dir, f"{ts}.jpg")
    cv2.imwrite(out_path, img)
    logger.info(f"Saved image for '{name}': {out_path}")


def add_from_webcam(name: str, num_shots: int = 5) -> None:
    """
    Capture `num_shots` photos from webcam and save to dataset.
    Press SPACE to capture, ESC to stop early.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Cannot open webcam.")
        return

    person_dir = os.path.join(DATASET_DIR, name)
    Path(person_dir).mkdir(parents=True, exist_ok=True)

    saved  = 0
    logger.info(f"Webcam open. Press SPACE to capture (need {num_shots}), ESC to quit.")

    while saved < num_shots:
        ret, frame = cap.read()
        if not ret:
            break

        overlay = frame.copy()
        msg = f"Captures: {saved}/{num_shots}  |  SPACE=Capture  ESC=Quit"
        cv2.putText(overlay, msg, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 120), 2)
        cv2.imshow(f"Capturing – {name}", overlay)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:          # ESC
            break
        elif key == 32:        # SPACE
            ts       = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            out_path = os.path.join(person_dir, f"{ts}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1
            logger.info(f"  Saved {out_path}")

    cap.release()
    cv2.destroyAllWindows()
    logger.info(f"Done. {saved} image(s) saved for '{name}'.")


def main():
    parser = argparse.ArgumentParser(
        description="Add a new person to the face recognition dataset."
    )
    parser.add_argument("--name",   required=True, help="Person's name (used as folder name)")
    parser.add_argument("--image",  default=None,  help="Path to an existing photo")
    parser.add_argument("--webcam", action="store_true",
                        help="Capture photos from webcam instead")
    parser.add_argument("--shots",  type=int, default=5,
                        help="Number of webcam shots to take (default: 5)")
    args = parser.parse_args()

    if args.webcam:
        add_from_webcam(args.name, args.shots)
    elif args.image:
        add_from_image(args.name, args.image)
    else:
        logger.error("Provide either --image <path> or --webcam flag.")
        parser.print_help()


if __name__ == "__main__":
    main()
