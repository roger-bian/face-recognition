import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import insightface

# -----------------------------
# Configuration
# -----------------------------

REFERENCE_DIR = "reference"
THRESHOLD = 0.50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run face recognition from webcam or a video file")
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to a video file to process when --source video is used",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera index to use when --source webcam is selected",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record the first 30 seconds of webcam input to an MP4 file",
    )
    parser.add_argument(
        "--record-output",
        type=str,
        default="webcam_recording.mp4",
        help="Output path for the webcam recording when --record is used",
    )
    return parser.parse_args()


def create_capture(args: argparse.Namespace):
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        cap = cv2.VideoCapture(args.camera_index)

    if not cap.isOpened():
        raise RuntimeError("Could not open the selected video source")

    return cap


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    embedding = embedding.astype(np.float32)
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return embedding
    return embedding / norm


def get_output_video_path(video_path: str) -> Path:
    path = Path(video_path)
    return path.with_name(f"{path.stem}_processed.mp4")


def get_person_name_from_filename(image_path: Path) -> str:
    name = image_path.stem.split("_")[0]
    return name

args = parse_args()

if args.record and args.video:
    raise ValueError("--record can only be used with webcam input")

# -----------------------------
# InsightFace
# -----------------------------
app = insightface.app.FaceAnalysis(
    # name='buffalo_l'
    name='antelopev2'
)

app.prepare(
    ctx_id=0    # GPU
    # ctx_id=-1   # CPU
)

# -----------------------------
# Load reference faces
# -----------------------------

known_faces = {}

reference_path = Path(REFERENCE_DIR)

if not reference_path.exists():
    raise RuntimeError(f"Directory '{REFERENCE_DIR}' does not exist")

for image_path in reference_path.glob("*"):
    if image_path.suffix.lower() not in {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }:
        continue

    img = cv2.imread(str(image_path))

    if img is None:
        print(f"[WARN] Could not load {image_path}")
        continue

    if not args.video:
        img = cv2.flip(img, 1)  # Flip horizontally for webcam

    faces = app.get(img)

    if len(faces) == 0:
        print(f"[WARN] No face found in {image_path}")
        continue

    # Use the largest face if multiple faces are present
    face = max(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
    )

    embedding = normalize_embedding(face.embedding)
    person_name = get_person_name_from_filename(image_path)

    known_faces.setdefault(person_name, []).append(embedding)

    print(f"[INFO] Loaded {person_name} from {image_path.name}")

if len(known_faces) == 0:
    raise RuntimeError(
        f"No valid reference faces found in '{REFERENCE_DIR}'"
    )

reference_count = sum(len(embeddings) for embeddings in known_faces.values())
print(f"\nLoaded {len(known_faces)} reference people with {reference_count} total embeddings.\n")

# -----------------------------
# Input source
# -----------------------------

cap = create_capture(args)
writer = None
start_time = None
recording = False

if args.video:
    output_path = get_output_video_path(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = getattr(cv2, "VideoWriter_fourcc")(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video writer for {output_path}")

    print(f"[INFO] Writing processed video to {output_path}")
elif args.record:
    output_path = Path(args.record_output)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = getattr(cv2, "VideoWriter_fourcc")(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video writer for {output_path}")

    start_time = time.perf_counter()
    recording = True
    print(f"[INFO] Recording first 30 seconds of webcam to {output_path}")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    if start_time is not None:
        elapsed = time.perf_counter() - start_time
        if elapsed >= 30.0:
            recording = False

    if not args.video:
        frame = cv2.flip(frame, 1)  # Flip horizontally for webcam

    faces = app.get(frame)

    for face in faces:
        x1, y1, x2, y2 = map(int, face.bbox)
        width = x2 - x1
        height = y2 - y1

        # if width < 100 and height < 100:
        #     continue

        embedding = normalize_embedding(face.embedding)

        best_name = "UNKNOWN"
        best_score = -1.0

        # Compare the detected embedding against every embedding for each person
        for name, ref_embeddings in known_faces.items():
            person_best_score = max(
                float(np.dot(ref_embedding, embedding))
                for ref_embedding in ref_embeddings
            )

            if person_best_score > best_score:
                best_score = person_best_score
                best_name = name

        # Apply threshold
        if best_score < THRESHOLD:
            label = f"UNKNOWN ({best_score:.2f})"
            color = (0, 0, 255)
        else:
            label = f"{best_name} ({best_score:.2f})"
            color = (0, 255, 0)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        cv2.putText(
            frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )
        
        if recording:
            cv2.putText(
                frame,
                "Recording...",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
            )

    if writer is not None:
        if args.record and not recording:
            print(f"[INFO] Finished recording webcam.")
            writer.release()
            writer = None
        else:
            writer.write(frame)

    cv2.namedWindow("Face Recognition", cv2.WINDOW_NORMAL)
    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
if writer is not None:
    writer.release()
cv2.destroyAllWindows()