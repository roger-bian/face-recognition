from pathlib import Path

import cv2
import numpy as np
import insightface

# -----------------------------
# Configuration
# -----------------------------

REFERENCE_DIR = "reference"
THRESHOLD = 0.50

# -----------------------------
# InsightFace
# -----------------------------
app = insightface.app.FaceAnalysis(
    name='buffalo_l'
    # name='antelopev2'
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
    img = cv2.flip(img, 1)  # Flip horizontally for webcam

    if img is None:
        print(f"[WARN] Could not load {image_path}")
        continue

    faces = app.get(img)

    if len(faces) == 0:
        print(f"[WARN] No face found in {image_path}")
        continue

    # Use the largest face if multiple faces are present
    face = max(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
    )

    embedding = face.embedding.astype(np.float32)
    embedding /= np.linalg.norm(embedding)

    person_name = image_path.stem

    known_faces[person_name] = embedding

    print(f"[INFO] Loaded {person_name}")

if len(known_faces) == 0:
    raise RuntimeError(
        f"No valid reference faces found in '{REFERENCE_DIR}'"
    )

print(f"\nLoaded {len(known_faces)} reference faces.\n")

# -----------------------------
# Webcam
# -----------------------------

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)  # Flip horizontally for webcam  
    faces = app.get(frame)

    for face in faces:
        embedding = face.embedding.astype(np.float32)
        embedding /= np.linalg.norm(embedding)

        best_name = "UNKNOWN"
        best_score = -1.0

        # Compare against every known face
        for name, ref_embedding in known_faces.items():
            score = float(np.dot(ref_embedding, embedding))

            if score > best_score:
                best_score = score
                best_name = name

        # Apply threshold
        if best_score < THRESHOLD:
            label = f"UNKNOWN ({best_score:.2f})"
            color = (0, 0, 255)
        else:
            label = f"{best_name} ({best_score:.2f})"
            color = (0, 255, 0)

        x1, y1, x2, y2 = map(int, face.bbox)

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

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()