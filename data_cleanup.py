import cv2
import os
import numpy as np

FOLDERS = ["dataset/good", "dataset/bad"]

SIMILARITY_THRESHOLD = 0.99

for folder in FOLDERS:

    files = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    previous = None
    removed = 0

    for filename in files:

        path = os.path.join(folder, filename)

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        # Smaller image = faster comparison
        img = cv2.resize(
            img,
            (128, 128),
            interpolation=cv2.INTER_NEAREST
        )

        # Convert to binary
        img = img > 127

        if previous is not None:

            # Fraction of identical pixels
            similarity = np.mean(img == previous)

            if similarity >= SIMILARITY_THRESHOLD:
                os.remove(path)
                removed += 1
                continue

        # Only update if we KEEP this image
        previous = img

    print(f"{folder}: removed {removed} near-duplicates")