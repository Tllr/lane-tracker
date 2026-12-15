import cv2
import os
import shutil

SAMPLE_DIR = "mask_samples"
GOOD_DIR = "dataset/good"
BAD_DIR = "dataset/bad"

os.makedirs(GOOD_DIR, exist_ok=True)
os.makedirs(BAD_DIR, exist_ok=True)


# ============================================================
# MOVE FILE WITHOUT OVERWRITING EXISTING DATA
# ============================================================

def move_without_overwrite(src_path, destination_folder):
    """
    Moves a file into destination_folder without overwriting
    an existing file.

    Example:

        Existing:
            mask_0050.png

        New file with same name becomes:
            mask_0050_1.png

        If that also exists:
            mask_0050_2.png

        etc.

    Returns the final filename used.
    """

    # Get original filename
    filename = os.path.basename(src_path)

    # Separate filename and extension
    # "mask_0050.png" -> "mask_0050", ".png"
    name, ext = os.path.splitext(filename)

    # First try the original filename
    destination = os.path.join(
        destination_folder,
        filename
    )

    counter = 1

    # If the filename already exists, keep generating
    # new filenames until an unused one is found
    while os.path.exists(destination):

        new_filename = f"{name}_{counter}{ext}"

        destination = os.path.join(
            destination_folder,
            new_filename
        )

        counter += 1

    # Move the file
    shutil.move(src_path, destination)

    # Return the filename we actually used
    return os.path.basename(destination)


# ============================================================
# GET MASK SAMPLES
# ============================================================

samples = sorted([
    f for f in os.listdir(SAMPLE_DIR)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
])

print(f"{len(samples)} masks remaining")
print("G = Good | B = Bad | Q = Quit")


# ============================================================
# MANUAL CLASSIFICATION LOOP
# ============================================================

for i, filename in enumerate(samples):

    if i % 10 != 0:
        continue
    filepath = os.path.join(
        SAMPLE_DIR,
        filename
    )

    # Load mask as grayscale
    mask = cv2.imread(
        filepath,
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        print(f"Could not read {filename}")
        continue


    # --------------------------------------------------------
    # Enlarge image for easier viewing
    # --------------------------------------------------------

    display = cv2.resize(
        mask,
        None,
        fx=1.5,
        fy=1.5,
        interpolation=cv2.INTER_NEAREST
    )


    # --------------------------------------------------------
    # Display mask
    # --------------------------------------------------------

    cv2.imshow(
        "Mask Classifier - G: Good | B: Bad | Q: Quit",
        display
    )


    # --------------------------------------------------------
    # Wait for classification
    # --------------------------------------------------------

    while True:

        key = cv2.waitKey(0) & 0xFF


        # ====================================================
        # GOOD
        # ====================================================

        if key == ord("g"):

            final_filename = move_without_overwrite(
                filepath,
                GOOD_DIR
            )

            print(
                f"[{i + 1}/{len(samples)}] "
                f"GOOD - {final_filename}"
            )

            break


        # ====================================================
        # BAD
        # ====================================================

        elif key == ord("b"):

            final_filename = move_without_overwrite(
                filepath,
                BAD_DIR
            )

            print(
                f"[{i + 1}/{len(samples)}] "
                f"BAD  - {final_filename}"
            )

            break


        # ====================================================
        # QUIT
        # ====================================================

        elif key == ord("q"):

            print("Classification stopped.")

            cv2.destroyAllWindows()

            exit()


# ============================================================
# CLEANUP
# ============================================================

cv2.destroyAllWindows()

print("Finished classifying all samples!")