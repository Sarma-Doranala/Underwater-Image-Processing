import cv2
import os
from glob import glob


# -------------------------------------------------------------
#               IMAGE ENHANCEMENT FUNCTION
# -------------------------------------------------------------
def enhance_image(img):
    """Apply CLAHE + Bilateral Filter for underwater enhancement."""

    # Convert to LAB for better contrast enhancement
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # CLAHE on the L-channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    # Merge LAB back and convert to BGR
    enhanced_lab = cv2.merge((cl, a, b))
    enhanced_img = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    # Apply bilateral filter (smooth noise, keep edges)
    filtered = cv2.bilateralFilter(enhanced_img, d=7, sigmaColor=75, sigmaSpace=75)

    return filtered


# -------------------------------------------------------------
#               PROCESSING FUNCTION FOR FOLDER
# -------------------------------------------------------------
def process_folder(input_folder, output_folder):
    """Process all images in input_folder and save to output_folder."""

    os.makedirs(output_folder, exist_ok=True)

    # Accepted image formats
    extensions = ("*.jpg", "*.jpeg", "*.png")
    image_paths = []

    for ext in extensions:
        image_paths.extend(glob(os.path.join(input_folder, ext)))

    if not image_paths:
        print(f"No images found in {input_folder}")
        return

    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            print(f"Skipping unreadable image: {img_path}")
            continue

        enhanced = enhance_image(img)

        filename = os.path.basename(img_path)
        save_path = os.path.join(output_folder, filename)

        cv2.imwrite(save_path, enhanced)

        print(f"Processed → {save_path}")


# -------------------------------------------------------------
#               RUN ON UNDERWATER DATASET
# -------------------------------------------------------------
if __name__ == "__main__":

    base_dir = ""  # Folder containing train/test/valid

    folders = ["train", "valid", "test"]

    for folder in folders:
        input_path = os.path.join(base_dir, folder, "images")
        output_path = os.path.join(base_dir, folder, "images2")  # NEW OUTPUT FOLDER

        print(f"\n🔥 Processing {folder.upper()} images...")
        process_folder(input_path, output_path)

    print("\n✅ Preprocessing complete! Enhanced images saved in images2 folders.")
