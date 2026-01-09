import tkinter as tk
from tkinter import filedialog
import numpy as np
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
from ttkthemes import ThemedStyle


class ObjectDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Underwater Image Detection")
        self.root.geometry("1400x800")

        # ---- DARK THEME ----
        style = ThemedStyle(root)
        style.set_theme("equilux")
        root.configure(bg="#2b2b2b")

        # ---- TITLE ----
        title_label = tk.Label(
            root,
            text="Underwater Image Detection",
            font=("Helvetica", 22, "bold"),
            fg="white",
            bg="#2b2b2b"
        )
        title_label.pack(pady=20)

        # ---- BUTTONS ----
        button_frame = tk.Frame(root, bg="#2b2b2b")
        button_frame.pack()

        self.load_button = tk.Button(
            button_frame, text="Load Image", command=self.load_image,
            width=20, height=2, bg="#3c3f41", fg="white"
        )
        self.load_button.grid(row=0, column=0, padx=20)

        self.detect_button = tk.Button(
            button_frame, text="Detect", command=self.detect_objects,
            width=20, height=2, bg="#3c3f41", fg="white"
        )
        self.detect_button.grid(row=0, column=1, padx=20)

        # ---- IMAGE DISPLAY SIDE BY SIDE ----
        display_frame = tk.Frame(root, bg="#2b2b2b")
        display_frame.pack(fill=tk.BOTH, expand=True)

        # LEFT → Preprocessed image
        self.processed_label = tk.Label(display_frame, bg="#1e1e1e")
        self.processed_label.pack(side=tk.LEFT, padx=10, pady=10, expand=True)

        # RIGHT → YOLO prediction
        self.predicted_label = tk.Label(display_frame, bg="#1e1e1e")
        self.predicted_label.pack(side=tk.RIGHT, padx=10, pady=10, expand=True)

        self.loaded_image = None
        self.processed_image = None

        # ---- LOAD YOLO MODEL ----
        self.model = YOLO("best.pt")

    # --------------------------------------------------------
    # LOAD IMAGE + PREPROCESS
    # --------------------------------------------------------
    def load_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if file_path:
            img = cv2.imread(file_path)
            img = cv2.resize(img, (600, 600))

            processed = self.apply_preprocessing(img)

            self.loaded_image = img
            self.processed_image = processed

            # Show processed image on left panel
            self.display_image(processed, self.processed_label)

    # --------------------------------------------------------
    # PREPROCESSING — CLAHE + Bilateral Filter
    # --------------------------------------------------------
    def apply_preprocessing(self, img):
        # Convert BGR → LAB
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

        # Correct split (FIXED)
        l, a, b = cv2.split(lab)

        # CLAHE on L-channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)

        # Merge channels back
        lab_clahe = cv2.merge((l_clahe, a, b))

        # Convert LAB → BGR
        clahe_bgr = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

        # Bilateral filtering (noise reduction)
        final_img = cv2.bilateralFilter(clahe_bgr, 15, 75, 75)

        return final_img

    # --------------------------------------------------------
    # YOLO DETECTION
    # --------------------------------------------------------
    def detect_objects(self):
        if self.processed_image is not None:

            results = self.model(source=self.processed_image)
            plotted = results[0].plot()

            plotted_rgb = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)

            # Show YOLO result on right panel
            self.display_image(plotted_rgb, self.predicted_label)

    # --------------------------------------------------------
    # DISPLAY IMAGE FUNCTION
    # --------------------------------------------------------
    def display_image(self, cv_image, target_label):
        img = Image.fromarray(cv_image)
        img = img.resize((350, 350))
        photo = ImageTk.PhotoImage(img)

        target_label.config(image=photo)
        target_label.image = photo


# --------------------------------------------------------
# MAIN WINDOW
# --------------------------------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = ObjectDetectionApp(root)
    root.mainloop()
