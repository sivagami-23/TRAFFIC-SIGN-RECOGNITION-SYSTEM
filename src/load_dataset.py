
import os
import cv2
import numpy as np

# Dataset folder path
DATASET_PATH = "data/GTSRB_Final_Training_Images/GTSRB/Final_Training/Images"

# CNN image size
IMG_SIZE = 32

# Store images and labels
images = []
labels = []

print("Loading traffic sign dataset...")

# Load all 43 classes
for class_id in range(43):

    class_path = os.path.join(DATASET_PATH, f"{class_id:05d}")

    if not os.path.isdir(class_path):
        print("Missing class:", class_id)
        continue

    # Read images from each class folder
    for filename in os.listdir(class_path):

        if filename.lower().endswith((".ppm", ".png", ".jpg", ".jpeg")):

            image_path = os.path.join(class_path, filename)

            image = cv2.imread(image_path)

            if image is not None:

                # Convert BGR to RGB
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                # Resize image
                image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

                # Normalize pixel values
                image = image / 255.0

                images.append(image)
                labels.append(class_id)

# Convert lists into NumPy arrays
X = np.array(images, dtype=np.float32)
y = np.array(labels, dtype=np.int64)

# Display dataset information
print("\nDataset loading completed!")
print("Total Classes:", len(np.unique(y)))
print("Images shape:", X.shape)
print("Labels shape:", y.shape)
print("Total Images:", len(X))

