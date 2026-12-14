
import cv2
import numpy as np

# Image size required for our CNN model
IMG_SIZE = 32

def preprocess_image(image_path):
    # Read the traffic sign image
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    # Convert BGR image to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize image to 32 x 32
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    # Normalize pixel values between 0 and 1
    image = image / 255.0

    return image

print("Image preprocessing function is ready!")

