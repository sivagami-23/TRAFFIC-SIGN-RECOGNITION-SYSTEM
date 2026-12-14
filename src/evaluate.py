

import tensorflow as tf
import numpy as np
import pandas as pd
import cv2
import os

# Load trained CNN model
print("Loading trained model...")
model = tf.keras.models.load_model(
    "models/traffic_sign_model.keras"
)

# Correct dataset paths
image_folder = "data/Test_Extract/GTSRB/Final_Test/Images"
csv_path = "data/GTSRB_Final_Test_GT/GT-final_test.csv"

# Load actual test labels
df = pd.read_csv(csv_path, sep=";")

correct = 0
total = 0
missing = 0
batch_size = 64

print("\nStarting Full Test Dataset Evaluation...\n")

# Process test images in batches
for start in range(0, len(df), batch_size):

    batch = df.iloc[start:start + batch_size]

    images = []
    labels = []

    for _, row in batch.iterrows():

        image_path = os.path.join(
            image_folder,
            row["Filename"]
        )

        image = cv2.imread(image_path)

        if image is None:
            missing += 1
            continue

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(image, (32, 32))
        image = image.astype("float32") / 255.0

        images.append(image)
        labels.append(int(row["ClassId"]))

    if len(images) == 0:
        continue

    images = np.array(images)
    labels = np.array(labels)

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    correct += int(
        np.sum(predicted_classes == labels)
    )

    total += len(labels)

    print(
        f"Processed: {min(start + batch_size, len(df))}/{len(df)}"
    )

# Calculate final accuracy
if total > 0:
    accuracy = (correct / total) * 100
else:
    accuracy = 0

print("\n====================================")
print("      FINAL MODEL EVALUATION")
print("====================================")
print("CSV Test Images :", len(df))
print("Processed       :", total)
print("Missing Images  :", missing)
print("Correct         :", correct)
print("Incorrect       :", total - correct)
print("Accuracy        : {:.2f}%".format(accuracy))
print("====================================")
print("Evaluation Completed!")
