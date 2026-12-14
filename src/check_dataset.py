
import os

dataset_path = "data/GTSRB_Final_Training_Images/GTSRB/Final_Training/Images"

classes = os.listdir(dataset_path)

print("Total Classes:", len(classes))

total_images = 0

for class_name in classes:
    class_path = os.path.join(dataset_path, class_name)

    if os.path.isdir(class_path):
        images = [
            f for f in os.listdir(class_path)
            if f.lower().endswith((".ppm", ".png", ".jpg", ".jpeg"))
        ]

        total_images += len(images)

print("Total Training Images:", total_images)
print("Dataset verification completed!")
