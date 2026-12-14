
import tensorflow as tf
import numpy as np
import cv2
import pandas as pd
import os

# 1. Load trained model
model = tf.keras.models.load_model(
    "models/traffic_sign_model.keras"
)

# 2. Test image path
image_path = "data/GTSRB_Final_Test_Images/GTSRB/Final_Test/Images/00000.ppm"

# 3. Ground truth CSV
csv_path = "data/GTSRB_Final_Test_GT/GT-final_test.csv"

# 4. Traffic sign class names
class_names = [
    "Speed limit 20 km/h",
    "Speed limit 30 km/h",
    "Speed limit 50 km/h",
    "Speed limit 60 km/h",
    "Speed limit 70 km/h",
    "Speed limit 80 km/h",
    "End of speed limit 80 km/h",
    "Speed limit 100 km/h",
    "Speed limit 120 km/h",
    "No passing",
    "No passing for vehicles over 3.5 metric tons",
    "Right-of-way at next intersection",
    "Priority road",
    "Yield",
    "Stop",
    "No vehicles",
    "Vehicles over 3.5 metric tons prohibited",
    "No entry",
    "General caution",
    "Dangerous curve to the left",
    "Dangerous curve to the right",
    "Double curve",
    "Bumpy road",
    "Slippery road",
    "Road narrows on the right",
    "Road work",
    "Traffic signals",
    "Pedestrians",
    "Children crossing",
    "Bicycles crossing",
    "Beware of ice/snow",
    "Wild animals crossing",
    "End of all speed and passing limits",
    "Turn right ahead",
    "Turn left ahead",
    "Ahead only",
    "Go straight or right",
    "Go straight or left",
    "Keep right",
    "Keep left",
    "Roundabout mandatory",
    "End of no passing",
    "End of no passing for vehicles over 3.5 metric tons"
]

# 5. Check files
if not os.path.exists(image_path) or not os.path.exists(csv_path):
    print("Required file not found!")

else:
    # Read original image
    original = cv2.imread(image_path)

    # Preprocess image
    image = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (32, 32))
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)

    # 6. Predict
    prediction = model.predict(image, verbose=0)

    predicted_class = int(np.argmax(prediction))
    confidence = float(np.max(prediction) * 100)

    # 7. Read actual class
    df = pd.read_csv(csv_path, sep=";")
    actual_class = int(
        df.loc[df["Filename"] == "00000.ppm", "ClassId"].iloc[0]
    )

    # 8. Compare results
    result = "CORRECT" if predicted_class == actual_class else "INCORRECT"

    # 9. Display output
    print("\n====================================")
    print("     TRAFFIC SIGN RECOGNITION")
    print("====================================")

    print("Image Name       : 00000.ppm")
    print("Predicted Class  :", predicted_class)
    print("Traffic Sign     :", class_names[predicted_class])
    print("Confidence       : {:.2f}%".format(confidence))
    print("Actual Class     :", actual_class)
    print("Verification     :", result)

    print("====================================")

    # 10. Display traffic sign image
    display_image = cv2.resize(original, (400, 400))
    cv2.imshow("Traffic Sign Recognition", display_image)

    print("Press any key to close image window.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


