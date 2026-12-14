
import os
import numpy as np
import tensorflow as tf

from load_dataset import X, y
from model import build_model

# Training settings
EPOCHS = 10
BATCH_SIZE = 64
VALIDATION_SPLIT = 0.2

print("\nDataset loaded successfully!")
print("Images:", X.shape)
print("Labels:", y.shape)

# Check dataset
if len(X) == 0:
    raise ValueError("Dataset is empty!")

# Shuffle dataset
np.random.seed(42)
indices = np.random.permutation(len(X))

X = X[indices]
y = y[indices]

# Split training and validation data
split_index = int(len(X) * (1 - VALIDATION_SPLIT))

X_train = X[:split_index]
y_train = y[:split_index]

X_val = X[split_index:]
y_val = y[split_index:]

print("\nTraining Images:", len(X_train))
print("Validation Images:", len(X_val))

# Build CNN model
cnn_model = build_model()

print("\nStarting CNN Training...\n")

# Train model
history = cnn_model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_val, y_val),
    verbose=1
)

# Evaluate model
loss, accuracy = cnn_model.evaluate(
    X_val, y_val, verbose=1
)

print("\nTraining Completed!")
print("Validation Loss:", loss)
print("Validation Accuracy:", accuracy * 100, "%")

# Save trained model
os.makedirs("models", exist_ok=True)

cnn_model.save("models/traffic_sign_model.keras")

print("\nModel saved successfully!")
