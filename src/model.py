
import tensorflow as tf
from tensorflow.keras import layers, models

# Input image dimensions
IMG_SIZE = 32
NUM_CLASSES = 43

# Build CNN model
def build_model():

    model = models.Sequential([

        # Input layer
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

        # First Convolutional layer
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Second Convolutional layer
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Third Convolutional layer
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Flatten layer
        layers.Flatten(),

        # Fully connected layer
        layers.Dense(128, activation='relu'),

        # Dropout layer
        layers.Dropout(0.5),

        # Output layer
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])

    # Compile model
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


if __name__ == "__main__":

    cnn_model = build_model()

    print("\nCNN Model Summary:")
    cnn_model.summary()

    print("\nCNN model created successfully!")
