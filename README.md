# Deep Learning Based Traffic Sign Recognition System

## Project Overview

The **Traffic Sign Recognition System** is a deep learning-based project designed to identify and classify traffic signs using image processing and Convolutional Neural Networks (CNN).

The system aims to support drivers by recognizing traffic signs, particularly in challenging weather conditions such as heavy rain, where signs may be difficult to see.

## Problem Statement

During heavy rainfall and poor weather conditions, traffic signs may become less visible to drivers. This can make it difficult to identify road instructions and warnings.

This project explores an image-based recognition system that can classify traffic signs and help improve road safety.

## Objectives

- Develop a traffic sign recognition system using deep learning.
- Classify traffic signs into different categories.
- Use CNN for image classification.
- Preprocess images to improve model input quality.
- Explore traffic sign recognition under challenging weather conditions.

## Technologies Used

- Python
- TensorFlow
- Keras
- CNN (Convolutional Neural Network)
- OpenCV
- NumPy
- GTSRB Dataset

## Dataset

**German Traffic Sign Recognition Benchmark (GTSRB)**

- 43 traffic sign classes.
- 39,209 training images.
- Images are resized to 32 × 32 pixels during preprocessing.

## Project Structure

```text
Traffic_Sign_Recognition/
│
├── data/
│
├── models/
│   └── traffic_sign_model.keras
│
├── results/
│
├── src/
│   ├── check_dataset.py
│   ├── evaluate.py
│   ├── load_dataset.py
│   ├── model.py
│   ├── predict.py
│   ├── preprocess.py
│   └── train.py
│
├── .gitignore
└── README.md
```

## Project Workflow

1. Dataset Collection
2. Image Preprocessing
3. Image Resizing and Normalization
4. CNN Model Development
5. Model Training
6. Model Evaluation
7. Traffic Sign Prediction

## Installation

Clone the repository:

```bash
git clone https://github.com/sivagami-23/TRAFFIC-SIGN-RECOGNITION-SYSTEM.git
```

Navigate to the project folder:

```bash
cd TRAFFIC-SIGN-RECOGNITION-SYSTEM
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required Python libraries after creating `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Future Enhancements

- Improve recognition accuracy under heavy rain and low-light conditions.
- Integrate real-time camera-based traffic sign detection.
- Explore deployment in driver assistance applications.
- Improve model performance with additional image augmentation.

## Author

**Sivagami Rajkumar**

GitHub: https://github.com/sivagami-23

LinkedIn: https://www.linkedin.com/in/sivagami-rajkumar-864b68385/

---

*This project is developed as a learning and research-based deep learning project.*