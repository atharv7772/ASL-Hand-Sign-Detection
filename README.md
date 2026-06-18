# ASL Hand Sign Detection using MediaPipe and Machine Learning

This repository contains the dataset, feature extraction code, and trained machine learning models for real-time American Sign Language (ASL) Hand Sign Detection, developed as a project under the **EE Association, IIT Kanpur**.

## Project Overview

The objective of this project was to construct a robust, real-time pipeline to detect and classify ASL alphabet hand signs. It leverages MediaPipe for accurate hand landmark tracking and compares multiple traditional machine learning classifiers (Random Forest, Decision Tree, KNN) to achieve optimal accuracy.

## Key Features & Pipeline

### 1. Data Collection & Preprocessing
* **Dataset Generation:** Collected an extensive dataset consisting of **26,000 webcam frames** (1,000 frames per class, covering the A–Z alphabet) utilizing OpenCV's `VideoCapture`. The raw images are organized into class-wise directories (`dataset/`).
* **Feature Extraction:** Implemented a MediaPipe pipeline to extract 21 precise hand landmarks (normalized x and y coordinates) per frame. These features were flattened and serialized into `hand_gesture_data.pkl` using Python's `pickle` library for efficient loading during training.

### 2. Model Training & Evaluation
* **Benchmarking Classifiers:** Designed training scripts (`train_model_RFC.py` and `train_model_DT.py`) to evaluate and benchmark Random Forest, K-Nearest Neighbors (KNN), and Decision Tree classifiers on an 80/20 train-test split.
* **Optimal Performance:** The Random Forest Classifier achieved the highest test accuracy at **95%**. The resulting trained Decision Tree model (`decision_tree_model.pkl`) and corresponding scripts are included in this repository.

### 3. Deployment
* **Real-Time Inference:** The project culminated in deploying the best-performing model as a Flask REST API. The API serves live MediaPipe landmark coordinates directly to the model for instantaneous real-time inference.

## Repository Contents

* `dataset/`: Raw image frames organized into class-wise folders.
* `annotated_data/`: Visualized outputs demonstrating hand landmark annotations.
* `train_model_RFC.py` / `train_model_DT.py`: Python training scripts for Random Forest and Decision Tree models.
* `hand_gesture_data.pkl`: Extracted and serialized MediaPipe hand landmark feature vectors.
* `decision_tree_model.pkl`: A trained decision tree model weight file.
