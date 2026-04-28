# 🧠 Brain Tumor Detection: Multi-Class CNN Classifier

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![TensorFlow](https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?style=for-the-badge&logo=TensorFlow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-%23D00000.svg?style=for-the-badge&logo=Keras&logoColor=white)

---

## 🌐 Overview
This project demonstrates an end-to-end Computer Vision pipeline to detect brain tumors from MRI scans. Moving beyond a simple binary classifier, this project implements a robust 3-class Convolutional Neural Network (CNN) designed to classify images as `Tumor (Yes)`, `Healthy (No)`, or `Other`. 

The addition of the "Other" class (using external datasets) represents a real-world engineering approach to prevent the model from making highly confident but incorrect predictions when exposed to out-of-distribution (OOD) data.

---

## 🛠️ Tech Stack
* **Python** (Core Logic)
* **TensorFlow & Keras** (Deep Learning Framework, Model Architecture, Callbacks)
* **TensorFlow Datasets (TFDS)** (External data integration for the 'other' class)
* **Kagglehub** (Automated dataset ingestion)
* **tf.data API** (Data pipeline optimization)

---

## 🚀 Key Engineering Steps & Architecture

### 1. Smart Data Ingestion & Synthesis
* **Automated Retrieval:** Used `kagglehub` to directly pull the MRI dataset, eliminating manual downloads.
* **Handling Edge Cases (The 'Other' Class):** Programmatically integrated the `tf_flowers` dataset via TFDS. By resizing and labeling these as a third class, the model is trained to reject non-MRI images rather than forcing them into a "Tumor" or "Healthy" prediction.

### 2. High-Performance Data Pipeline (`tf.data`)
* **Optimization:** Implemented `cache()` and `prefetch(tf.data.AUTOTUNE)` to load images asynchronously. This eliminates I/O bottlenecks and drastically speeds up the GPU/CPU training process.
* **On-the-Fly Data Augmentation:** Built a sequential augmentation layer (`RandomFlip`, `RandomRotation`, `RandomZoom`) to artificially expand the dataset, preventing overfitting and making the model invariant to scan orientations.

### 3. Custom Deep CNN Architecture
* **Feature Extraction:** Designed a sequential CNN with 4 stacked `Conv2D` and `MaxPooling2D` blocks to extract hierarchical visual features (from simple edges to complex tumor patterns).
* **Normalization & Regularization:** Included an initial `Rescaling(1./255)` layer for input normalization and a `Dropout(0.4)` layer before the final dense network to ensure strong generalization.

### 4. Advanced Training Strategies
* **Early Stopping Callback:** Configured the training loop to monitor `val_accuracy`. The model automatically halts training if performance stagnates for 3 epochs and restores the best theoretical weights, saving compute resources and preventing overfitting.

---

## 📂 How to Run
1. Clone this repository:
   ```bash
   git clone [Your-Repository-URL]
