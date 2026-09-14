# 🍎 Fruit Freshness Detection Using CNN

A deep learning project that uses a **Convolutional Neural Network (CNN)** to classify fruits as **Fresh** or **Rotten** from images.

The model is trained on fruit images and learns visual features such as **color, texture, spots, and surface appearance** to determine whether a fruit is fresh or rotten.

---

## 📌 Project Overview

Fruit quality inspection is an important task in agriculture, food processing, supermarkets, and supply chains. Manual inspection can be time-consuming and subjective.

This project uses **Computer Vision and Deep Learning** to automate the process.

The CNN model takes an image of a fruit as input and predicts:

* ✅ **Fresh**
* ❌ **Rotten**

---

## 🚀 Features

* Image-based fruit classification
* CNN-based deep learning model
* Binary classification: Fresh vs Rotten
* Image preprocessing and normalization
* Data augmentation to improve generalization
* Model training and validation
* Prediction on new/unseen images
* Performance evaluation using accuracy and loss

---

## 🛠️ Technologies Used

* **Python**
* **TensorFlow**
* **Keras**
* **NumPy**
* **Matplotlib**
* **Google Colab**
* **Streamlit** 

---

## 🧠 Model Architecture

The project uses a **Convolutional Neural Network (CNN)**.

A typical architecture used in the project consists of:

```text
Input Image
     ↓
Convolution Layer
     ↓
ReLU Activation
     ↓
Max Pooling
     ↓
Convolution Layer
     ↓
ReLU Activation
     ↓
Max Pooling
     ↓
Flatten
     ↓
Dense Layer
     ↓
Dropout
     ↓
Output Layer
     ↓
Fresh / Rotten
```

### Why CNN?

CNNs are particularly effective for image classification because they automatically learn important visual features from images.

For example:

* Early layers learn edges and simple shapes.
* Middle layers learn textures and patterns.
* Deeper layers learn more complex fruit characteristics.
* The final layer performs the classification.

---

## 📂 Dataset(from kaggle)
### Image Preprocessing

Before being passed to the CNN, images are processed using steps such as:

* Resizing images to a fixed size
* Converting images into numerical arrays
* Normalizing pixel values
* Data augmentation

Example:

```python
image_size = (224, 224)

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)
```

Data augmentation helps the model learn from different variations of the same type of image and can reduce overfitting.

---

## 🏋️ Model Training

The CNN is trained using the prepared training dataset.

The model uses:

* **Optimizer:** Adam
* **Loss Function:** Binary Crossentropy
* **Evaluation Metric:** Accuracy
* **Activation Function:** ReLU
* **Output Activation:** Sigmoid
---

## 📊 Model Evaluation

The model performance can be evaluated using:

* Training Accuracy
* Validation Accuracy
* Training Loss
* Validation Loss
* Confusion Matrix
* Precision
* Recall
* F1 Score

---

## 🔍 Prediction

After training, the model can be used to classify a new fruit image.

---


