# Q-Med: Hybrid Quantum Intelligence for X-Ray Analysis

**Q-Med** is a hybrid quantum-classical Artificial Intelligence system designed for automated chest X-ray analysis and pneumonia detection.

The project combines **ResNet18-based deep learning** with a **Variational Quantum Circuit (VQC)** to explore the potential of quantum-enhanced machine learning for medical image classification.

Q-Med provides an interactive web interface where users can upload a chest X-ray and obtain an AI-based prediction, confidence score, and a live comparison between classical and hybrid quantum models.

---

## 🎯 Project Overview

Medical image analysis requires models that can extract meaningful patterns from complex visual data while maintaining computational efficiency.

Q-Med investigates a **hybrid quantum-classical approach** in which classical deep learning is combined with quantum computing techniques.

The system compares:

* **Classical Model:** ResNet18
* **Quantum Model:** Hybrid Variational Quantum Circuit (VQC)

The application evaluates the models using multiple performance metrics, including accuracy, inference latency, training time, and number of model parameters.

---

## 🚀 Key Features

* 🩻 Chest X-ray image upload
* 🔍 Automated pneumonia detection
* 🧠 ResNet18-based classical model
* ⚛️ Hybrid Quantum VQC model
* 📊 Classical vs Quantum model comparison
* 🎯 Prediction confidence score
* ⏱️ Inference latency measurement
* 📦 Model parameter comparison
* 🏋️ Training-time comparison
* 📈 Interactive performance visualization
* 🌐 Flask-based web application
* 💻 Simple browser-based user interface

---

## 🏗️ System Architecture

```text
                    ┌─────────────────────┐
                    │       User          │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Upload Chest X-Ray  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │    Flask Backend    │
                    └──────────┬──────────┘
                               │
                    ┌──────────┴──────────┐
                    │                     │
                    ▼                     ▼
             ┌──────────────┐      ┌──────────────┐
             │   ResNet18   │      │ Hybrid VQC   │
             │   Classical  │      │   Quantum    │
             └──────┬───────┘      └──────┬───────┘
                    │                     │
                    └──────────┬──────────┘
                               ▼
                    ┌─────────────────────┐
                    │ Prediction &        │
                    │ Performance Metrics │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Interactive Results │
                    └─────────────────────┘
```

---

## 🧠 Artificial Intelligence Approach

### 1. ResNet18

**ResNet18** is used as the classical deep learning baseline.

It uses residual connections to enable efficient training of deep neural networks and is widely used for image classification tasks.

In Q-Med, ResNet18 provides the classical reference against which the hybrid quantum model is evaluated.

---

### 2. Hybrid Variational Quantum Circuit

The quantum component uses a **Variational Quantum Circuit (VQC)**.

The hybrid approach combines classical feature processing with parameterized quantum circuits.

```text
X-Ray
  ↓
Image Preprocessing
  ↓
Classical Feature Extraction
  ↓
Feature Encoding
  ↓
Quantum Circuit
  ↓
Variational Quantum Layers
  ↓
Measurement
  ↓
Classification
```

The objective is to investigate whether quantum representations can provide useful classification performance with a compact number of trainable quantum parameters.

---

## 📊 Model Comparison

Q-Med provides a live comparison between the classical and hybrid quantum approaches.

| Metric           | ResNet18 | Hybrid VQC |
| ---------------- | -------: | ---------: |
| Accuracy         |        ✓ |          ✓ |
| Inference Time   |        ✓ |          ✓ |
| Model Parameters |        ✓ |          ✓ |
| Training Time    |        ✓ |          ✓ |
| Prediction       |        ✓ |          ✓ |
| Confidence Score |        — |          ✓ |

The web interface presents these metrics dynamically after an X-ray is analyzed.

---

## 📈 Interactive Dashboard

After uploading an X-ray, Q-Med displays:

### AI Prediction

The system provides the predicted class, such as:

```text
Pneumonia
```

or

```text
Normal
```

### Quantum Confidence

The hybrid model provides a confidence score associated with its prediction.

### Performance Metrics

The application compares:

```text
Accuracy
Inference Latency
Model Parameters
Training Time
```

### Visualization

An interactive Chart.js visualization presents the comparison between the classical and hybrid quantum approaches.

---

## 🔬 Complete Workflow

```text
                  Chest X-Ray
                       │
                       ▼
              Image Preprocessing
                       │
                       ▼
              Feature Extraction
                       │
              ┌────────┴────────┐
              │                 │
              ▼                 ▼
          ResNet18           Hybrid VQC
          Classical           Quantum
              │                 │
              ▼                 ▼
         Prediction          Prediction
              │                 │
              └────────┬────────┘
                       ▼
              Performance Analysis
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
       Accuracy      Latency     Parameters
                       │
                       ▼
               Interactive Dashboard
```

---

## 🛠️ Technology Stack

### Frontend

* HTML5
* CSS3
* JavaScript
* Chart.js

### Backend

* Python
* Flask

### Deep Learning

* PyTorch
* ResNet18

### Quantum Machine Learning

* Variational Quantum Circuits
* Quantum Machine Learning concepts
* Hybrid quantum-classical architecture

### Development Environment

* VS Code
* Python
* Git
* GitHub

---

## 📁 Project Structure

```text
Quantum_Medical_AI/
│
├── app.py
│
├── qmed_v2_90plus.pth
│
├── .gitignore
│
├── README.md
│
├── templates/
│   └── index.html
│
└── test_samples/
    │
    ├── normal/
    │   ├── IM-0001-0001.jpeg
    │   ├── IM-0005-0001.jpeg
    │   ├── IM-0011-0001-0001.jpeg
    │   └── ...
    │
    └── pneumonia/
        ├── person100_bacteria_475.jpeg
        ├── person101_bacteria_484.jpeg
        ├── person104_bacteria_492.jpeg
        └── ...
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Quantum-Medical-AI.git
```

Navigate to the project:

```bash
cd Quantum-Medical-AI
```

---

### 2. Install Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

If a `requirements.txt` file is not present, install the dependencies required by the application and model environment.

---

## ▶️ Running the Application

Start the Flask backend:

```bash
python app.py
```

After starting the server, open the local application in your browser:

```text
http://127.0.0.1:5000
```

---

## 🖥️ Using Q-Med

### Step 1

Open the Q-Med web application.

### Step 2

Click:

```text
CLICK TO UPLOAD X-RAY
```

### Step 3

Select a chest X-ray image.

### Step 4

Click:

```text
RUN LIVE COMPARISON
```

### Step 5

The backend processes the uploaded image and returns the model results.

### Step 6

The dashboard displays:

* AI prediction
* Quantum confidence
* ResNet18 accuracy
* VQC accuracy
* Inference latency
* Model parameters
* Training time
* Comparative visualization

---

## ⚛️ Why Hybrid Quantum AI?

Traditional deep learning models can require a large number of trainable parameters and significant computational resources.

Hybrid quantum-classical machine learning explores another approach by combining the strengths of classical neural networks with quantum circuits.

Q-Med investigates:

```text
Classical Feature Learning
          +
Quantum Representation
          ↓
Hybrid Intelligence
```

The project aims to study the potential of compact quantum parameterizations for medical image classification.

---

## 📊 Performance Analysis

The system dynamically compares the models based on:

### Accuracy

Measures the classification performance of the models.

### Inference Latency

Measures how long each model takes to produce a prediction.

### Number of Parameters

Provides an indication of model size and parameter efficiency.

### Training Time

Compares the estimated time required to train the models.

These metrics help demonstrate the differences between conventional deep learning and the hybrid quantum approach.

---

## 🔮 Future Scope

The Q-Med prototype can be extended in several directions:

* Support for additional chest X-ray abnormalities
* Multi-class medical image classification
* Larger and more diverse datasets
* Improved quantum feature encoding
* More advanced Variational Quantum Circuits
* Explainable AI using Grad-CAM and related methods
* Integration with radiology reporting systems
* Cloud-based deployment
* Mobile and edge deployment
* Evaluation using external clinical datasets
* Extension to other medical imaging modalities such as CT and MRI

---

## ⚠️ Disclaimer

Q-Med is an **experimental research and educational prototype**.

It is not intended to replace professional medical diagnosis, clinical decision-making, or examination by a qualified healthcare professional.

The predictions generated by the system should not be used as the sole basis for medical treatment or diagnosis.

---

## 👥 Team

### Q-Med Team

| Team Member                |
| -------------------------- |
| **Hima Bindu Guru**        |
| **P. Sai Rupa Sri**        |
| **J. Siri Chandana Priya** |

### Project

**Q-Med: Hybrid Quantum Intelligence for X-Ray Analysis**

---

## 🎓 Project Objective

The primary objective of Q-Med is to explore the application of **hybrid quantum-classical machine learning** to medical X-ray analysis and investigate how quantum computing techniques can complement classical deep learning architectures.

The project demonstrates an end-to-end pipeline:

```text
Medical Image
      ↓
AI Processing
      ↓
Classical + Quantum Models
      ↓
Prediction
      ↓
Performance Comparison
      ↓
Interactive Visualization
```

---

## ⭐ Acknowledgement

This project was developed as an academic and research-oriented exploration of **Artificial Intelligence, Deep Learning, and Quantum Machine Learning** for healthcare applications.

---

## 📌 Keywords

```text
Quantum Machine Learning
Quantum AI
Hybrid Quantum-Classical AI
Variational Quantum Circuit
VQC
Medical AI
Medical Image Analysis
Chest X-Ray
Pneumonia Detection
ResNet18
Deep Learning
Computer Vision
Quantum Computing
Healthcare AI
```

---

## 📜 License

This project currently does not specify a license.

If you intend to allow others to reuse, modify, or distribute the project, an appropriate open-source license can be added later.
