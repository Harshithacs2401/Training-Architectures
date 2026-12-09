# 🧠 Deep Learning Training Architectures – PyTorch

<p align="center">
  **A Modular Deep Learning Framework for Model Development, Training, Evaluation & Inference**
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue?logo=python" />
  <img src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c?logo=pytorch" />
  <img src="https://img.shields.io/badge/Domain-Deep%20Learning-purple" />
  <img src="https://img.shields.io/badge/Status-Development-orange" />
</p>

---

## 📌 Project Overview

**Deep Learning Training Architectures** is a modular PyTorch-based framework designed to implement, configure, train, evaluate, and perform inference using different deep learning architectures.

The framework separates model architectures, dataset processing, loss functions, optimization strategies, training workflows, and evaluation components into independent modules.

It supports multiple neural network architecture implementations, including:

- Convolutional Neural Networks (CNN)
- Residual Networks (ResNet)
- Long Short-Term Memory Networks (LSTM)
- Transformers
- U-Net

The primary objective is to establish a reusable training architecture where different models and training configurations can be managed without tightly coupling the entire pipeline to a single architecture.

The framework uses YAML-based configuration files to organize dataset settings, model parameters, loss functions, optimizers, and training configurations.

## 🎯 Project Objectives

- Develop a modular deep learning training framework.
- Implement multiple neural network architectures.
- Separate model architecture from training logic.
- Support configurable dataset loading and preprocessing.
- Implement reusable loss functions for different learning tasks.
- Integrate optimizers and learning rate schedulers.
- Develop a structured training and validation pipeline.
- Implement checkpoint management for model persistence.
- Evaluate trained models using appropriate performance metrics.
- Support model inference using trained checkpoints.
- Improve reusability and maintainability of deep learning workflows.

---

## 🏗️ System Architecture

The framework follows a modular architecture consisting of independent components.

```text
                CONFIGURATION
                      |
                      ▼
              DATASET PIPELINE
                      |
                      ▼
              MODEL ARCHITECTURE
                      |
                      ▼
               LOSS FUNCTION
                      |
                      ▼
                OPTIMIZER
                      |
                      ▼
              TRAINING ENGINE
                      |
             ┌────────┴────────┐
             ▼                 ▼
         VALIDATION        CHECKPOINTS
             |                 |
             └────────┬────────┘
                      |
                      ▼
                 EVALUATION
                      |
                      ▼
                   INFERENCE
                      |
                      ▼
                MODEL OUTPUT
```

## 🧩 Supported Deep Learning Architectures

The framework contains separate implementations for different neural network architectures.

| Architecture | Implementation | Primary Application |
|---|---|---|
| CNN | `cnn.py` | Image feature extraction and classification |
| ResNet | `resnet.py` | Deep feature learning using residual connections |
| LSTM | `lstm.py` | Sequential data and time-series learning |
| Transformer | `transformer.py` | Attention-based representation learning |
| U-Net | `unet.py` | Pixel-level image segmentation |

Each architecture is maintained independently, allowing the model implementation to be separated from the training pipeline.

## ⚙️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Numerical Computing | NumPy |
| Configuration Management | YAML |
| Dataset Processing | PyTorch Dataset & DataLoader |
| Model Optimization | PyTorch Optimizers |
| Model Evaluation | Custom Evaluation Metrics |
| Checkpoint Management | PyTorch Model Checkpoints |

---

## 📂 Repository Structure

```text
Training-Architectures-main/
│
├── LICENSE
├── README.md
│
├── .vscode/
│   └── settings.json
│
├── checkpoints/
│   ├── best.pt
│   └── last.pt
│
├── data/
│   └── cifar-10-python.tar.gz
│
└── pytorch/
    │
    ├── evaluate.py
    ├── inference.py
    ├── tasting_dataset.py
    ├── train.py
    │
    ├── configs/
    │   ├── data.yaml
    │   ├── loss.yaml
    │   ├── model.yaml
    │   ├── optimizer.yaml
    │   └── training.yaml
    │
    └── src/
        │
        ├── data/
        │   ├── dataloader.py
        │   ├── dataset.py
        │   ├── transforms.py
        │   └── __init__.py
        │
        ├── evaluation/
        │   ├── evaluator.py
        │   ├── metrics.py
        │   └── __init__.py
        │
        ├── losses/
        │   ├── classification.py
        │   ├── custom.py
        │   ├── regression.py
        │   ├── segmentation.py
        │   └── __init__.py
        │
        ├── models/
        │   ├── layers.py
        │   ├── model.py
        │   ├── __init__.py
        │   │
        │   └── architectures/
        │       ├── cnn.py
        │       ├── lstm.py
        │       ├── resnet.py
        │       ├── transformer.py
        │       └── unet.py
        │
        ├── optimzers/
        │   ├── optimize.py
        │   ├── scheduler.py
        │   └── __init__.py
        │
        ├── training/
        │   ├── checkpoint.py
        │   ├── loader_process.py
        │   ├── trainer.py
        │   ├── train_loop.py
        │   ├── validation.py
        │   └── __init__.py
        │
        └── utils/
            ├── device.py
            └── seed.py
```

## 📁 Core Module Description

### 1. Data Processing – `src/data/`

Responsible for dataset loading, preprocessing, and batch preparation.

| File | Responsibility |
|---|---|
| `dataset.py` | Dataset implementation |
| `dataloader.py` | DataLoader and batch preparation |
| `transforms.py` | Input data transformations |

### 2. Model Architectures – `src/models/`

Contains the implementations of different deep learning models.

| File | Responsibility |
|---|---|
| `model.py` | Model integration and management |
| `layers.py` | Reusable neural network layers |
| `architectures/cnn.py` | CNN architecture |
| `architectures/resnet.py` | Residual network |
| `architectures/lstm.py` | Recurrent neural network |
| `architectures/transformer.py` | Transformer architecture |
| `architectures/unet.py` | Image segmentation architecture |

### 3. Loss Functions – `src/losses/`

Contains loss implementations for different learning tasks.

| File | Responsibility |
|---|---|
| `classification.py` | Classification losses |
| `regression.py` | Regression losses |
| `segmentation.py` | Segmentation losses |
| `custom.py` | Custom loss implementations |

### 4. Optimization – `src/optimzers/`

Contains optimization and learning rate scheduling components.

| File | Responsibility |
|---|---|
| `optimize.py` | Optimizer configuration |
| `scheduler.py` | Learning rate scheduling |

### 5. Training Engine – `src/training/`

Manages the model training lifecycle.

| File | Responsibility |
|---|---|
| `trainer.py` | Training orchestration |
| `train_loop.py` | Training loop implementation |
| `validation.py` | Model validation |
| `checkpoint.py` | Model checkpoint management |
| `loader_process.py` | Training data loading process |

### 6. Evaluation – `src/evaluation/`

Responsible for measuring model performance.

| File | Responsibility |
|---|---|
| `evaluator.py` | Evaluation workflow |
| `metrics.py` | Performance metric implementations |

### 7. Utilities – `src/utils/`

Provides common utilities.

| File | Responsibility |
|---|---|
| `device.py` | Device selection and management |
| `seed.py` | Random seed configuration |

---

## 🔄 End-to-End Training Workflow

The framework is organized around the following training lifecycle.

**01. Configuration Management**

Load dataset, model, loss, optimizer, and training parameters from YAML configuration files.

**02. Dataset Preparation**

Load the dataset, apply transformations, and prepare training and validation batches.

**03. Architecture Selection**

Select the required architecture, such as CNN, ResNet, LSTM, Transformer, or U-Net.

**04. Model Initialization**

Initialize the model and configure the required computation device.

**05. Loss Function Configuration**

Select the appropriate loss implementation based on the learning task.

**06. Optimizer Configuration**

Initialize the optimizer and learning rate scheduler.

**07. Model Training**

Execute the training loop, calculate losses, perform backpropagation, and update model parameters.

**08. Validation**

Evaluate the model on validation data to monitor its performance during training.

**09. Checkpoint Management**

Save model checkpoints, including the best-performing and latest training states.

**10. Evaluation & Inference**

Evaluate the trained model and generate predictions using the inference pipeline.

---

## ⚙️ Configuration Management

The framework uses YAML files to separate training configurations from implementation logic.

| Configuration | Purpose |
|---|---|
| `data.yaml` | Dataset and data processing settings |
| `model.yaml` | Model architecture parameters |
| `loss.yaml` | Loss function configuration |
| `optimizer.yaml` | Optimizer settings |
| `training.yaml` | Training parameters |

This approach makes it easier to organize and modify model configurations independently.

## 💾 Model Checkpoint Management

The framework contains a checkpoint directory:

```text
checkpoints/
│
├── best.pt
└── last.pt
```

| Checkpoint | Purpose |
|---|---|
| `best.pt` | Best-performing model checkpoint |
| `last.pt` | Latest saved training checkpoint |

These checkpoints can be used for subsequent evaluation and inference, subject to the model-loading implementation.

## 🚀 Installation & Setup

### Prerequisites

- Python 3.9 or compatible version
- PyTorch
- pip
- Git

### 1. Clone Repository

```bash
git clone https://github.com/your-username/Training-Architectures.git
```

### 2. Navigate to the Project

```bash
cd Training-Architectures-main
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

Install PyTorch using the official installation selector:

https://pytorch.org/get-started/locally/

Install the additional dependencies required by the implementation:

```bash
pip install numpy pyyaml matplotlib scikit-learn
```

---

## ▶️ Running the Framework

Navigate to the PyTorch implementation:

```bash
cd pytorch
```

### Step 1: Dataset Preparation

```bash
python tasting_dataset.py
```

### Step 2: Model Training

```bash
python train.py
```

### Step 3: Model Evaluation

```bash
python evaluate.py
```

### Step 4: Model Inference

```bash
python inference.py
```

*Note: These commands follow the available top-level script names. Actual arguments, configuration selection, dataset paths, and execution requirements depend on their implementations.*

---

## 📊 Learning Tasks & Applications

The framework includes modules for multiple learning paradigms.

| Learning Task | Related Modules | Potential Applications |
|---|---|---|
| Classification | CNN, ResNet, classification loss | Image classification |
| Regression | Regression loss | Continuous value prediction |
| Segmentation | U-Net, segmentation loss | Pixel-level object extraction |
| Sequential Learning | LSTM | Time-series prediction |
| Attention-Based Learning | Transformer | Sequence and representation learning |

## 🔮 Future Enhancements

- Add additional CNN and Transformer architectures.
- Implement transfer learning and pretrained model support.
- Introduce automated hyperparameter tuning.
- Add experiment tracking and training visualization.
- Integrate TensorBoard or MLflow.
- Implement model profiling and benchmarking.
- Add ONNX model export.
- Introduce Docker-based training environments.
- Integrate cloud-based training workflows.
- Implement automated model deployment and monitoring.

## 🤝 Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Implement your changes.
4. Commit your changes.
5. Submit a pull request.

## 📄 License

Refer to the `LICENSE` file included in this repository for licensing information.

---

## 👩‍💻 Author

**Harshitha CS**

- GitHub: [Harshithacs2401](https://github.com/Harshithacs2401)
- LinkedIn: [Connect on LinkedIn](https://www.linkedin.com/in/harshitha-cs-959b6a222/)

---

<p align="center">
  **Building reusable deep learning systems through modular architectures and structured training pipelines.**
</p>

<p align="center">
  ⭐ If you find this project useful, consider giving it a star!
</p>
