# COVID-19 Chest X-Ray Classification

This project implements a deep learning-based classification system to detect **COVID-19**, **Pneumonia**, and **Normal** chest X-ray images. The models leverage both **custom CNNs** and **transfer learning architectures** such as **VGG16** and **MobileNetV2** for improved accuracy and generalization.

## Overview

The goal of this project is to build a robust image classification pipeline that can assist in automated diagnosis from chest X-ray images. The project supports modular training, evaluation, and visualization of model performance.

## Features

- **Custom CNN** implementation for baseline comparison
- **Transfer Learning** with pretrained models (VGG16, MobileNetV2)
- **Automated training and validation** with configurable hyperparameters
- **Performance visualization** (loss curves, confusion matrices, accuracy metrics)
- **Easy integration** with new datasets or models

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/akhoundzadeh-m/CovidXrayClassification.git
   cd CovidXrayClassification
   ```

2. install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### **Run Training**

To train a model (e.g., VGG16 or MobileNetV2), execute:

```bash
python src/train.py --arch {"cnn" or "vgg16" or "mobilenetv2"}
```

### **Evaluate Model**

After training, evaluate the model performance:

```bash
python src/evaluate.py --arch {"cnn" or "vgg16" or "mobilenetv2"} --weights {"path to weights"}
```

### **Jupyter Notebook**

Alternatively, you can run and explore results interactively using:

```
notebooks/CovidXrayClassification.ipynb
```

## Dataset

This project uses the **Chest X-ray (COVID-19 & Pneumonia)** dataset from Kaggle (by [prashant268](https://www.kaggle.com/datasets/prashant268/chest-xray-covid19-pneumonia/data)) as the benchmark dataset for training and evaluation.

### Dataset Overview

- The dataset contains chest X-ray images categorized into **three classes**:
  1. **COVID-19**
  2. **Pneumonia**
  3. **Normal (healthy lungs)**
- Each class’s images are organized into separate folders for **training** and **testing**.

### Usage in This Project

1. **Download & Structure**

   - Download the dataset from Kaggle and arrange it as follows:
     ```
     dataset/
     ├── train/
     │   ├── COVID19/
     │   ├── PNEUMONIA/
     │   └── NORMAL/
     └── test/
         ├── COVID19/
         ├── PNEUMONIA/
         └── NORMAL/
     ```

2. **Preprocessing**

   - Images are resized, normalized, and optionally augmented (e.g., random flips and rotations) inside `dataset.py`.
   - The data loader ensures balanced batching and proper shuffling for robust training.

3. **Train/Test Splits**

   - The **train** directory is used for training and validation.
   - The **test** directory is reserved for final evaluation.
   - Evaluation metrics include **accuracy**, **precision**, **recall**, **F1-score**, and **confusion matrices**.

4. **Limitations & Considerations**
   - Some classes have fewer samples, so **data augmentation** is essential to reduce overfitting.
   - Variations in X-ray quality and acquisition conditions may introduce domain noise.
   - COVID-19 and pneumonia can exhibit overlapping visual patterns — model interpretability tools (like **Grad-CAM**) are useful for verifying predictions.
