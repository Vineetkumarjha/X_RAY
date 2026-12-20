# AlexNet-Based Chest X-Ray Classification

A deep learning mini-project that explores **chest X-ray image classification** using an AlexNet-inspired Convolutional Neural Network (CNN) built with PyTorch. The model is designed to distinguish between two image categories: **NORMAL** and **PNEUMONIA**.

The project demonstrates image preprocessing, dataset splitting, CNN architecture design, model training, loss monitoring, and prediction on individual chest X-ray images.

> **Important:** This is an educational experiment, not a clinically validated diagnostic system. The current notebook also contains evaluation and prediction issues described in the [Implementation Notes](#implementation-notes) section. Its printed accuracy should not be interpreted as reliable model performance.

---

## Project Overview

Chest X-ray images are commonly used by healthcare professionals to examine lung conditions. This project applies deep learning to classify X-ray images into two dataset categories:

- **NORMAL** – Chest X-ray images labelled as normal.
- **PNEUMONIA** – Chest X-ray images labelled as pneumonia.

An AlexNet-inspired CNN learns visual features from the images through convolutional and pooling layers, followed by fully connected layers for classification.

| Project detail | Description |
|---|---|
| Project name | AlexNet-Based Chest X-Ray Classification |
| Project type | Deep Learning |
| Task | Binary image classification |
| Framework | PyTorch |
| Model | AlexNet-inspired CNN |
| Input image size | 227 × 227 pixels |
| Dataset classes | NORMAL, PNEUMONIA |
| Batch size | 32 |
| Training epochs | 10 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | BCEWithLogitsLoss |

## Objectives

- Load and prepare chest X-ray images for deep learning.
- Resize and normalize images before passing them to the network.
- Divide the dataset into training, validation, and test subsets.
- Build an AlexNet-inspired CNN architecture using PyTorch.
- Train the network to learn features from chest X-ray images.
- Monitor training and validation loss across epochs.
- Save the model checkpoint with the lowest recorded validation loss.
- Explore predictions on individual chest X-ray images.

## Dataset

The notebook loads the image dataset using `torchvision.datasets.ImageFolder`.

**Expected dataset location in the notebook:** `../Datasets/chest_xray`

The directory should contain one subfolder per class:

```text
chest_xray/
├── NORMAL/
│   ├── image_1.jpeg
│   ├── image_2.jpeg
│   └── ...
│
└── PNEUMONIA/
    ├── image_1.jpeg
    ├── image_2.jpeg
    └── ...
```

`ImageFolder` assigns class indices based on alphabetical folder names. In this notebook, the class mapping is:

| Class index | Class label |
|---:|---|
| 0 | NORMAL |
| 1 | PNEUMONIA |

The notebook reports **5,808 images** in total:

| Subset | Split | Number of images |
|---|---:|---:|
| Training | 80% | 4,646 |
| Validation | 10% | 580 |
| Testing | 10% | 582 |
| **Total** | **100%** | **5,808** |

The split is created with `random_split` and a fixed generator seed of `42`.

## Technologies and Libraries

- **Python** – Main programming language
- **PyTorch** – Neural network development and training
- **Torchvision** – Image transformations and dataset loading
- **NumPy** – Numerical operations
- **Pandas** – Data handling library imported in the notebook
- **Matplotlib** – Displaying chest X-ray images
- **Pillow (PIL)** – Opening and processing image files

## Model Architecture

The notebook defines a CNN inspired by the original AlexNet architecture. It contains a feature-extraction section and a classification section.

### 1. Convolutional Layers

The convolutional section extracts visual patterns and features from the input X-ray images.

| Layer | Configuration |
|---|---|
| Convolution 1 | 3 input channels, 96 output channels, 11 × 11 kernel, stride 4 |
| Max Pooling 1 | 3 × 3 kernel, stride 2 |
| Convolution 2 | 96 input channels, 256 output channels, 5 × 5 kernel, padding 2 |
| Max Pooling 2 | 3 × 3 kernel, stride 2 |
| Convolution 3 | 256 input channels, 384 output channels, 3 × 3 kernel, padding 1 |
| Convolution 4 | 384 input channels, 384 output channels, 3 × 3 kernel, padding 1 |
| Convolution 5 | 384 input channels, 256 output channels, 3 × 3 kernel, padding 1 |
| Max Pooling 3 | 3 × 3 kernel, stride 2 |

ReLU activation is applied after each convolutional layer.

### 2. Fully Connected Layers

The extracted feature maps are flattened and passed through fully connected layers:

- Dropout with probability 0.5.
- Fully connected layer with 4,096 neurons and ReLU activation.
- Dropout with probability 0.5.
- Fully connected layer with 4,096 neurons and ReLU activation.
- Final fully connected layer with one output.

The final layer produces a single logit, intended for binary classification with `BCEWithLogitsLoss`.

## Project Workflow

### 1. Image Preprocessing

Each image is processed using the following transformations:

- Resize to 227 × 227 pixels.
- Convert the image into a PyTorch tensor.
- Normalize the three RGB channels using a mean of 0.5 and standard deviation of 0.5.

### 2. Dataset Splitting

The complete dataset is divided into training, validation, and test subsets using an 80:10:10 ratio. A fixed random seed is used to make the split reproducible.

### 3. Model Training

The CNN is trained using:

- **Optimizer:** Adam
- **Learning rate:** 0.001
- **Loss function:** Binary Cross-Entropy with Logits (`BCEWithLogitsLoss`)
- **Batch size:** 32
- **Epochs:** 10

During each epoch, the notebook calculates training loss and validation loss. The model weights are saved to `BestAlexXray.pt` whenever the recorded validation loss improves.

### 4. Model Testing

The notebook loads the saved checkpoint and runs inference on the test data. It then attempts to compare predicted class indices with the actual labels.

See the implementation notes below for an important correction required before treating this evaluation as valid.

### 5. Prediction on Individual Images

The notebook also demonstrates loading individual images, applying the same resize and normalization transformations, and passing them through the trained model.

The example image filenames used in the notebook are:

- `Normal_Chest_image.png`
- `PneumoniaImage.png`
- `Pneumonia.png`

These images must be available in the notebook's working directory for the example prediction cells to run.

## Training Observations

The notebook records the following training and validation losses:

| Epoch | Training loss | Validation loss |
|---:|---:|---:|
| 0 | 0.5331 | 0.3498 |
| 1 | 0.5773 | 0.5254 |
| 2 | 0.2729 | 0.2191 |
| 3 | 0.2046 | 0.1726 |
| 4 | 0.1920 | 0.1681 |
| 5 | 0.1571 | 0.1478 |
| 6 | 0.1709 | 0.1852 |
| 7 | 0.1652 | 0.1660 |
| 8 | 0.1552 | 0.1723 |
| 9 | 0.1530 | 0.1971 |

The lowest recorded validation loss is approximately **0.1478 at epoch 5**. The notebook saves the checkpoint when validation loss reaches a new minimum.

The notebook prints a test accuracy of approximately **28.35%**. However, the current prediction logic is incompatible with the model's one-logit output, so this number is not a valid measure of classification performance.

## Implementation Notes

The notebook is an experimental implementation and needs a few corrections before its evaluation results can be trusted:

1. **Output and prediction mismatch:** The final layer returns one logit per image, and the model uses `BCEWithLogitsLoss`. However, testing uses `torch.max(outputs, dim=1)`. With a single output column, this always returns class index `0`. For binary classification, use a sigmoid threshold (for example, logit greater than zero) to obtain class predictions. Alternatively, change the final layer to two output neurons and use `CrossEntropyLoss`.

2. **Validation loader uses the test subset:** The notebook creates `val_dataset`, but `valLoader` is initialized with `test_dataset`. This means the test subset is used for validation during training and checkpoint selection. Use `val_dataset` for validation and reserve `test_dataset` for final evaluation.

3. **Validation metric:** Calculate and report final test metrics only after model selection. Useful measures include accuracy, precision, recall, F1-score, and a confusion matrix.

4. **Dataset splitting:** If the dataset has an uneven class distribution, use a stratified split to preserve class proportions across training, validation, and test subsets.

5. **Clinical limitations:** A model trained on a particular image dataset may not generalize to images from other hospitals, scanners, or patient populations. Clinical use requires independent validation, bias assessment, and qualified medical oversight.

## Repository Structure

```text
AlexNet-Chest-XRay-Classification/
│
├── Alexnet.ipynb
├── BestAlexXray.pt
├── Normal_Chest_image.png
├── PneumoniaImage.png
├── Pneumonia.png
├── README.md
│
└── chest_xray/
    ├── NORMAL/
    └── PNEUMONIA/
```

The checkpoint and example images are shown as expected project assets; they must be added separately if they are not already included in the repository. The dataset may also need to be downloaded separately.

## How to Run the Project

### 1. Clone the repository

```bash
git clone <repository-url>
cd AlexNet-Chest-XRay-Classification
```

### 2. Install dependencies

Install PyTorch and Torchvision using the instructions for your operating system and hardware from the official PyTorch website. Then install the remaining packages:

```bash
pip install numpy pandas matplotlib pillow jupyter
```

### 3. Arrange the dataset

Place the dataset in the directory expected by the notebook:

```text
../Datasets/chest_xray/
```

Alternatively, update the path in the `ImageFolder` cell to match your local directory.

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Run the notebook

Open `Alexnet.ipynb` and execute the cells in order. Training creates the `BestAlexXray.pt` checkpoint in the current working directory.

## Future Improvements

- Correct the binary classification prediction and evaluation logic.
- Use separate training, validation, and test data correctly.
- Add accuracy, precision, recall, F1-score, and confusion-matrix visualizations.
- Apply data augmentation to improve robustness.
- Use learning-rate scheduling and early stopping.
- Compare the AlexNet-inspired CNN with other architectures such as VGG and ResNet.
- Add GPU support and configurable training settings.
- Build a simple interface for testing individual X-ray images.

## Disclaimer

This project is intended for learning and experimentation in deep learning and medical image classification. It is **not a medical device** and must not be used to diagnose pneumonia, make treatment decisions, or replace assessment by a qualified healthcare professional.
