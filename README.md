# MRI Brain Tissue Deep Learning Classifier

A neural network built with TensorFlow and Keras that classifies MRI brain tissue from pixel intensity values, achieving 97% test accuracy.

![Training Results](training_results.png)

## Results

- **Test Accuracy: 97%**
- **Test Loss: 0.097**
- No overfitting — training and validation curves match closely

## What it does

1. Loads real MRI brain scan (ICBM152 standard template)
2. Extracts pixel brightness values from middle brain slice
3. Creates balanced dataset (2000 background + 2000 tissue samples)
4. Trains a neural network to classify pixels as background or brain tissue
5. Evaluates on unseen test data
6. Visualises training accuracy and loss curves

## Network Architecture

```
Input (brightness value)
    ↓
Dense Layer (16 neurons, ReLU)
    ↓
Dense Layer (8 neurons, ReLU)
    ↓
Output Layer (1 neuron, Sigmoid)
    ↓
Background or Brain Tissue
```

## Technologies Used

- **Python 3.13**
- **TensorFlow & Keras** — neural network building and training
- **NiBabel** — MRI file handling
- **NumPy** — numerical processing
- **Scikit-learn** — train/test splitting and data preprocessing
- **Matplotlib** — training visualisation
- **Nilearn** — neuroimaging datasets

## Installation

```bash
git clone https://github.com/kuljit-medtech/mri-deeplearning.git
cd mri-deeplearning
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install tensorflow numpy matplotlib scikit-learn nibabel nilearn pandas
```

## Usage

```bash
python neural_network.py
```

## Sample Output

```
Test Accuracy: 97.0%
Test Loss: 0.0966

Brightness 0.05 → Confidence: 0.05 → Background
Brightness 0.15 → Confidence: 0.50 → Brain Tissue
Brightness 0.50 → Confidence: 1.00 → Brain Tissue
Brightness 0.88 → Confidence: 1.00 → Brain Tissue
```

## About

Developed by **Kuljit Singh** — MS student at Otto Von Guericke University, Magdeburg, Germany.

Part of a medical imaging portfolio focusing on MRI processing, quality assurance and AI-based analysis.

- 🔗 [GitHub](https://github.com/kuljit-medtech)
- 🔗 [LinkedIn](https://www.linkedin.com/in/kuljit-singh-021252197/)
- 🔗 [MRI Brain Viewer](https://github.com/kuljit-medtech/mri-brain-viewer)
- 🔗 [hazen Contribution](https://github.com/GSTT-CSC/hazen/pull/516)
- 🔗 [MRI Segmentation](https://github.com/kuljit-medtech/mri-segmentation)
- 🔗 [MRI Analysis](https://github.com/kuljit-medtech/mri-analysis)
- 🔗 [MRI Web App](https://github.com/kuljit-medtech/MRI-webapp)
- 🔗 [Live Demo](https://kuljit-medtech-mri-webapp.streamlit.app)
