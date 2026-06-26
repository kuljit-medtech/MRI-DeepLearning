# ============================================================
# STAGE 7 - Neural Network with Real MRI Data
# Task: Classify MRI pixels as background or brain tissue
# ============================================================

import tensorflow as tf
from tensorflow import keras
import numpy as np
import nibabel as nib
from nilearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

print("=" * 50)
print("Stage 7 - MRI Deep Learning Classifier")
print("=" * 50)

# ============================================================
# STEP 1 - LOAD REAL MRI DATA
# [CONCEPT: Real Data]
# Instead of made-up numbers, we use actual MRI pixel values
# from the ICBM152 brain template we used in previous stages
# ============================================================

print("\nStep 1: Loading real MRI data...")
dataset = datasets.fetch_icbm152_2009()
img = nib.load(dataset.t1)
data = img.get_fdata()

# Take middle slice
slice_idx = data.shape[2] // 2
brain_slice = data[:, :, slice_idx]

# Normalise to 0-1 range
brain_slice = brain_slice / brain_slice.max()
print(f"MRI slice loaded! Shape: {brain_slice.shape}")

# ============================================================
# STEP 2 - CREATE LABELS
# [CONCEPT: Labels / Ground Truth]
# We define background as pixels darker than 0.1
# Everything else is brain tissue
# This gives us hundreds of labelled examples!
# ============================================================

print("\nStep 2: Creating labels...")
pixels = brain_slice.flatten()
labels = (pixels > 0.1).astype(int)  # 0=background, 1=tissue

print(f"Total pixels: {len(pixels)}")
print(f"Background pixels: {np.sum(labels == 0)}")
print(f"Tissue pixels: {np.sum(labels == 1)}")

# ============================================================
# STEP 3 - BALANCE THE CLASSES
# [CONCEPT: Class Balance]
# Take equal numbers of background and tissue examples
# so the network doesn't favour one class
# ============================================================

print("\nStep 3: Balancing classes...")
bg_indices = np.where(labels == 0)[0]
tissue_indices = np.where(labels == 1)[0]

# Take 2000 samples from each class
n_samples = 2000
bg_sample = np.random.choice(bg_indices, n_samples, replace=False)
tissue_sample = np.random.choice(tissue_indices, n_samples, replace=False)

# Combine them
X = np.concatenate([pixels[bg_sample], pixels[tissue_sample]])
y = np.concatenate([np.zeros(n_samples), np.ones(n_samples)])

print(f"Training samples: {len(X)} ({n_samples} background + {n_samples} tissue)")

# ============================================================
# STEP 4 - SPLIT INTO TRAINING AND TESTING
# [CONCEPT: Train/Test Split]
# We train on 80% of data and test on 20% it never saw
# This tells us if the network actually learned or just memorised
# ============================================================

print("\nStep 4: Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training: {len(X_train)} samples")
print(f"Testing: {len(X_test)} samples")

# ============================================================
# STEP 5 - BUILD THE NETWORK
# Same structure as before but now with more neurons
# because we have more complex data
# ============================================================

print("\nStep 5: Building neural network...")
model = keras.Sequential([
    keras.layers.Dense(16, activation='relu', input_shape=(1,)),
    keras.layers.Dense(8, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()

# ============================================================
# STEP 6 - TRAIN THE NETWORK
# ============================================================

print("\nStep 6: Training...")
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# ============================================================
# STEP 7 - EVALUATE
# [CONCEPT: Accuracy]
# How often is the network correct on data it never saw?
# ============================================================

print("\nStep 7: Evaluating...")
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {accuracy*100:.1f}%")
print(f"Test Loss: {loss:.4f}")

# ============================================================
# STEP 8 - VISUALISE RESULTS
# ============================================================

print("\nStep 8: Visualising...")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Accuracy over epochs
axes[0].plot(history.history['accuracy'], label='Training Accuracy')
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
axes[0].set_title('Model Accuracy over Epochs')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True)

# Loss over epochs
axes[1].plot(history.history['loss'], label='Training Loss')
axes[1].plot(history.history['val_loss'], label='Validation Loss')
axes[1].set_title('Model Loss over Epochs')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('training_results.png', dpi=150)
plt.show()
print("\nDone! Results saved as training_results.png")

# ============================================================
# STEP 9 - TEST ON NEW VALUES
# ============================================================

print("\n--- Testing on new brightness values ---\n")
test_values = [0.05, 0.15, 0.5, 0.88]
for val in test_values:
    prediction = model.predict(np.array([val]), verbose=0)[0][0]
    label = "Brain Tissue" if prediction > 0.5 else "Background"
    print(f"Brightness {val:.2f} → Confidence: {prediction:.2f} → {label}")