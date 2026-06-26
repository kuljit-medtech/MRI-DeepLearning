# ============================================================
# STAGE 7 - First Neural Network
# Task: Classify MRI pixel brightness as tissue or background
# ============================================================

# [CONCEPT: Library Import]
# TensorFlow is the engine. Keras lives inside it - it's the
# friendly interface we use to build neural networks easily.
import tensorflow as tf
from tensorflow import keras
import numpy as np

# ============================================================
# STEP 1 - CREATE TRAINING DATA
# [CONCEPT: Training Data]
# We are giving the network examples to learn from.
# X = inputs (pixel brightness, 0.0 = dark, 1.0 = bright)
# y = correct answers (0 = background, 1 = brain tissue)
# ============================================================

X = np.array([0.1, 0.2, 0.15, 0.8, 0.9, 0.85, 0.75, 0.05])
y = np.array([0,   0,   0,    1,   1,   1,    1,    0   ])

# ============================================================
# STEP 2 - BUILD THE NETWORK
# [CONCEPT: Layers]
# Sequential = layers stacked one after another
# Dense = every neuron connects to every neuron in next layer
# ============================================================

model = keras.Sequential([

    # [CONCEPT: Hidden Layer + Activation Function]
    # 4 neurons, each receiving the brightness value
    # activation='relu' = our ReLU function from the lesson!
    # input_shape=(1,) = we are passing 1 number (brightness)
    keras.layers.Dense(4, activation='relu', input_shape=(1,)),

    # [CONCEPT: Output Layer]
    # 1 neuron = one answer (tissue or background?)
    # activation='sigmoid' = squashes output between 0 and 1
    # Think of it as: "how confident am I this is tissue?"
    keras.layers.Dense(1, activation='sigmoid')
])

# ============================================================
# STEP 3 - COMPILE THE MODEL
# [CONCEPT: Loss Function + Optimizer]
# loss = how we measure how wrong the network is
# optimizer = the method for adjusting weights (gradient descent)
# metrics = what we want to monitor (accuracy)
# ============================================================

model.compile(
    loss='binary_crossentropy',  # good for 0 or 1 problems
    optimizer='adam',            # a smart version of gradient descent
    metrics=['accuracy']
)

# ============================================================
# STEP 4 - TRAIN THE NETWORK
# [CONCEPT: Epochs]
# epochs=50 = go through all training data 50 times
# Each time, weights and biases get adjusted
# ============================================================

print("\n--- Training Started ---\n")
model.fit(X, y, epochs=50, verbose=1)

# ============================================================
# STEP 5 - TEST THE NETWORK
# [CONCEPT: Inference / Prediction]
# Now we give it NEW values it has never seen
# and see if it learned correctly
# ============================================================

print("\n--- Testing the Network ---\n")

test_values = [0.05, 0.5, 0.88]
for val in test_values:
    prediction = model.predict(np.array([val]), verbose=0)[0][0]
    label = "Brain Tissue" if prediction > 0.5 else "Background"
    print(f"Brightness {val} → Confidence: {prediction:.2f} → {label}")