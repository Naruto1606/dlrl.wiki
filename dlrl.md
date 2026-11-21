```
# ==================== IMPORTS ====================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam, SGD, RMSprop
from tensorflow.keras.callbacks import EarlyStopping


# ==================== RANDOM SEED ====================

# For reproducibility (same random initialization/results as far as possible)
tf.random.set_seed(42)
np.random.seed(42)

# Other options:
# tf.keras.utils.set_random_seed(42) -> Set seeds across Keras, Python and NumPy
# np.random.seed(42)                -> NumPy random seed
# tf.random.set_seed(42)            -> TensorFlow random seed


# ==================== LOAD DATASET ====================

# Load MNIST handwritten digit dataset (built into Keras)
(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Training Images Shape:", x_train.shape)
print("Testing Images Shape:", x_test.shape)

# MNIST:
# 60,000 training images and 10,000 testing images
# Each image is 28 x 28 grayscale pixels
# 10 classes: digits 0 to 9

# Other datasets:
# fashion_mnist.load_data() -> Fashion MNIST
# cifar10.load_data()       -> CIFAR-10 images


# ==================== DATA PREPROCESSING ====================

# Flatten images: 28 x 28 = 784 features
x_train = x_train.reshape(-1, 784).astype('float32')
x_test = x_test.reshape(-1, 784).astype('float32')

# Other flattening options:
# x_train.reshape(x_train.shape[0], -1)
# x_train.reshape(-1, 28 * 28)

# Normalize pixel values from [0, 255] to [0, 1]
x_train = x_train / 255.0
x_test = x_test / 255.0

# Other normalization options:
# x_train = x_train.astype('float32') / 255
# x_train = x_train / 255.0
# x_train = (x_train / 127.5) - 1 -> Normalize to [-1, 1]

# One-hot encode labels
y_train = to_categorical(y_train, num_classes=10)
y_test = to_categorical(y_test, num_classes=10)

# Example: digit 3 -> [0,0,0,1,0,0,0,0,0,0]

# Other options:
# to_categorical(y_train, 10) -> One-hot encoding
# Keep y_train unchanged     -> Integer labels (0-9)
#
# IMPORTANT:
# One-hot labels -> categorical_crossentropy
# Integer labels -> sparse_categorical_crossentropy

print("Training Data Shape:", x_train.shape)
print("Training Labels Shape:", y_train.shape)
print("Testing Data Shape:", x_test.shape)
print("Testing Labels Shape:", y_test.shape)


# ==================== BUILD DNN MODEL ====================

model = Sequential([

    # Input layer: 784 features (28 x 28 flattened image)
    Input(shape=(784,)),

    # Hidden Layer 1
    Dense(256, activation='relu'),

    # Hidden Layer 2
    Dense(128, activation='relu'),

    # Hidden Layer 3
    Dense(64, activation='relu'),

    # Output Layer: 10 classes (digits 0-9)
    Dense(10, activation='softmax')

])

# Other architecture variations:

# 1. Different number of neurons:
# Dense(512, activation='relu')
# Dense(256, activation='relu')
# Dense(128, activation='relu')
# Dense(64, activation='relu')

# 2. Different number of hidden layers:
# Dense(128, activation='relu')
# Dense(64, activation='relu')
# Dense(32, activation='relu')

# 3. Different activation functions:
# activation='relu'       -> Common hidden layer activation
# activation='sigmoid'    -> Sigmoid activation
# activation='tanh'       -> Hyperbolic tangent
# activation='softmax'    -> Multi-class output probabilities
# activation='linear'     -> Linear activation

# 4. Dropout (to reduce overfitting):
# Dense(256, activation='relu')
# Dropout(0.3)             -> Drop 30% of activations during training
# Dense(128, activation='relu')
# Dropout(0.2)

# Other Dropout options:
# Dropout(0.5)
# Dropout(0.3)
# Dropout(0.2)

# 5. Batch Normalization:
# Dense(256)
# BatchNormalization()
# tf.keras.layers.ReLU()
#
# Can also use:
# Dense(256, activation='relu')
# BatchNormalization()

# NOTE:
# Use only Dense layers when the question specifically says
# Dense-only architecture.
# Dropout and BatchNormalization are not Dense layers, so
# avoid them if the examiner strictly restricts all layers to Dense.

# Print architecture and parameter count
model.summary()


# ==================== COMPILE MODEL ====================

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Other optimizers:

# Adam:
# optimizer=Adam()
# optimizer=Adam(learning_rate=0.001)
# optimizer=Adam(learning_rate=0.01)
# optimizer=Adam(learning_rate=0.0001)

# SGD:
# optimizer=SGD(learning_rate=0.01)
# optimizer=SGD(learning_rate=0.01, momentum=0.9)

# RMSprop:
# optimizer=RMSprop(learning_rate=0.001)

# Other loss functions:

# Multi-class classification with one-hot labels:
# loss='categorical_crossentropy'

# Multi-class classification with integer labels:
# loss='sparse_categorical_crossentropy'

# Binary classification:
# loss='binary_crossentropy'

# Regression:
# loss='mean_squared_error'
# loss='mean_absolute_error'

# Other metrics:
# metrics=['accuracy']
# metrics=['accuracy', 'precision', 'recall']
# metrics=['mae']
# metrics=['mse']


# ==================== TRAIN MODEL ====================

history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=128,
    validation_split=0.2,
    verbose=1
)

# Other fit() parameters:

# epochs=5              -> Train for 5 epochs
# epochs=20             -> Train for 20 epochs
# epochs=50             -> Train for 50 epochs

# batch_size=32
# batch_size=64
# batch_size=128
# batch_size=256

# validation_split=0.1  -> 10% validation data
# validation_split=0.2  -> 20% validation data
# validation_split=0.3  -> 30% validation data

# verbose=0 -> No output
# verbose=1 -> Progress bar
# verbose=2 -> One line per epoch

# Alternative: Explicit validation dataset:
# model.fit(x_train, y_train, epochs=10,
#           validation_data=(x_val, y_val))

# Early Stopping (optional):
# early_stop = EarlyStopping(
#     monitor='val_loss',
#     patience=3,
#     restore_best_weights=True
# )
#
# model.fit(x_train, y_train, epochs=50,
#           validation_split=0.2,
#           callbacks=[early_stop])
#
# monitor='val_loss'     -> Monitor validation loss
# monitor='val_accuracy' -> Monitor validation accuracy
# patience=3             -> Wait 3 epochs without improvement
#
# NOTE: Do not use EarlyStopping if exactly 10 epochs
# are required by the question.


# ==================== MODEL EVALUATION ====================

test_loss, test_accuracy = model.evaluate(x_test, y_test)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

# Other evaluation options:
# model.evaluate(x_test, y_test, verbose=0)
# model.evaluate(x_test, y_test, batch_size=64)


# ==================== TRAINING VS VALIDATION ACCURACY ====================

plt.figure(figsize=(8, 5))

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training vs Validation Accuracy')

plt.legend()
plt.grid(True)
plt.show()

# Other accuracy history:
# history.history['accuracy']      -> Training accuracy
# history.history['val_accuracy']  -> Validation accuracy

# Other plot options:
# plt.plot(history.history['loss'])      -> Training loss
# plt.plot(history.history['val_loss'])  -> Validation loss

# Plot Training vs Validation Loss:
# plt.plot(history.history['loss'], label='Training Loss')
# plt.plot(history.history['val_loss'], label='Validation Loss')


# ==================== PREDICT RANDOM TEST IMAGES ====================

# Select 3 random images without replacement
random_indices = np.random.choice(len(x_test), 3, replace=False)

# Predict class probabilities
predictions = model.predict(x_test[random_indices])

# Display images and predictions
plt.figure(figsize=(9, 3))

for i, idx in enumerate(random_indices):

    # Get predicted digit
    predicted_label = np.argmax(predictions[i])

    # Get actual digit
    true_label = np.argmax(y_test[idx])

    plt.subplot(1, 3, i + 1)

    # Reshape flattened image back to 28 x 28
    plt.imshow(x_test[idx].reshape(28, 28), cmap='gray')

    plt.title(f"Actual: {true_label}\nPredicted: {predicted_label}")
    plt.axis('off')

plt.tight_layout()
plt.show()

# Other prediction options:

# Predict all test images:
# predictions = model.predict(x_test)

# Predicted class labels:
# predicted_labels = np.argmax(predictions, axis=1)

# Highest probability:
# np.max(predictions, axis=1)

# Predicted class of first image:
# np.argmax(predictions[0])

# Get actual labels (one-hot encoded):
# actual_labels = np.argmax(y_test, axis=1)

# Select 5 random images:
# random_indices = np.random.choice(len(x_test), 5, replace=False)

# Predict a single image:
# model.predict(x_test[0].reshape(1, 784))


# ==================== MODEL SAVING (OPTIONAL) ====================

# Save complete model:
# model.save('mnist_dnn_model.keras')

# Load saved model:
# loaded_model = tf.keras.models.load_model('mnist_dnn_model.keras')

# Save only weights:
# model.save_weights('mnist_weights.weights.h5')

# Load weights:
# model.load_weights('mnist_weights.weights.h5')


# ============================================================
# DNN REGULARIZATION AND HYPERPARAMETER TUNING - MNIST
# ============================================================


# ==================== IMPORTS ====================

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Input, Dropout, BatchNormalization, Activation
)

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam, SGD, RMSprop
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from tensorflow.keras.regularizers import l1, l2, l1_l2


# ==================== RANDOM SEED ====================

tf.keras.utils.set_random_seed(42)

# Other options:
# np.random.seed(42)
# tf.random.set_seed(42)
# tf.keras.utils.set_random_seed(42)


# ==================== LOAD DATASET ====================

(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Training Shape:", x_train.shape)
print("Testing Shape:", x_test.shape)


# ==================== DATA PREPROCESSING ====================

# Flatten images: 28 x 28 = 784 features
x_train = x_train.reshape(-1, 784).astype('float32')
x_test = x_test.reshape(-1, 784).astype('float32')

# Normalize pixel values to [0, 1]
x_train = x_train / 255.0
x_test = x_test / 255.0

# One-hot encode labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Other preprocessing options:
# x_train = x_train / 127.5 - 1 -> Normalize to [-1, 1]
# Keep integer labels instead of one-hot encoding:
# y_train = original_integer_labels
#
# One-hot labels -> categorical_crossentropy
# Integer labels -> sparse_categorical_crossentropy


# ==================== MODEL BUILDING FUNCTION ====================

# This function builds different DNN configurations:
#
# regularization='none'       -> Baseline DNN
# regularization='dropout'    -> DNN with Dropout
# regularization='batch_norm' -> DNN with Batch Normalization
# regularization='both'       -> DNN with Dropout + Batch Normalization

def build_dnn(regularization='none', learning_rate=0.001):

    model = Sequential()

    model.add(Input(shape=(784,)))

    # Hidden layer 1
    if regularization == 'batch_norm' or regularization == 'both':

        model.add(Dense(256, use_bias=False))
        model.add(BatchNormalization())
        model.add(Activation('relu'))

    else:
        model.add(Dense(256, activation='relu'))

    # Add Dropout after hidden layer
    if regularization == 'dropout' or regularization == 'both':
        model.add(Dropout(0.3))


    # Hidden layer 2
    if regularization == 'batch_norm' or regularization == 'both':

        model.add(Dense(128, use_bias=False))
        model.add(BatchNormalization())
        model.add(Activation('relu'))

    else:
        model.add(Dense(128, activation='relu'))

    if regularization == 'dropout' or regularization == 'both':
        model.add(Dropout(0.3))


    # Hidden layer 3
    if regularization == 'batch_norm' or regularization == 'both':

        model.add(Dense(64, use_bias=False))
        model.add(BatchNormalization())
        model.add(Activation('relu'))

    else:
        model.add(Dense(64, activation='relu'))

    if regularization == 'dropout' or regularization == 'both':
        model.add(Dropout(0.3))


    # Output layer
    model.add(Dense(10, activation='softmax'))

    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# Other architecture options:
#
# Change neurons:
# Dense(512, activation='relu')
# Dense(256, activation='relu')
# Dense(128, activation='relu')
#
# Change number of hidden layers:
# Dense(128, activation='relu')
# Dense(64, activation='relu')
# Dense(32, activation='relu')


# ==================== STEP 1: BASELINE DNN ====================

# Train original DNN without regularization

baseline_model = build_dnn(
    regularization='none',
    learning_rate=0.001
)

baseline_model.summary()

baseline_history = baseline_model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=128,
    validation_split=0.2,
    verbose=1
)


# ==================== STEP 2: ADD DROPOUT ====================

# Dropout randomly deactivates neurons during training.
# It helps prevent overfitting.
#
# Add Dropout(0.3) after each hidden layer.

dropout_model = build_dnn(
    regularization='dropout',
    learning_rate=0.001
)

dropout_history = dropout_model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=128,
    validation_split=0.2,
    verbose=1
)

# Other Dropout options:
# Dropout(0.1) -> Drop 10% of neurons
# Dropout(0.2) -> Drop 20% of neurons
# Dropout(0.3) -> Drop 30% of neurons
# Dropout(0.5) -> Drop 50% of neurons

# NOTE:
# Dropout is active during training, not during testing/prediction.


# ==================== STEP 3: ADD BATCH NORMALIZATION ====================

# Batch Normalization normalizes the activations of each layer.
# It helps stabilize and speed up training.
#
# Required order:
# Dense -> BatchNormalization -> Activation

bn_model = build_dnn(
    regularization='batch_norm',
    learning_rate=0.001
)

bn_history = bn_model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=128,
    validation_split=0.2,
    verbose=1
)

# Batch Normalization options:
#
# BatchNormalization()
# BatchNormalization(axis=-1)
# BatchNormalization(momentum=0.99)
# BatchNormalization(epsilon=0.001)
# BatchNormalization(center=True, scale=True)
#
# Typical order:
# Dense(256, use_bias=False)
# BatchNormalization()
# Activation('relu')
#
# use_bias=False is commonly used because Batch Normalization
# already has a learnable offset (beta).


# ==================== OTHER REGULARIZATION OPTIONS ====================

# L1 Regularization:
# Penalizes absolute weight values.
#
# Dense(256, activation='relu',
#       kernel_regularizer=l1(0.001))

# L2 Regularization:
# Penalizes squared weight values.
#
# Dense(256, activation='relu',
#       kernel_regularizer=l2(0.001))

# Combined L1 + L2:
#
# Dense(256, activation='relu',
#       kernel_regularizer=l1_l2(l1=0.001, l2=0.001))

# Other options:
# l1(0.01)
# l2(0.01)
# l1_l2(l1=0.01, l2=0.01)

# NOTE:
# Dropout, Batch Normalization, L1 and L2 are different techniques.
# Dropout randomly deactivates neurons.
# Batch Normalization stabilizes layer activations.
# L1 and L2 penalize large model weights.


# ==================== COMPARE BASELINE, DROPOUT AND BATCH NORM ====================

# Find the maximum validation accuracy achieved by each model.

def get_best_val_accuracy(history):

    return max(history.history['val_accuracy'])


baseline_val_acc = get_best_val_accuracy(baseline_history)
dropout_val_acc = get_best_val_accuracy(dropout_history)
bn_val_acc = get_best_val_accuracy(bn_history)

print("\n========== VALIDATION ACCURACY COMPARISON ==========")

print("Baseline DNN:", baseline_val_acc * 100, "%")
print("Dropout DNN:", dropout_val_acc * 100, "%")
print("Batch Normalization DNN:", bn_val_acc * 100, "%")

# Select the best regularization technique using validation accuracy.
# Test data is not used to select the model.

regularization_scores = {
    'dropout': dropout_val_acc,
    'batch_norm': bn_val_acc
}

best_regularization = max(
    regularization_scores,
    key=regularization_scores.get
)

print("\nBest Regularization Technique:", best_regularization)

# NOTE:
# Higher validation accuracy indicates better validation performance.
# Also compare training and validation accuracy gaps to assess overfitting.


# ==================== STEP 4: LEARNING RATE EXPERIMENTS ====================

# Test different learning rates using the selected architecture.

learning_rates = [0.01, 0.001, 0.0001]

lr_results = {}
lr_histories = {}

for lr in learning_rates:

    print("\nTraining with Learning Rate:", lr)

    # Build model using selected regularization
    temp_model = build_dnn(
        regularization=best_regularization,
        learning_rate=lr
    )

    temp_history = temp_model.fit(
        x_train, y_train,
        epochs=10,
        batch_size=128,
        validation_split=0.2,
        verbose=0
    )

    # Store history
    lr_histories[lr] = temp_history

    # Get best validation accuracy
    best_val_acc = max(temp_history.history['val_accuracy'])

    lr_results[lr] = best_val_acc

    print("Learning Rate:", lr)
    print("Best Validation Accuracy:", best_val_acc * 100, "%")


# Select learning rate with highest validation accuracy

best_lr = max(lr_results, key=lr_results.get)

print("\nBest Learning Rate:", best_lr)

# Learning rate options:
# Adam(learning_rate=0.01)
# Adam(learning_rate=0.001)
# Adam(learning_rate=0.0001)
# Adam(learning_rate=0.00001)

# Other optimizers:
# SGD(learning_rate=0.01)
# SGD(learning_rate=0.01, momentum=0.9)
# RMSprop(learning_rate=0.001)

# Learning rate explanation:
# 0.01   -> May be too high; training can become unstable.
# 0.001  -> Common starting point for Adam; often a good balance.
# 0.0001 -> Smaller updates; may need more epochs to converge.
#
# Choose based on validation performance, not a fixed assumption.


# ==================== STEP 5: EARLY STOPPING ====================

# Train the best configuration for up to 30 epochs.
# Stop training if validation loss does not improve for 3 epochs.

best_model = build_dnn(
    regularization=best_regularization,
    learning_rate=best_lr
)

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True,
    verbose=1
)

# Other EarlyStopping options:
#
# monitor='val_loss'       -> Monitor validation loss
# monitor='val_accuracy'   -> Monitor validation accuracy
#
# patience=3               -> Wait for 3 epochs without improvement
# patience=5               -> Wait for 5 epochs
#
# restore_best_weights=True  -> Restore weights from best epoch
# restore_best_weights=False -> Keep weights from final epoch
#
# min_delta=0.001           -> Minimum improvement to count
# mode='min'                -> Lower monitored value is better
# mode='max'                -> Higher monitored value is better
#
# NOTE:
# EarlyStopping may stop before 30 epochs.
# restore_best_weights=True restores the best monitored weights.


best_history = best_model.fit(
    x_train, y_train,
    epochs=30,
    batch_size=128,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)


# ==================== FINAL MODEL EVALUATION ====================

final_loss, final_accuracy = best_model.evaluate(
    x_test, y_test, verbose=0
)

print("\n========== FINAL OPTIMIZED MODEL ==========")

print("Selected Regularization:", best_regularization)
print("Selected Learning Rate:", best_lr)
print("Final Test Loss:", final_loss)
print("Final Test Accuracy:", final_accuracy * 100, "%")


# ==================== TEST SET MODEL COMPARISON ====================

# Evaluate all models on test data for reporting.
# Do not use test accuracy to tune hyperparameters.

baseline_loss, baseline_accuracy = baseline_model.evaluate(
    x_test, y_test, verbose=0
)

dropout_loss, dropout_accuracy = dropout_model.evaluate(
    x_test, y_test, verbose=0
)

bn_loss, bn_accuracy = bn_model.evaluate(
    x_test, y_test, verbose=0
)

print("\n========== FINAL MODEL COMPARISON ==========")

print("Baseline DNN Accuracy:",
      baseline_accuracy * 100, "%")

print("Dropout Model Accuracy:",
      dropout_accuracy * 100, "%")

print("Batch Normalization Accuracy:",
      bn_accuracy * 100, "%")

print("Optimized Model Accuracy:",
      final_accuracy * 100, "%")


# ==================== LEARNING RATE COMPARISON PLOT ====================

plt.figure(figsize=(8, 5))

for lr in learning_rates:

    plt.plot(
        lr_histories[lr].history['val_accuracy'],
        label=f'LR = {lr}'
    )

plt.xlabel("Epochs")
plt.ylabel("Validation Accuracy")
plt.title("Learning Rate Comparison")
plt.legend()
plt.grid(True)
plt.show()


# ==================== REGULARIZATION COMPARISON PLOT ====================

plt.figure(figsize=(9, 5))

plt.plot(
    baseline_history.history['val_accuracy'],
    label='Baseline'
)

plt.plot(
    dropout_history.history['val_accuracy'],
    label='Dropout'
)

plt.plot(
    bn_history.history['val_accuracy'],
    label='Batch Normalization'
)

plt.xlabel("Epochs")
plt.ylabel("Validation Accuracy")
plt.title("Baseline vs Dropout vs Batch Normalization")
plt.legend()
plt.grid(True)
plt.show()


# ==================== BEST MODEL TRAINING CURVES ====================

# Training vs Validation Accuracy

plt.figure(figsize=(8, 5))

plt.plot(
    best_history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    best_history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Optimized Model - Accuracy")
plt.legend()
plt.grid(True)
plt.show()


# Training vs Validation Loss

plt.figure(figsize=(8, 5))

plt.plot(
    best_history.history['loss'],
    label='Training Loss'
)

plt.plot(
    best_history.history['val_loss'],
    label='Validation Loss'
)

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Optimized Model - Loss")
plt.legend()
plt.grid(True)
plt.show()


# ==================== OTHER CALLBACK OPTIONS ====================

# ReduceLROnPlateau:
# Automatically reduce learning rate when validation loss stops improving.
#
# reduce_lr = ReduceLROnPlateau(
#     monitor='val_loss',
#     factor=0.5,
#     patience=2,
#     min_lr=0.00001,
#     verbose=1
# )
#
# Use:
# callbacks=[early_stopping, reduce_lr]
#
# factor=0.5   -> Reduce LR by half
# patience=2   -> Wait 2 epochs
# min_lr       -> Minimum learning rate


# ==================== OPTIONAL: SAVE BEST MODEL ====================

# Save complete model:
# best_model.save('mnist_optimized_dnn.keras')

# Load saved model:
# loaded_model = tf.keras.models.load_model('mnist_optimized_dnn.keras')


# ============================================================
# REINFORCEMENT LEARNING - Q-LEARNING ON FROZENLAKE
# Environment: FrozenLake-v1 (4x4)
# ============================================================


# ==================== IMPORTS ====================

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# If Gymnasium or Toy Text is not installed in Colab:
# !pip install "gymnasium[toy-text]"


# ==================== RANDOM SEED ====================

np.random.seed(42)

# Other options:
# np.random.seed(0)
# seed = 42 -> Reproducible random number generation


# ==================== STEP 1: CREATE ENVIRONMENT ====================

# Create FrozenLake environment
env = gym.make(
    'FrozenLake-v1',
    map_name='4x4',
    is_slippery=False
)

# Get state space and action space
state_size = env.observation_space.n
action_size = env.action_space.n

print("Number of States:", state_size)
print("Number of Actions:", action_size)

# FrozenLake:
# 4 x 4 grid = 16 states
# 4 possible actions:
# 0 -> Left
# 1 -> Down
# 2 -> Right
# 3 -> Up

# Other environment options:

# 8 x 8 FrozenLake:
# env = gym.make('FrozenLake-v1',
#                map_name='8x8',
#                is_slippery=False)

# Slippery environment:
# env = gym.make('FrozenLake-v1',
#                map_name='4x4',
#                is_slippery=True)

# Custom environment:
# env = gym.make('FrozenLake-v1',
#                desc=["SFFF",
#                      "FHFH",
#                      "FFFH",
#                      "HFFG"],
#                is_slippery=False)

# Custom map symbols:
# S -> Starting position
# F -> Frozen surface
# H -> Hole
# G -> Goal

# Store the original map for displaying the policy
lake_map = env.unwrapped.desc.astype('U1')

# Close initial environment
env.close()


# ==================== STEP 2: Q-LEARNING FUNCTION ====================

def run_q_learning(
    gamma=0.99,
    episodes=1000,
    alpha=0.1,
    epsilon=1.0,
    epsilon_min=0.01,
    epsilon_decay=0.995,
    seed=42
):

    # Create environment
    env = gym.make(
        'FrozenLake-v1',
        map_name='4x4',
        is_slippery=False
    )

    # Get state and action space sizes
    n_states = env.observation_space.n
    n_actions = env.action_space.n

    # Initialize Q-table with zeros
    Q = np.zeros((n_states, n_actions))

    # Initialize random generator
    rng = np.random.default_rng(seed)

    # Store rewards of each episode
    rewards = []

    # Training loop
    for episode in range(episodes):

        # Reset environment
        state, info = env.reset(
            seed=seed if episode == 0 else None
        )

        total_reward = 0
        terminated = False
        truncated = False

        # Continue until episode ends
        while not (terminated or truncated):

            # -----------------------------
            # EPSILON-GREEDY ACTION SELECTION
            # -----------------------------

            if rng.random() < epsilon:

                # Exploration: Select a random action
                action = int(rng.integers(n_actions))

            else:

                # Exploitation: Select action with highest Q-value
                # Randomly break ties between equal best actions
                best_actions = np.flatnonzero(
                    Q[state] == np.max(Q[state])
                )

                action = int(rng.choice(best_actions))

            # Other epsilon-greedy options:
            #
            # if np.random.rand() < epsilon:
            #     action = env.action_space.sample()
            # else:
            #     action = np.argmax(Q[state])
            #
            # Random action -> Exploration
            # Best Q-value action -> Exploitation


            # -----------------------------
            # PERFORM ACTION
            # -----------------------------

            next_state, reward, terminated, truncated, info = env.step(action)


            # -----------------------------
            # Q-LEARNING UPDATE
            # -----------------------------

            # Q(s,a) = Q(s,a) + alpha *
            # [reward + gamma * max Q(s',a') - Q(s,a)]

            # Do not bootstrap if the next state is terminal
            if terminated:
                target = reward

            else:
                target = reward + gamma * np.max(Q[next_state])

            Q[state, action] += alpha * (
                target - Q[state, action]
            )

            # Equivalent update:
            # old_value = Q[state, action]
            # next_max = np.max(Q[next_state])
            #
            # new_value = old_value + alpha * (
            #     reward + gamma * next_max - old_value
            # )
            #
            # Q[state, action] = new_value

            # Other next-action option:
            # best_next_action = np.argmax(Q[next_state])
            # next_max = Q[next_state, best_next_action]

            # Update state
            state = next_state

            # Accumulate reward
            total_reward += reward


        # Store episode reward
        rewards.append(total_reward)


        # -----------------------------
        # EPSILON DECAY
        # -----------------------------

        # Reduce exploration gradually
        epsilon = max(
            epsilon_min,
            epsilon * epsilon_decay
        )

        # Other epsilon options:
        # epsilon = max(0.01, epsilon * 0.99)
        # epsilon = max(0.05, epsilon * 0.995)
        # epsilon_decay = 0.99
        # epsilon_decay = 0.999
        #
        # epsilon = 1.0  -> Maximum exploration initially
        # epsilon = 0.01 -> Minimum exploration
        #
        # alpha = 0.1    -> Learning rate
        # gamma = 0.99   -> Discount factor

    # Close environment
    env.close()

    return Q, rewards


# ==================== STEP 3: TRAIN WITH GAMMA = 0.99 ====================

Q_099, rewards_099 = run_q_learning(
    gamma=0.99,
    episodes=1000,
    alpha=0.1,
    epsilon=1.0,
    epsilon_min=0.01,
    epsilon_decay=0.995,
    seed=42
)

print("\nQ-Table for Gamma = 0.99:")
print(np.round(Q_099, 3))


# ==================== STEP 4: TRAIN WITH GAMMA = 0.5 ====================

Q_05, rewards_05 = run_q_learning(
    gamma=0.5,
    episodes=1000,
    alpha=0.1,
    epsilon=1.0,
    epsilon_min=0.01,
    epsilon_decay=0.995,
    seed=42
)

print("\nQ-Table for Gamma = 0.5:")
print(np.round(Q_05, 3))


# ==================== STEP 5: PLOT CUMULATIVE REWARDS ====================

# Cumulative sum of episode rewards
cumulative_rewards_099 = np.cumsum(rewards_099)
cumulative_rewards_05 = np.cumsum(rewards_05)

plt.figure(figsize=(10, 5))

plt.plot(
    cumulative_rewards_099,
    label='Gamma = 0.99'
)

plt.plot(
    cumulative_rewards_05,
    label='Gamma = 0.5'
)

plt.xlabel("Episodes")
plt.ylabel("Cumulative Rewards")
plt.title("Q-Learning: Cumulative Rewards Comparison")
plt.legend()
plt.grid(True)

plt.show()

# Other reward plotting options:

# Individual episode rewards:
# plt.plot(rewards_099)

# Moving average rewards:
# moving_avg = np.convolve(
#     rewards_099,
#     np.ones(100) / 100,
#     mode='valid'
# )
# plt.plot(moving_avg)

# Cumulative rewards:
# np.cumsum(rewards_099)

# NOTE:
# Cumulative rewards show total reward accumulated.
# Moving average shows learning progress more clearly.


# ==================== MOVING AVERAGE REWARD COMPARISON ====================

window = 100

moving_avg_099 = np.convolve(
    rewards_099,
    np.ones(window) / window,
    mode='valid'
)

moving_avg_05 = np.convolve(
    rewards_05,
    np.ones(window) / window,
    mode='valid'
)

plt.figure(figsize=(10, 5))

plt.plot(
    moving_avg_099,
    label='Gamma = 0.99'
)

plt.plot(
    moving_avg_05,
    label='Gamma = 0.5'
)

plt.xlabel("Episodes")
plt.ylabel("Average Reward")
plt.title("Moving Average Reward Comparison")
plt.legend()
plt.grid(True)

plt.show()

# Other moving average window sizes:
# window = 10
# window = 50
# window = 100
# window = 200


# ==================== STEP 6: EXTRACT OPTIMAL POLICY ====================

# Action mapping
action_symbols = ['L', 'D', 'R', 'U']

# Other options:
# action_symbols = ['Left', 'Down', 'Right', 'Up']
# action_symbols = ['←', '↓', '→', '↑']

def display_policy(Q, map_desc):

    # Get action with highest Q-value for every state
    policy = np.argmax(Q, axis=1)

    # Convert action numbers into symbols
    policy_symbols = ['←', '↓', '→', '↑']

    print("\nOptimal Policy Grid:")

    for row in range(4):

        row_values = []

        for col in range(4):

            # Convert grid position into state number
            state = row * 4 + col

            # Get original map tile
            tile = map_desc[row, col]

            # Keep holes and goal unchanged
            if tile == 'H' or tile == 'G':

                cell = tile

            else:

                # Get optimal action
                action = policy[state]

                arrow = policy_symbols[action]

                # Show start position and its optimal direction
                if tile == 'S':
                    cell = 'S' + arrow

                else:
                    cell = arrow

            row_values.append(cell)

        print(" | ".join(row_values))

    return policy


# Display policy for gamma = 0.99
print("\nPolicy for Gamma = 0.99:")

policy_099 = display_policy(Q_099, lake_map)


# Display policy for gamma = 0.5
print("\nPolicy for Gamma = 0.5:")

policy_05 = display_policy(Q_05, lake_map)


# ==================== STEP 7: GAMMA COMPARISON ====================

# Calculate total cumulative rewards
total_rewards_099 = np.sum(rewards_099)
total_rewards_05 = np.sum(rewards_05)

# Calculate average reward in last 100 episodes
last_100_099 = np.mean(rewards_099[-100:])
last_100_05 = np.mean(rewards_05[-100:])

print("\n========== GAMMA COMPARISON ==========")

print("Gamma = 0.99")
print("Total Rewards:", total_rewards_099)
print("Last 100 Episodes Average Reward:", last_100_099)

print("\nGamma = 0.5")
print("Total Rewards:", total_rewards_05)
print("Last 100 Episodes Average Reward:", last_100_05)


# ==================== STEP 8: ANALYZE GAMMA ====================

print("\n========== GAMMA ANALYSIS ==========")

print("Gamma = 0.99:")
print("- Higher discount factor.")
print("- Agent gives more importance to future rewards.")
print("- Better preserves distant future reward values.")

print("\nGamma = 0.5:")
print("- Lower discount factor.")
print("- Agent gives less importance to future rewards.")
print("- Distant reward values decrease more rapidly.")
print("- Shorter paths are relatively more valuable.")

# Q-learning gamma formula:
#
# Q(s,a) = Q(s,a) + alpha * [
#     reward + gamma * max(Q(next_state)) - Q(s,a)
# ]
#
# alpha = Learning rate
# gamma = Discount factor
# reward = Immediate reward
# max(Q(next_state)) = Best estimated future reward
#
# Higher gamma -> More importance to future rewards
# Lower gamma  -> More importance to immediate rewards


# ==================== OTHER Q-LEARNING PARAMETERS ====================

# Number of episodes:
# episodes = 500
# episodes = 1000
# episodes = 5000
# episodes = 10000

# Learning rate:
# alpha = 0.01
# alpha = 0.1
# alpha = 0.5
# alpha = 1.0

# Discount factor:
# gamma = 0.1
# gamma = 0.5
# gamma = 0.9
# gamma = 0.95
# gamma = 0.99

# Epsilon:
# epsilon = 1.0
# epsilon = 0.5
# epsilon = 0.1
# epsilon_min = 0.01

# Epsilon decay:
# epsilon_decay = 0.99
# epsilon_decay = 0.995
# epsilon_decay = 0.999

# Q-table:
# np.zeros((n_states, n_actions))
# np.ones((n_states, n_actions))
# np.random.rand(n_states, n_actions)


# ==================== END ====================



# ============================================================
# DEEP Q-NETWORK (DQN) ON CARTPOLE-V1
# Reinforcement Learning using TensorFlow / Keras
# ============================================================


# ==================== IMPORTS ====================

import gymnasium as gym
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import random

from collections import deque

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam


# ==================== RANDOM SEED ====================

np.random.seed(42)
random.seed(42)
tf.keras.utils.set_random_seed(42)

# Other options:
# np.random.seed(0)
# tf.random.set_seed(42)


# ==================== STEP 1: CREATE ENVIRONMENT ====================

env = gym.make('CartPole-v1')

# Get state space and action space
state_size = env.observation_space.shape[0]
action_size = env.action_space.n

print("State Size:", state_size)
print("Action Size:", action_size)

# CartPole:
# State size = 4
#   1. Cart Position
#   2. Cart Velocity
#   3. Pole Angle
#   4. Pole Angular Velocity
#
# Action size = 2
#   0 -> Push cart left
#   1 -> Push cart right

# Other environment options:
# env = gym.make('CartPole-v1')
# env = gym.make('CartPole-v0')  # Older version, if available
#
# Render environment:
# env = gym.make('CartPole-v1', render_mode='human')
#
# Custom maximum episode steps:
# env = gym.make('CartPole-v1', max_episode_steps=1000)


# ==================== STEP 2: BUILD Q-NETWORK ====================

def build_q_network(state_size, action_size):

    model = Sequential([

        # Input layer: 4 state features
        Input(shape=(state_size,)),

        # Hidden layer: 32 neurons with ReLU
        Dense(32, activation='relu'),

        # Output layer: 2 actions with linear activation
        Dense(action_size, activation='linear')

    ])

    # Compile the Q-Network
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse'
    )

    return model


# Build model
model = build_q_network(state_size, action_size)

# Display architecture
model.summary()


# Other network architecture options:
#
# More hidden neurons:
# Dense(64, activation='relu')
# Dense(128, activation='relu')
# Dense(256, activation='relu')
#
# More hidden layers:
# Dense(64, activation='relu')
# Dense(32, activation='relu')
# Dense(action_size, activation='linear')
#
# Other activation functions:
# activation='relu'
# activation='tanh'
# activation='sigmoid'
# activation='linear'
#
# IMPORTANT:
# Output layer uses LINEAR activation because it predicts
# Q-values, not probabilities.
#
# Other optimizers:
# Adam(learning_rate=0.001)
# Adam(learning_rate=0.0001)
# SGD(learning_rate=0.01)
# RMSprop(learning_rate=0.001)
#
# Other loss functions:
# loss='mse'
# loss='mae'
# tf.keras.losses.Huber()


# ==================== STEP 3: REPLAY BUFFER ====================

# Create replay buffer with maximum capacity 1000
replay_buffer = deque(maxlen=1000)

# Store experience:
# (state, action, reward, next_state, terminal)

# Helper function to sample random mini-batch
def sample_batch(buffer, batch_size=32):

    if len(buffer) >= batch_size:

        return random.sample(buffer, batch_size)

    else:

        return None


# Other replay buffer options:
# deque(maxlen=500)
# deque(maxlen=1000)
# deque(maxlen=5000)
# deque(maxlen=10000)

# Other batch sizes:
# batch_size = 16
# batch_size = 32
# batch_size = 64
# batch_size = 128

# Replay buffer benefits:
# 1. Stores previous experiences.
# 2. Random sampling reduces correlation between experiences.
# 3. Helps stabilize training.


# ==================== STEP 4: DQN HYPERPARAMETERS ====================

episodes = 100

gamma = 0.99

epsilon = 1.0

epsilon_min = 0.01

epsilon_decay = 0.995

batch_size = 32

training_rewards = []

# Hyperparameter variations:
#
# episodes = 50
# episodes = 100
# episodes = 500
#
# gamma = 0.90
# gamma = 0.95
# gamma = 0.99
#
# epsilon = 1.0
# epsilon = 0.5
# epsilon = 0.1
#
# epsilon_min = 0.01
# epsilon_min = 0.05
#
# epsilon_decay = 0.99
# epsilon_decay = 0.995
# epsilon_decay = 0.999


# ==================== STEP 5: TRAIN DQN ====================

for episode in range(episodes):

    # Reset environment
    state, info = env.reset(
        seed=42 if episode == 0 else None
    )

    state = np.asarray(state, dtype=np.float32)

    total_reward = 0

    terminated = False
    truncated = False

    # Continue until episode ends
    while not (terminated or truncated):


        # -----------------------------------
        # EPSILON-GREEDY ACTION SELECTION
        # -----------------------------------

        if np.random.rand() < epsilon:

            # Exploration: Choose random action
            action = env.action_space.sample()

        else:

            # Exploitation: Choose action with highest Q-value
            q_values = model.predict(
                state.reshape(1, state_size),
                verbose=0
            )

            action = np.argmax(q_values[0])


        # -----------------------------------
        # PERFORM ACTION
        # -----------------------------------

        next_state, reward, terminated, truncated, info = env.step(action)

        next_state = np.asarray(next_state, dtype=np.float32)

        # Both conditions end the episode.
        episode_done = terminated or truncated


        # -----------------------------------
        # STORE EXPERIENCE IN REPLAY BUFFER
        # -----------------------------------

        replay_buffer.append((
            state.copy(),
            action,
            reward,
            next_state.copy(),
            terminated
        ))

        # NOTE:
        # Store terminated separately for the Q-target.
        # A truncation ends the episode but does not necessarily
        # mean the MDP has reached a terminal state.


        # -----------------------------------
        # SAMPLE RANDOM MINI-BATCH
        # -----------------------------------

        batch = sample_batch(replay_buffer, batch_size)

        if batch is not None:

            # Separate experiences into individual arrays
            states, actions, rewards, next_states, terminals = zip(*batch)

            states = np.asarray(states, dtype=np.float32)
            actions = np.asarray(actions, dtype=np.int32)
            rewards = np.asarray(rewards, dtype=np.float32)
            next_states = np.asarray(next_states, dtype=np.float32)
            terminals = np.asarray(terminals, dtype=bool)


            # -----------------------------------
            # PREDICT CURRENT AND NEXT Q-VALUES
            # -----------------------------------

            # Q-values for current states
            q_values = model.predict(states, verbose=0)

            # Q-values for next states
            next_q_values = model.predict(next_states, verbose=0)


            # -----------------------------------
            # DQN TARGET CALCULATION
            # -----------------------------------

            # Make a copy of current Q-values
            targets = q_values.copy()

            for i in range(batch_size):

                # If terminal state, target = reward
                if terminals[i]:

                    target = rewards[i]

                else:

                    # Q-learning target:
                    # reward + gamma * max(Q(next_state))

                    target = rewards[i] + gamma * np.max(
                        next_q_values[i]
                    )

                # Update only the Q-value of selected action
                targets[i, actions[i]] = target


            # -----------------------------------
            # TRAIN THE Q-NETWORK
            # -----------------------------------

            model.fit(
                states,
                targets,
                epochs=1,
                verbose=0
            )

            # Other training option:
            # model.train_on_batch(states, targets)

            # Alternative single experience update:
            # target = reward + gamma * np.max(next_q_values)
            # model.fit(state, target, epochs=1, verbose=0)


        # Update current state
        state = next_state

        # Accumulate episode reward
        total_reward += reward


    # Store total reward for this episode
    training_rewards.append(total_reward)


    # -----------------------------------
    # EPSILON DECAY
    # -----------------------------------

    epsilon = max(
        epsilon_min,
        epsilon * epsilon_decay
    )

    print(
        f"Episode {episode + 1}/{episodes} | "
        f"Reward: {total_reward} | "
        f"Epsilon: {epsilon:.3f}"
    )


# Close training environment
env.close()


# ==================== STEP 6: EVALUATE TRAINED AGENT ====================

# Create separate evaluation environment
eval_env = gym.make('CartPole-v1')

test_rewards = []

# Evaluate over 10 episodes
for episode in range(10):

    state, info = eval_env.reset(seed=1000 + episode)

    state = np.asarray(state, dtype=np.float32)

    total_reward = 0

    terminated = False
    truncated = False

    while not (terminated or truncated):

        # Greedy action selection (no exploration)
        q_values = model.predict(
            state.reshape(1, state_size),
            verbose=0
        )

        action = np.argmax(q_values[0])

        # Perform action
        next_state, reward, terminated, truncated, info = eval_env.step(action)

        state = np.asarray(next_state, dtype=np.float32)

        total_reward += reward

    test_rewards.append(total_reward)

    print(f"Test Episode {episode + 1}: Reward = {total_reward}")


# Calculate average test reward
avg_test_reward = np.mean(test_rewards)

print("\n========== EVALUATION RESULTS ==========")

print("Test Rewards:", test_rewards)

print("Average Test Reward:", avg_test_reward)

# Other evaluation options:
# np.max(test_rewards)  -> Maximum reward
# np.min(test_rewards)  -> Minimum reward
# np.std(test_rewards)  -> Reward standard deviation
# np.mean(test_rewards) -> Average reward

eval_env.close()


# ==================== STEP 7: PLOT TRAINING REWARDS ====================

plt.figure(figsize=(10, 5))

# Plot individual episode rewards
plt.plot(
    training_rewards,
    label='Training Rewards',
    alpha=0.6
)

# Calculate moving average
window = 10

moving_average = np.convolve(
    training_rewards,
    np.ones(window) / window,
    mode='valid'
)

# Plot moving average
plt.plot(
    range(window - 1, episodes),
    moving_average,
    label='Moving Average',
    linewidth=2
)

# Average test reward reference line
plt.axhline(
    avg_test_reward,
    linestyle='--',
    label='Average Test Reward'
)

plt.xlabel('Episodes')
plt.ylabel('Total Reward')

plt.title('DQN Training Rewards - CartPole')

plt.legend()
plt.grid(True)

plt.show()

# Other plotting options:
#
# plt.plot(training_rewards)
#
# plt.plot(np.cumsum(training_rewards))
#
# plt.plot(moving_average)
#
# plt.axhline(y=avg_test_reward, linestyle='--')
#
# plt.xlabel('Episodes')
# plt.ylabel('Rewards')
# plt.title('DQN Training Performance')
# plt.show()


# ==================== END ====================
```