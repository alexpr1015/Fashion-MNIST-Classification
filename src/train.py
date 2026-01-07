# Fashion-MNIST Classification using CNN

import tensorflow as tf
import matplotlib.pyplot as plt
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

os.makedirs("outputs", exist_ok=True)

# Load data
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# Preprocess
X_train = X_train[..., None] / 255.0
X_test = X_test[..., None] / 255.0

class_names = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# CNN model
model = Sequential([
    Conv2D(32, 3, activation="relu", input_shape=(28,28,1)),
    MaxPooling2D(),
    Flatten(),
    Dense(64, activation="relu"),
    Dense(10, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train
model.fit(X_train, y_train, epochs=5, batch_size=64, verbose=1)

# Evaluate
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n✅ Test Accuracy: {acc:.4f}")

# Predict
pred = model.predict(X_test).argmax(axis=1)

# Visualization
plt.figure(figsize=(12,5))
for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(X_test[i].squeeze(), cmap="gray")

    color = "green" if pred[i] == y_test[i] else "red"
    plt.title(
        f"A: {class_names[y_test[i]]}\nP: {class_names[pred[i]]}",
        color=color, fontsize=9
    )
    plt.axis("off")

plt.suptitle("Fashion-MNIST: Actual vs Predicted")
plt.savefig("outputs/actual_vs_predicted.png")
plt.close()

# Save model
model.save("outputs/fashion_mnist_cnn_model")