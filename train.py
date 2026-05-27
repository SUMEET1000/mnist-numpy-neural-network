import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from nn.network import NeuralNetwork, accuracy
import os

# Load data
print("Loading MNIST...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X, y = mnist.data, mnist.target.astype(int)
X = X / 255.0

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train_T = X_train.T
X_test_T  = X_test.T

# Train
print("Training...")
model = NeuralNetwork([784, 128, 10])
model.train(X_train_T, y_train, X_test_T, y_test,
            epochs=500, lr=0.1, batch_size=256, print_every=50)

# Final accuracy
val_out = model.forward(X_test_T)
final_acc = accuracy(val_out, y_test)
print(f"\nFinal Test Accuracy: {final_acc*100:.2f}%")