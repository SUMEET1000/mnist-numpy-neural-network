import numpy as np

class NeuralNetwork:
    def __init__(self, layer_sizes):
        """
        layer_sizes: list like [784, 128, 10]
        """
        np.random.seed(42)
        self.weights = []
        self.biases = []

        for i in range(len(layer_sizes) - 1):
            W = np.random.randn(layer_sizes[i+1], layer_sizes[i]) * 0.01
            b = np.zeros((layer_sizes[i+1], 1))
            self.weights.append(W)
            self.biases.append(b)

    def relu(self, z):
        return np.maximum(0, z)

    def softmax(self, z):
        # subtract max for numerical stability
        z = z - np.max(z, axis=0, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=0, keepdims=True)
    
    def forward(self, X):
        """
        X shape: (784, m) — m = number of samples
        """
        self.cache = {}  # store values for backprop later

        self.cache['A0'] = X

        # Hidden layer
        Z1 = self.weights[0] @ X + self.biases[0]
        A1 = self.relu(Z1)
        self.cache['Z1'] = Z1
        self.cache['A1'] = A1

        # Output layer
        Z2 = self.weights[1] @ A1 + self.biases[1]
        A2 = self.softmax(Z2)
        self.cache['Z2'] = Z2
        self.cache['A2'] = A2

        return A2
    
    def compute_loss(self, A2, y):
        """
        A2: (10, m) — predicted probabilities
        y:  (m,)    — true labels as integers
        """
        m = y.shape[0]
        # pick the predicted probability for the correct class
        correct_probs = A2[y, np.arange(m)]
        loss = -np.sum(np.log(correct_probs + 1e-8)) / m
        return loss
    
    def backward(self, y):
        m = y.shape[0]
        Y = one_hot(y)                        # (10, m)

        A0 = self.cache['A0']
        A1 = self.cache['A1']
        Z1 = self.cache['Z1']
        A2 = self.cache['A2']

        # Output layer
        dZ2 = A2 - Y                          # (10, m)
        dW2 = (1/m) * dZ2 @ A1.T             # (10, 128)
        db2 = (1/m) * np.sum(dZ2, axis=1, keepdims=True)  # (10, 1)

        # Hidden layer
        dA1 = self.weights[1].T @ dZ2         # (128, m)
        dZ1 = dA1 * (Z1 > 0)                 # (128, m) — ReLU derivative
        dW1 = (1/m) * dZ1 @ A0.T             # (128, 784)
        db1 = (1/m) * np.sum(dZ1, axis=1, keepdims=True)  # (128, 1)

        self.grads = {
            'dW1': dW1, 'db1': db1,
            'dW2': dW2, 'db2': db2
        }

    def update(self, lr):
        self.weights[0] -= lr * self.grads['dW1']
        self.biases[0]  -= lr * self.grads['db1']
        self.weights[1] -= lr * self.grads['dW2']
        self.biases[1]  -= lr * self.grads['db2']

    def train(self, X, y, X_val, y_val, epochs=500, lr=0.1, batch_size=256, print_every=50):
        self.loss_history = []
        self.val_acc_history = []
        m = X.shape[1]

        for epoch in range(epochs):
            # shuffle data each epoch
            indices = np.random.permutation(m)
            X_shuffled = X[:, indices]
            y_shuffled = y[indices]

            epoch_loss = 0
            num_batches = 0

            # loop through mini-batches
            for i in range(0, m, batch_size):
                X_batch = X_shuffled[:, i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]

                A2 = self.forward(X_batch)
                epoch_loss += self.compute_loss(A2, y_batch)
                self.backward(y_batch)
                self.update(lr)
                num_batches += 1

            avg_loss = epoch_loss / num_batches
            self.loss_history.append(avg_loss)

            if epoch % print_every == 0:
                val_out = self.forward(X_val)
                val_acc = accuracy(val_out, y_val)
                self.val_acc_history.append(val_acc)
                print(f"Epoch {epoch:4d} | Loss: {avg_loss:.4f} | Val Acc: {val_acc*100:.2f}%")
    
def one_hot(y, num_classes=10):
    m = y.shape[0]
    one_hot_y = np.zeros((num_classes, m))
    one_hot_y[y, np.arange(m)] = 1
    return one_hot_y

def accuracy(y_pred_probs, y_true):
    predictions = np.argmax(y_pred_probs, axis=0)  # highest prob = predicted class
    return np.mean(predictions == y_true)