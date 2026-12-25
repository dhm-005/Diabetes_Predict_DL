import numpy as np

np.random.seed(42)

class MLP_Numpy:
    def __init__(self, layer_sizes=(20, 24, 12, 8, 6, 3), learning_rate=0.05, seed=42):
        np.random.seed(seed)
        self.lr = learning_rate
        self.num_classes = layer_sizes[-1]
        self.weights = []
        self.biases = []
        self.train_losses = []
        self.val_losses = []

        for i in range(len(layer_sizes) - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(2.0 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i + 1]))
            self.weights.append(w)
            self.biases.append(b)

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def one_hot(self, y):
        y = np.asarray(y, dtype=int).flatten()
        return np.eye(self.num_classes)[y]

    def forward(self, X):
        activations = [X]
        zs = []
        a = X

        for i in range(len(self.weights) - 1):
            z = a @ self.weights[i] + self.biases[i]
            a = self.relu(z)
            zs.append(z)
            activations.append(a)

        z_last = a @ self.weights[-1] + self.biases[-1]
        y_hat = self.softmax(z_last)
        zs.append(z_last)
        activations.append(y_hat)

        return y_hat, {"zs": zs, "activations": activations}

    def cross_entropy_loss(self, y_onehot, y_hat):
        eps = 1e-8
        y_hat = np.clip(y_hat, eps, 1 - eps)
        return -np.mean(np.sum(y_onehot * np.log(y_hat), axis=1))

    def backward(self, y_onehot, cache):
        zs = cache["zs"]
        activations = cache["activations"]
        n = len(y_onehot)

        dW = [None] * len(self.weights)
        db = [None] * len(self.biases)

        dz = (activations[-1] - y_onehot) / n
        dW[-1] = activations[-2].T @ dz
        db[-1] = np.sum(dz, axis=0, keepdims=True)

        for i in range(len(self.weights) - 2, -1, -1):
            dh = dz @ self.weights[i + 1].T
            dz = dh * self.relu_derivative(zs[i])
            dW[i] = activations[i].T @ dz
            db[i] = np.sum(dz, axis=0, keepdims=True)

        return dW, db

    def fit(self, X_train, y_train, X_val=None, y_val=None, epochs=50, batch_size=256, verbose=True):
        y_train_oh = self.one_hot(y_train)
        y_val_oh = self.one_hot(y_val) if (X_val is not None and y_val is not None) else None

        n_samples = X_train.shape[0]
        self.train_losses = []
        self.val_losses = []

        for epoch in range(epochs):
            perm = np.random.permutation(n_samples)
            X_shuf, y_shuf = X_train[perm], y_train_oh[perm]
            epoch_loss, num_batches = 0.0, 0

            for i in range(0, n_samples, batch_size):
                X_b = X_shuf[i:i + batch_size]
                y_b = y_shuf[i:i + batch_size]

                y_hat, cache = self.forward(X_b)
                epoch_loss += self.cross_entropy_loss(y_b, y_hat)
                num_batches += 1

                dW, db = self.backward(y_b, cache)
                for j in range(len(self.weights)):
                    self.weights[j] -= self.lr * dW[j]
                    self.biases[j] -= self.lr * db[j]

            avg_loss = epoch_loss / num_batches
            self.train_losses.append(avg_loss)

            val_msg = ""
            if y_val_oh is not None:
                y_val_hat, _ = self.forward(X_val)
                val_loss = self.cross_entropy_loss(y_val_oh, y_val_hat)
                self.val_losses.append(val_loss)
                val_msg = f" | Val Loss = {val_loss:.4f}"

            if verbose and ((epoch + 1) % 5 == 0 or epoch == 0):
                print(f"Epoch {epoch + 1:3d}/{epochs} | Train Loss = {avg_loss:.4f}{val_msg}")
        return self

    def predict_proba(self, X):
        y_prob, _ = self.forward(X)
        return y_prob

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)