import numpy as np

np.random.seed(42)

class CNN_Numpy:
    def __init__(
        self,
        input_length,
        input_channels=1,
        num_filters_1=8,
        kernel_size_1=3,
        num_filters_2=8,
        kernel_size_2=3,
        hidden_size=16,
        num_classes=3,
        learning_rate=0.01,
        seed=42,
    ):
        np.random.seed(seed)
        self.lr = learning_rate
        self.num_classes = num_classes

        # Conv1
        self.K1 = np.random.randn(num_filters_1, kernel_size_1, input_channels) * 0.01
        self.b1 = np.zeros(num_filters_1)

        # Conv2
        self.K2 = np.random.randn(num_filters_2, kernel_size_2, num_filters_1) * 0.01
        self.b2 = np.zeros(num_filters_2)

        # Tự tính kích thước sau Conv1 -> Pool1(2) -> Conv2 -> Pool2(2)
        size = (input_length - kernel_size_1 + 1) // 2
        size = (size - kernel_size_2 + 1) // 2
        self.flat_size = size * num_filters_2

        # Dense layers
        self.W3 = np.random.randn(self.flat_size, hidden_size) * 0.01
        self.b3 = np.zeros((1, hidden_size))

        self.W4 = np.random.randn(hidden_size, num_classes) * 0.01
        self.b4 = np.zeros((1, num_classes))

        self.train_losses = []
        self.val_losses = []

    def relu(self, X):
        return np.maximum(0, X)

    def relu_derivative(self, X):
        return (X > 0).astype(float)

    def softmax(self, X):
        X = X - np.max(X, axis=1, keepdims=True)
        exp_X = np.exp(X)
        return exp_X / np.sum(exp_X, axis=1, keepdims=True)

    def conv1d_forward(self, X, K, b):
        _, kernel_size, _ = K.shape
        regions = np.lib.stride_tricks.sliding_window_view(X, kernel_size, axis=1)
        regions = regions.transpose(0, 1, 3, 2)  # (batch, output_size, kernel_size, channels)
        return np.einsum("bikc,fkc->bif", regions, K) + b

    def maxpool1d_forward(self, X, pool_size=2):
        batch_size, input_size, channels = X.shape
        output_size = input_size // pool_size
        X_cut = X[:, :output_size * pool_size, :]
        X_pool = X_cut.reshape(batch_size, output_size, pool_size, channels)
        return np.max(X_pool, axis=2)

    def conv1d_backward(self, X, K, dZ):
        _, kernel_size, _ = K.shape
        output_size = dZ.shape[1]

        regions = np.lib.stride_tricks.sliding_window_view(X, kernel_size, axis=1)
        regions = regions.transpose(0, 1, 3, 2)

        dK = np.einsum("bif,bikc->fkc", dZ, regions)
        db = np.sum(dZ, axis=(0, 1))
        dX = np.zeros_like(X)

        for i in range(output_size):
            dX[:, i:i + kernel_size, :] += np.einsum("bf,fkc->bkc", dZ[:, i, :], K)

        return dX, dK, db

    def maxpool1d_backward(self, X, dP, pool_size=2):
        batch_size, _, channels = X.shape
        output_size = dP.shape[1]

        X_cut = X[:, :output_size * pool_size, :]
        X_pool = X_cut.reshape(batch_size, output_size, pool_size, channels)

        max_values = np.max(X_pool, axis=2, keepdims=True)
        mask = (X_pool == max_values)

        dX_pool = dP[:, :, None, :] * mask
        dX = np.zeros_like(X)
        dX[:, :output_size * pool_size, :] = dX_pool.reshape(
            batch_size, output_size * pool_size, channels
        )
        return dX

    def forward(self, X):
        Z1 = self.conv1d_forward(X, self.K1, self.b1)
        H1 = self.relu(Z1)
        P1 = self.maxpool1d_forward(H1)

        Z2 = self.conv1d_forward(P1, self.K2, self.b2)
        H2 = self.relu(Z2)
        P2 = self.maxpool1d_forward(H2)

        flat = P2.reshape(P2.shape[0], -1)

        Z3 = flat @ self.W3 + self.b3
        H3 = self.relu(Z3)

        Z4 = H3 @ self.W4 + self.b4
        Y_hat = self.softmax(Z4)

        cache = (Z1, H1, P1, Z2, H2, P2, flat, Z3, H3, Z4)
        return Y_hat, cache

    def cross_entropy(self, y, y_hat):
        eps = 1e-8
        y_hat = np.clip(y_hat, eps, 1 - eps)
        return -np.mean(np.log(y_hat[np.arange(len(y)), y.astype(int).ravel()]))

    def backward(self, X, y, y_hat, cache):
        Z1, H1, P1, Z2, H2, P2, flat, Z3, H3, Z4 = cache
        batch_size = X.shape[0]

        # Softmax + Cross Entropy
        dZ4 = y_hat.copy()
        dZ4[np.arange(batch_size), y.astype(int).ravel()] -= 1
        dZ4 /= batch_size

        dW4 = H3.T @ dZ4
        db4 = np.sum(dZ4, axis=0, keepdims=True)
        dH3 = dZ4 @ self.W4.T

        # Dense 3
        dZ3 = dH3 * self.relu_derivative(Z3)
        dW3 = flat.T @ dZ3
        db3 = np.sum(dZ3, axis=0, keepdims=True)
        dflat = dZ3 @ self.W3.T
        dP2 = dflat.reshape(P2.shape)

        # Pool2 + ReLU + Conv2
        dH2 = self.maxpool1d_backward(H2, dP2)
        dZ2 = dH2 * self.relu_derivative(Z2)
        dP1, dK2, db2 = self.conv1d_backward(P1, self.K2, dZ2)

        # Pool1 + ReLU + Conv1
        dH1 = self.maxpool1d_backward(H1, dP1)
        dZ1 = dH1 * self.relu_derivative(Z1)
        _, dK1, db1 = self.conv1d_backward(X, self.K1, dZ1)

        return {
            "dK1": dK1, "db1": db1,
            "dK2": dK2, "db2": db2,
            "dW3": dW3, "db3": db3,
            "dW4": dW4, "db4": db4,
        }

    def update(self, grads):
        self.K1 -= self.lr * grads["dK1"]
        self.b1 -= self.lr * grads["db1"]
        self.K2 -= self.lr * grads["dK2"]
        self.b2 -= self.lr * grads["db2"]
        self.W3 -= self.lr * grads["dW3"]
        self.b3 -= self.lr * grads["db3"]
        self.W4 -= self.lr * grads["dW4"]
        self.b4 -= self.lr * grads["db4"]

    def fit(self, X_train, y_train, X_val=None, y_val=None, epochs=50, batch_size=256, verbose=True):
        self.train_losses = []
        self.val_losses = []
        n = len(X_train)

        for epoch in range(epochs):
            perm = np.random.permutation(n)
            total_loss = 0.0
            num_batches = 0

            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                X_batch = X_train[idx]
                y_batch = y_train[idx]

                y_hat, cache = self.forward(X_batch)
                loss = self.cross_entropy(y_batch, y_hat)
                grads = self.backward(X_batch, y_batch, y_hat, cache)
                self.update(grads)

                total_loss += loss
                num_batches += 1

            avg_loss = total_loss / num_batches
            self.train_losses.append(avg_loss)

            val_msg = ""
            if X_val is not None and y_val is not None:
                y_val_hat, _ = self.forward(X_val)
                val_loss = self.cross_entropy(y_val, y_val_hat)
                self.val_losses.append(val_loss)
                val_msg = f" | Val Loss: {val_loss:.4f}"

            if verbose and ((epoch + 1) % 5 == 0 or epoch == 0):
                print(f"Epoch {epoch + 1:3d}/{epochs} | Train Loss: {avg_loss:.4f}{val_msg}")
        return self

    def predict_proba(self, X):
        y_prob, _ = self.forward(X)
        return y_prob

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)