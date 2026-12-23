import numpy as np

X = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([42, 48, 55, 61, 68], dtype=float)

def predict(X, w, b):
    return w * X + b

def mse_loss(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)

predictions = predict(X, w=5, b=40)
loss = mse_loss(predictions, y)

print(predictions)
print(loss)

def compute_gradients(X, y, w, b):
    y_pred = predict(X, w, b)

    error = y_pred - y

    grad_w = (2 / len(X)) * np.sum(X * error)
    grad_b = (2 / len(X)) * np.sum(error)

    return grad_w, grad_b

def train(X, y, w, b, learning_rate, epochs):

    for epoch in range(epochs):

        grad_w, grad_b = compute_gradients(X, y, w, b)

        w = w - learning_rate * grad_w
        b = b - learning_rate * grad_b

        if epoch % 100 == 0:
            predictions = predict(X, w, b)
            loss = mse_loss(predictions, y)

            print(f"Epoch {epoch}: Loss = {loss:.4f}")

    return w, b

w = 0.0
b = 0.0

w, b = train(
    X, y,
    w, b,
    learning_rate=0.001,
    epochs=5000
)

print("Final weight:", w)
print("Final bias:", b)

print("Predictions:", predict(X, w, b))

print("Predictions:", predict(8.8, w, b))
