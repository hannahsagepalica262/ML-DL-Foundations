import numpy as np

#Training data
x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 6, 8, 10], dtype=float)

#Model: prediction = w * x
def predict(w, x):
    return w * x

#Loss: Mean Squared Error 
def loss(w, x, y):
    predictions = predict(w, x)
    return np.mean((predictions - y) ** 2)

#Gradient of the loss with respect to w (weight)
def gradient(w, x, y): 
    predictions = predict(w, x)
    return (2 / len(x)) * np.sum(x * (predictions - y))

'''for w in [0, 1, 2, 3, 4]:
    print(f"w={w}, loss={loss(w, x, y)}")
'''
w = 0.0
learning_rate = 0.01

for step in range(100):
    #1.Calculate gradient
    curr_grad = gradient(w, x, y)
    #2:Update weight
    w = w - (learning_rate * curr_grad)
    #3:Print weight and loss every 10 steps
    if step % 10 == 0:
        print(f"step={step}: w={w}, loss={loss(w, x, y)}")

new_x = 6
prediction = predict(w, new_x)

print(prediction)

