
import numpy as np

np.set_printoptions(precision=5, suppress=True)


# ============================================================
# 1. ANALYTICAL DERIVATIVE
# ============================================================

print("\n=== ANALYTICAL DERIVATIVE ===")

# f(w) = w^2
# df/dw = 2w

def f(w):
    return w ** 2

def df_dw(w):
    return 2 * w

w = 3.0

print("Function value:", f(w))
print("Analytical derivative:", df_dw(w))


# ============================================================
# 2. NUMERICAL DERIVATIVE
# ============================================================

print("\n=== NUMERICAL DERIVATIVE ===")

# Central difference approximation:
# f'(w) ≈ [f(w + epsilon) - f(w - epsilon)] / (2 * epsilon)

epsilon = 0.0001

numerical_derivative = (
    f(w + epsilon) - f(w - epsilon)
) / (2 * epsilon)

print("Analytical derivative:", df_dw(w))
print("Numerical derivative:", numerical_derivative)


# ============================================================
# 3. PARTIAL DERIVATIVES
# ============================================================

print("\n=== PARTIAL DERIVATIVES ===")

# f(x, y) = x^2 + 3y^2
#
# df/dx = 2x
# df/dy = 6y

def f_2d(x, y):
    return x ** 2 + 3 * y ** 2

def df_dx(x, y):
    return 2 * x

def df_dy(x, y):
    return 6 * y

x = 2.0
y = 4.0

print("Function value:", f_2d(x, y))
print("Partial derivative wrt x:", df_dx(x, y))
print("Partial derivative wrt y:", df_dy(x, y))


# ============================================================
# 4. GRADIENT VECTOR
# ============================================================

print("\n=== GRADIENT VECTOR ===")

# The gradient is a vector containing all partial derivatives.
#
# Gradient = [df/dx, df/dy]

def gradient_2d(x, y):
    return np.array([
        df_dx(x, y),
        df_dy(x, y)
    ])

print("Gradient:", gradient_2d(x, y))


# ============================================================
# 5. NUMERICAL GRADIENT
# ============================================================

print("\n=== NUMERICAL GRADIENT ===")

def numerical_gradient_2d(function, x, y, epsilon=0.0001):

    grad_x = (
        function(x + epsilon, y) -
        function(x - epsilon, y)
    ) / (2 * epsilon)

    grad_y = (
        function(x, y + epsilon) -
        function(x, y - epsilon)
    ) / (2 * epsilon)

    return np.array([grad_x, grad_y])

analytical = gradient_2d(x, y)
numerical = numerical_gradient_2d(f_2d, x, y)

print("Analytical gradient:", analytical)
print("Numerical gradient:", numerical)

assert np.allclose(analytical, numerical, atol=1e-5)


# ============================================================
# 6. CHAIN RULE
# ============================================================

print("\n=== CHAIN RULE ===")

# f(x) = (3x + 2)^2
#
# Outer derivative: 2(3x + 2)
# Inner derivative: 3
#
# df/dx = 2(3x + 2) * 3

def chain_function(x):
    return (3 * x + 2) ** 2

def chain_derivative(x):
    return 2 * (3 * x + 2) * 3

x = 2.0

numerical = (
    chain_function(x + epsilon) -
    chain_function(x - epsilon)
) / (2 * epsilon)

print("Function value:", chain_function(x))
print("Analytical derivative:", chain_derivative(x))
print("Numerical derivative:", numerical)

assert np.isclose(chain_derivative(x), numerical, atol=1e-5)


# ============================================================
# 7. GRADIENT DESCENT PREVIEW
# ============================================================

print("\n=== GRADIENT DESCENT ===")

# Minimize f(w) = (w - 5)^2
#
# The minimum occurs at w = 5.
# Gradient = 2(w - 5)

def loss(w):
    return (w - 5) ** 2

def gradient(w):
    return 2 * (w - 5)

w = 0.0
learning_rate = 0.1

for step in range(20):

    grad = gradient(w)

    # Update parameter in the direction of decreasing loss
    w = w - learning_rate * grad

    if step % 5 == 0:
        print(f"Step {step}: w={w:.4f}, loss={loss(w):.6f}")

print("Final weight:", w)
print("Final loss:", loss(w))

print("\nAll gradient exercises completed successfully!")
