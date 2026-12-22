
import numpy as np

np.set_printoptions(precision=3, suppress=True)


# ============================================================
# 1. VECTORS AND ELEMENTWISE OPERATIONS
# ============================================================

print("\n=== VECTORS ===")

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([10, 20, 30, 40, 50], dtype=float)

print("x:", x)
print("y:", y)
print("Addition:", x + y)
print("Subtraction:", x - y)
print("Elementwise multiplication:", x * y)
print("Scalar multiplication:", x * 2)
print("Elementwise square:", x ** 2)
print("Dot product:", np.dot(x, y))


# ============================================================
# 2. MATRICES
# ============================================================

print("\n=== MATRICES ===")

A = np.array([[1, 2], [3, 4]], dtype=float)
B = np.array([[5, 6], [7, 8]], dtype=float)

print("A:\n", A)
print("B:\n", B)
print("Elementwise multiplication:\n", A * B)
print("Matrix multiplication:\n", A @ B)
print("Transpose:\n", A.T)
print("Shape:", A.shape)
print("Number of dimensions:", A.ndim)


# ============================================================
# 3. STATISTICAL OPERATIONS
# ============================================================

print("\n=== STATISTICS ===")

data = np.array([10, 20, 30, 40, 50], dtype=float)

print("Mean:", np.mean(data))
print("Sum:", np.sum(data))
print("Standard deviation:", np.std(data))
print("Variance:", np.var(data))
print("Minimum:", np.min(data))
print("Maximum:", np.max(data))


# ============================================================
# 4. INDEXING AND SLICING
# ============================================================

print("\n=== INDEXING AND SLICING ===")

x = np.array([10, 20, 30, 40, 50, 60])

print("First element:", x[0])
print("Last element:", x[-1])
print("First three elements:", x[:3])
print("Elements 2 through 4:", x[1:4])
print("Every other element:", x[::2])

A = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
])

print("First row:", A[0, :])
print("Second column:", A[:, 1])
print("Bottom-right element:", A[2, 2])


# ============================================================
# 5. BROADCASTING
# ============================================================

print("\n=== BROADCASTING ===")

x = np.array([1, 2, 3])

print("Scalar addition:", x + 10)

A = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

b = np.array([10, 20, 30])

print("Add vector to each row:\n", A + b)


# ============================================================
# 6. RESHAPING
# ============================================================

print("\n=== RESHAPING ===")

x = np.arange(1, 13)

print("Original:", x)
print("2x6:\n", x.reshape(2, 6))
print("3x4:\n", x.reshape(3, 4))
print("4x3:\n", x.reshape(4, 3))

A = x.reshape(3, 4)

print("Flattened:", A.flatten())


# ============================================================
# 7. DATA NORMALIZATION
# ============================================================

print("\n=== NORMALIZATION ===")

X = np.array([
    [100, 2],
    [200, 4],
    [300, 6],
    [400, 8]
], dtype=float)

# Calculate statistics for each feature/column
mean = np.mean(X, axis=0)
std = np.std(X, axis=0)

# Standardize features to mean 0 and standard deviation 1
X_normalized = (X - mean) / std

print("Original data:\n", X)
print("Feature means:", mean)
print("Feature standard deviations:", std)
print("Normalized data:\n", X_normalized)
print("Normalized means:", np.mean(X_normalized, axis=0))


# ============================================================
# 8. VECTORIZATION
# ============================================================

print("\n=== VECTORIZATION ===")

x = np.arange(1, 6, dtype=float)

# Using a Python loop
loop_result = np.array([value ** 2 for value in x])

# Using NumPy vectorization
vectorized_result = x ** 2

print("Loop result:", loop_result)
print("Vectorized result:", vectorized_result)

assert np.allclose(loop_result, vectorized_result)

print("\nAll NumPy exercises completed successfully!")
