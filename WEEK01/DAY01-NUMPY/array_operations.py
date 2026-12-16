import numpy as np

# Broadcasting
a = np.array([10, 20, 30])
b = 5

print("Broadcasting:", a + b)

# Vectorised Operations
x = np.array([1, 2, 3, 4, 5])

print("Addition:", x + 10)
print("Multiplication:", x * 2)
print("Square:", x ** 2)

# Matrix Multiplication
m1 = np.array([[1, 2],
               [3, 4]])

m2 = np.array([[5, 6],
               [7, 8]])

result = np.matmul(m1, m2)

print("Matrix Multiplication:")
print(result)