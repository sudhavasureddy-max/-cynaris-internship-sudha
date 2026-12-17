

import numpy as np

# 1D Array
arr1 = np.array([10, 20, 30, 40])
print("1D Array:", arr1)
print("1D Shape:", arr1.shape)

# 2D Array
arr2 = np.array([[1, 2, 3],
                 [4, 5, 6]])
print("2D Array:")
print(arr2)
print("2D Shape:", arr2.shape)

# 3D Array
arr3 = np.array([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
])
print("3D Array:")
print(arr3)
print("3D Shape:", arr3.shape)