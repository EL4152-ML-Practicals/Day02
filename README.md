# 📚 Day 02: Matrices & Linear Algebra with NumPy

🎯 **Overview**: Master matrix operations and linear algebra fundamentals essential for machine learning!

---

## 🔢 Matrix Basics

### 📦 Creating Arrays & Matrices

```python
x = [1, 2, 3, 4, 5]
x = np.array(x)  # Convert list to NumPy array
m = np.array([[1, 5, 2], [4, 7, 4], [2, 0, 9]])  # 3x3 matrix
```

---

## ⚙️ Matrix Operations

| Operation      | Symbol | Description                     | Code               |
| -------------- | ------ | ------------------------------- | ------------------ |
| 🔄 Transpose   | T      | Flip rows and columns           | `m.transpose()`    |
| 🎯 Determinant | \|A\|  | Scalar value of matrix          | `np.linalg.det(m)` |
| ↩️ Inverse     | A⁻¹    | Reverse operation (A × A⁻¹ = I) | `np.linalg.inv(m)` |
| 🔗 Dot Product | ·      | Matrix multiplication           | `np.dot(m, m_inv)` |

### 📋 Key Insight

- **Identity Matrix (I)**: When you multiply a matrix by its inverse, you get the identity matrix!
  ```python
  iden_m = np.dot(m, m_inv)  # Result is approximately [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  ```

---

## 🔐 Eigenvalues & Eigenvectors

💡 **What are they?** Special values and directions that characterize a matrix's behavior!

```python
eigen_values, eigen_vectors = np.linalg.eig(m)
# eigen_values: Special scalar numbers
# eigen_vectors: Directions (columns) corresponding to each eigenvalue
```

📌 **Usage in ML**: Dimensionality reduction, PCA (Principal Component Analysis)

---

## 📊 Singular Value Decomposition (SVD)

🎓 **SVD Formula**: A = U × Σ × V^T

```python
U, S, Vt = np.linalg.svd(m)

# U: Unitary matrix (orthogonal)
# S: Singular values (diagonal elements)
# Vt: Conjugate transpose of V
```

🚀 **Why SVD?** Powerful for data compression, noise reduction, and ML feature extraction!

---

## 🏗️ Creating Arrays

### 🟤 Zeros Array

```python
zeros_arr = np.zeros((2, 3))  # Create 2×3 matrix filled with zeros
```

### ⚪ Ones Array

```python
ones_arr = np.ones((3, 4))  # Create 3×4 matrix filled with ones
ones_arr = np.ones((1, 5), dtype=np.int32)  # Specify data type
```

---

## 🎲 Random Numbers & Statistics

### 🔀 Generate Random Numbers

```python
nums = np.random.randint(1, 20, size=(1, 15))[0]  # Random integers 1-19
```

### 📈 Descriptive Statistics

| Statistic   | Symbol | Meaning                     | Code                      |
| ----------- | ------ | --------------------------- | ------------------------- |
| 📏 Mean     | μ      | Average value               | `np.mean(nums)`           |
| 📌 Median   | Q₂     | Middle value                | `np.median(nums)`         |
| 🔤 Mode     | M      | Most frequent value         | `sp.stats.mode(nums)`     |
| 📐 Std Dev  | σ      | Data spread/dispersion      | `np.std(nums)`            |
| 📊 Variance | σ²     | Squared standard deviation  | `np.var(nums)`            |
| ↪️ Skewness | γ₁     | Distribution asymmetry      | `sp.stats.skew(nums)`     |
| 📈 Kurtosis | γ₂     | Distribution tail heaviness | `sp.stats.kurtosis(nums)` |

---

## 🛠️ Key Libraries

- 🟦 **NumPy** (`np`): Matrix operations, linear algebra, random numbers
- 🔬 **SciPy** (`sp`): Advanced statistics and scientific computing

---

## ✅ Concepts Mastered

| Concept          | What You Learned                                           |
| ---------------- | ---------------------------------------------------------- |
| 🔢 Matrices      | Creating, manipulating, and understanding matrix structure |
| ⚙️ Operations    | Transpose, determinant, inverse, dot product               |
| 🔐 Eigenanalysis | Finding eigenvectors and eigenvalues for decomposition     |
| 📊 SVD           | Singular Value Decomposition for feature extraction        |
| 🎲 Random Data   | Generating and analyzing random datasets                   |
| 📈 Statistics    | Computing essential statistical measures                   |

---

## 🎓 Why This Matters for ML?

✨ **Matrices are everywhere in Machine Learning!**

- **Neural Networks**: Weights stored in matrices
- **Dimensionality Reduction**: SVD, PCA use eigenanalysis
- **Optimization**: Gradient descent uses matrix operations
- **Data Processing**: Most datasets are represented as matrices

🚀 **You're now ready for advanced ML algorithms!**
