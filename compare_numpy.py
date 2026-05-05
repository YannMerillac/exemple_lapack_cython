import numpy as np
from lapack_wrapper import cython_dgeev, cython_zheevd, cython_zherk

# Create a random matrix (must be Fortran-contiguous or we transpose)
A = np.array([[1.0, 2.0], [3.0, 4.0]], order='F')

# Call our Cython function
wr, wi = cython_dgeev(A.copy())

print(f"Real parts: {wr}")
print(f"Imaginary parts: {wi}")

# Comparison with NumPy
np_eig = np.linalg.eigvals(A)
print(f"NumPy eigenvalues: {np_eig}")

# Create a complex Hermitian matrix
# A = [[2, 1+i], [1-i, 3]]
A = np.array([[2.0 + 0j, 1.0 + 1j], 
              [1.0 - 1j, 3.0 + 0j]], dtype=np.complex128, order='F')

# Call the Cython function
eigenvalues, eigenvectors = cython_zheevd(A.copy())

print("Eigenvalues (Real):", eigenvalues)
print("Eigenvectors Matrix:\n", eigenvectors)

# Verify with NumPy
np_w, np_v = np.linalg.eigh(A)
print("NumPy match:", np.allclose(eigenvalues, np_w))

B = np.random.rand(1000, 4) + 1j * np.random.rand(1000, 4)
corr = cython_zherk(B, 1.0)
corr_numpy = B.T.conj() @ B

print(np.abs(corr - corr_numpy).max())
