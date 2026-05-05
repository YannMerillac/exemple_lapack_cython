# cython: language_level=3
import numpy as np
cimport numpy as cnp
from scipy.linalg.cython_lapack cimport dgeev, zheevd
from scipy.linalg.cython_blas cimport zherk


def cython_dgeev(double[:, ::1] A):
    """
    Computes eigenvalues for a real square matrix A using LAPACK dgeev.
    A is modified in-place (LAPACK standard).
    """
    cdef int n = A.shape[0]
    cdef int lda = n
    
    # Output arrays for eigenvalues (Real and Imaginary parts)
    cdef double[::1] wr = np.empty(n, dtype=np.float64)
    cdef double[::1] wi = np.empty(n, dtype=np.float64)
    
    # We aren't computing eigenvectors in this simple example
    cdef char jobvl = b'N' 
    cdef char jobvr = b'N'
    
    # Dummy variables for eigenvectors since jobs are 'N'
    cdef double* vl = NULL
    cdef double* vr = NULL
    cdef int ldvl = 1
    cdef int ldvr = 1
    
    # Workspace query
    cdef int info = 0
    cdef int lwork = -1
    cdef double wkopt
    cdef double[::1] work
    
    # First call to dgeev to find the optimal workspace size
    dgeev(&jobvl, &jobvr, &n, &A[0, 0], &lda, &wr[0], &wi[0], 
          vl, &ldvl, vr, &ldvr, &wkopt, &lwork, &info)
    
    # Allocate workspace
    lwork = <int>wkopt
    work = np.empty(lwork, dtype=np.float64)
    
    # The actual calculation
    dgeev(&jobvl, &jobvr, &n, &A[0, 0], &lda, &wr[0], &wi[0], 
          vl, &ldvl, vr, &ldvr, &work[0], &lwork, &info)
    
    if info > 0:
        raise ValueError(f"LAPACK dgeev failed with info {info}")
        
    return np.asarray(wr), np.asarray(wi)


def cython_zheevd(double complex[:, ::1] A):
    """
    Computes eigenvalues and eigenvectors for a complex Hermitian matrix 
    using the Divide and Conquer algorithm (zheevd).
    """
    cdef int n = A.shape[0]
    cdef int lda = n
    cdef int info = 0
    
    cdef char jobz = b'V' # 'V' = Compute eigenvalues and eigenvectors
    cdef char uplo = b'U' # 'U' = Upper triangle is stored
    
    # Eigenvalues are ALWAYS real for Hermitian matrices
    cdef double[::1] w = np.empty(n, dtype=np.float64)
    
    # Workspace query variables
    cdef double complex wkopt
    cdef int lwork = -1
    
    cdef double rwkopt
    cdef int lrwork = -1
    
    cdef int iwkopt
    cdef int liwork = -1
    
    # 1. Workspace Query
    # Ask LAPACK for the optimal sizes of work, rwork, and iwork
    zheevd(&jobz, &uplo, &n, &A[0, 0], &lda, &w[0], 
           &wkopt, &lwork, &rwkopt, &lrwork, &iwkopt, &liwork, &info)
    
    # 2. Allocate workspaces
    lwork = <int>wkopt.real
    cdef double complex[::1] work = np.empty(lwork, dtype=np.complex128)
    
    lrwork = <int>rwkopt
    cdef double[::1] rwork = np.empty(lrwork, dtype=np.float64)
    
    liwork = iwkopt
    cdef int[::1] iwork = np.empty(liwork, dtype=np.int32)
    
    # 3. The actual computation
    zheevd(&jobz, &uplo, &n, &A[0, 0], &lda, &w[0], 
           &work[0], &lwork, &rwork[0], &lrwork, &iwork[0], &liwork, &info)
    
    if info != 0:
        raise ValueError(f"LAPACK zheevd failed with info {info}")
        
    # A is overwritten with the orthonormal eigenvectors
    return np.asarray(w), np.asarray(A)


def cython_zherk(double complex[:, ::1] A, double alpha, double beta=0.0):
    """
    Computes C = alpha * A.H @ A + beta * C
    A is C-contiguous with shape (M, N)
    """
    cdef int i,j
    cdef int m = A.shape[0]
    cdef int n = A.shape[1]
    
    # The result C will be (N, N)
    # We create it in C-order. 
    cdef double complex[:, ::1] C = np.zeros((n, n), dtype=np.complex128)

    # BLAS Parameters for C-contiguous A^H @ A:
    # We treat A (M,N) C-style as B (N,M) F-style.
    # To get (N,N) output, the 'n' parameter for BLAS is N.
    # The 'k' parameter (inner dimension) is M.
    cdef char* uplo = 'L'   # 'L' in BLAS + C-order view = Upper Triangle in result
    cdef char* trans = 'n'  # 'n' in BLAS because we are treating A as A.T
    cdef int nn = n
    cdef int kk = m
    cdef int lda = n        # Leading dimension is the number of columns
    cdef int ldc = n

    zherk(uplo, trans, &nn, &kk, &alpha, &A[0,0], &lda, &beta, &C[0,0], &ldc)
    
    # fill lower triangular part
    for i in range(n):
        for j in range(i + 1, n):
            C[j, i].real = C[i, j].real
            C[j, i].imag = -C[i, j].imag  # Conjugate

    return np.asarray(C)