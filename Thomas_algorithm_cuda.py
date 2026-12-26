import numpy
import cupy
import math
from time import time
from numba import cuda

t1 = time()
A_nodes = 1500*100*100
C = cupy.random.rand(A_nodes)
A = cupy.zeros((A_nodes,3))
B = cupy.zeros((A_nodes,3))
X = cupy.zeros(A_nodes)
Y = cupy.zeros(A_nodes)

threads = 256
blocks = (A_nodes + threads - 1)//threads

# fill the arrays (one thread per row)

@cuda.jit
def fill_matrix(A):
    i = cuda.grid(1)
    if (i < A_nodes):
        A[i,0] = 0.25
        A[i,1] = 1.0
        A[i,2] = 0.25
        if (i == 0):
            A[0,0] = 0.0
        if (i == A_nodes-1):
            A[A_nodes-1,2] = 0.0

# the Thomas algorithm
#   every row needs the row before it (forward sweep) or the row after it (back substitution), so one thread walks the
#   whole line; in 3D every grid line is its own system and gets its own thread

@cuda.jit
def thomas_solver(A, B, C, X):
    line = cuda.grid(1)
    if (line == 0):
        for i in range(0,A_nodes):
            if (i == 0):
                B[0,0] = A[0,1]
                B[0,1] = A[0,2]/B[0,0]
                B[0,2] = C[0]/A[0,1]
            else:
                B[i,0] = A[i,1] - A[i,0]*B[i-1,1]
                B[i,1] = A[i,2]/B[i,0]
                B[i,2] = (C[i] - A[i,0]*B[i-1,2])/B[i,0]
        for i in range(A_nodes,0,-1):
            if (i == A_nodes):
                X[i-1] = B[i-1,2]
            else:
                X[i-1] = B[i-1,2] - B[i-1,1]*X[i]

# multiply the tridiagonal matrix with a vector (one thread per row)

@cuda.jit
def tridiagonal_product(A, X, Y):
    i = cuda.grid(1)
    if (i < A_nodes):
        Y[i] = A[i,1]*X[i]
        if (i > 0):
            Y[i] = Y[i] + A[i,0]*X[i-1]
        if (i < A_nodes-1):
            Y[i] = Y[i] + A[i,2]*X[i+1]

# solution algorithm

fill_matrix[blocks, threads](A)
thomas_solver[1, 1](A, B, C, X)
tridiagonal_product[blocks, threads](A, X, Y)

print(A)
print(X)
print(C)
print(Y)
print('max |Y - C| =', float(cupy.max(cupy.abs(Y - C))))
t2 = time()
print(t2-t1)
