import numpy
import math
from time import time
from numba import njit

t1 = time()
A_nodes = 1500*100*100
C = numpy.random.rand(A_nodes)
A = numpy.zeros((A_nodes,3))
B = numpy.zeros((A_nodes,3))
X = numpy.zeros(A_nodes)
Y = numpy.zeros(A_nodes)

# fill the arrays

@njit
def fill_matrix(A):
    for i in range(0,A_nodes):
        A[i,0] = 0.25
        A[i,1] = 1.0
        A[i,2] = 0.25
    A[0,0] = 0.0
    A[A_nodes-1,2] = 0.0

# the Thomas algorithm

@njit
def thomas_solver(A, B, C, X):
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

# multiply the tridiagonal matrix with a vector

@njit
def tridiagonal_product(A, X, Y):
    for i in range(0,A_nodes):
        Y[i] = A[i,1]*X[i]
        if (i > 0):
            Y[i] = Y[i] + A[i,0]*X[i-1]
        if (i < A_nodes-1):
            Y[i] = Y[i] + A[i,2]*X[i+1]

# solution algorithm

fill_matrix(A)                  
thomas_solver(A, B, C, X)
tridiagonal_product(A, X, Y)

print(A)
print(X)
print(C)
print(Y)
t2 = time()
print(t2-t1)
