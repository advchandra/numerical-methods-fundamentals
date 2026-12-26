import numpy
import scipy
import sys
numpy.set_printoptions(threshold=sys.maxsize)

length = 0.25
height = 0.20
M = 26
N = 21
m1 = M
n1 = N-1
m2 = M-1
n2 = N
delta_x = length/(M-1)
viscosity = 0.05
density = 1.0
delta_t = 0.001
k_viscosity = viscosity/density
F = (delta_t)/(delta_x)
coeff = (k_viscosity*delta_t)/(delta_x*delta_x)

# u velocity

Ap = numpy.zeros(M*N)
Ae = numpy.zeros(M*N)
Aw = numpy.zeros(M*N)
An = numpy.zeros(M*N)
As = numpy.zeros(M*N)

def fill_x():
    n = 0
    for i in range(0,n1):
        for j in range(0,m1):
            if (j == 0):
                Ap[n] = 2.0
                u_source[n] = 1.0
                u_prev[n] = 1.0
            elif (j == m1-1):
                Ap[n] = 1.0 + coeff
                Aw[n] = - coeff
            elif (i == 0):
                Ap[n] = 1.0 + coeff
                An[n] = - coeff
            elif(i == n1-1):
                Ap[n] = 1.0 + coeff
                As[n] = - coeff
            else:
                Ap[n] = 1.0 + 4.0*coeff
                Aw[n] = - coeff
                Ae[n] = - coeff
                An[n] = - coeff
                As[n] = - coeff
            n = n + 1

u = numpy.zeros(m1*n1)
u_source = numpy.zeros(m1*n1)
u_prev = numpy.zeros(m1*n1)
fill_x()
vec_a = u_prev+u_source
A = scipy.sparse.dia_matrix((m1*n1,m1*n1))

def fill_matrix_A():
	A.setdiag(Ap,k=0)
	A.setdiag(Ae,k=1)
	A.setdiag(Aw[1:],k=-1)
	A.setdiag(An,k=m1)
	A.setdiag(As[m1:],k=-m1)

fill_matrix_A()

# v velocity

Ap = numpy.zeros(M*N)
Ae = numpy.zeros(M*N)
Aw = numpy.zeros(M*N)
An = numpy.zeros(M*N)
As = numpy.zeros(M*N)

def fill_y():
    n = 0
    for i in range(0,n2):
        for j in range(0,m2):
            if (j == 0):
                Ap[n] = 1.0 + 3.0*coeff
                Ae[n] = - coeff
                v_source[n] = 2.0*coeff*0.0
            elif (j == m2-1):
                Ap[n] = 1.0 + coeff
                Aw[n] = - coeff
            elif (i == 0):
                Ap[n] = 1.0 + coeff
                An[n] = - coeff
            elif (i == n2-1):
                Ap[n] = 1.0 + coeff
                As[n] = - coeff
            else:
                Ap[n] = 1.0 + 4.0*coeff
                Ae[n] = - coeff
                Aw[n] = - coeff
                An[n] = - coeff
                As[n] = - coeff
            n = n + 1

v = numpy.zeros(m2*n2)
v_source = numpy.zeros(m2*n2)
v_prev = numpy.zeros(m2*n2)
fill_y()
vec_b = v_source+v_prev
B = scipy.sparse.dia_matrix((m2*n2,m2*n2))

def fill_matrix_B():
	B.setdiag(Ap,k=0)
	B.setdiag(Ae,k=1)
	B.setdiag(Aw[1:],k=-1)
	B.setdiag(An,k=m2)
	B.setdiag(As[m2:],k=-m2)

fill_matrix_B()

u = scipy.sparse.linalg.spsolve(A,vec_a)
v = scipy.sparse.linalg.spsolve(B,vec_b)

print(u)
print(v)

# velocity divergence/pressure

vel_div = numpy.zeros((M-1)*(N-1))
d_cen = numpy.zeros(M*(N-1))
d1 = numpy.zeros(M*(N-1))
d2 = numpy.zeros(M*(N-1))
d3 = numpy.zeros(M*(N-1))
d4 = numpy.zeros(M*(N-1))
pressure = numpy.zeros(M*(N-1))
vec_b = numpy.zeros(M*(N-1))

def velocity_divergence():
    n = 0
    for j in range(0,N-1):
        for k in range(0,M-1):
            vel_div[n] = (u[j*m1 + k+1] - u[j*m1 + k] + v[j*m2 + k + m2] - v[j*m2 + k])
            #print(u[j*m1 + k],u[j*m1 + k+1],v[j*m2 + k],v[j*m2 + k + m2])
            n = n + 1

def pressure_field():
    n = 0
    for j in range(0,N-1):
        for k in range(0,M):
            if (k == M-1):
                d_cen[n] = 1.0
            else:
                if (k == 0):
                    d_cen[n] = d_cen[n] + 1.0
                    d1[n] = d1[n] - 1.0
                if (j == 0):
                    d_cen[n] = d_cen[n] + 1.0
                    d3[n] = d3[n] - 1.0
                if (j == N-2):
                    d_cen[n] = d_cen[n] + 1.0
                    d4[n] = d4[n] - 1.0
                if (j != 0 and j != N-2):
                    d_cen[n] = d_cen[n] + 2.0
                    d3[n] = d3[n] - 1.0
                    d4[n] = d4[n] - 1.0
                if (k != 0 and k != M-1):
                    d_cen[n] = d_cen[n] + 2.0
                    d1[n] = d1[n] - 1.0
                    d2[n] = d2[n] - 1.0 
            n = n + 1

velocity_divergence()
pressure_field()

#print(vel_div)
#print(d_cen)
#print(d1)
#print(d2)
#print(d3)
#print(d4)

def fill_matrix_P():
	P.setdiag(d_cen,k=0)
	P.setdiag(d1,k=1)
	P.setdiag(d2[1:],k=-1)
	P.setdiag(d3,k=M)
	P.setdiag(d4[M:],k=-M)

P = scipy.sparse.dia_matrix((M*(N-1),M*(N-1)))
fill_matrix_P()

def obtain_b():
    n = 0
    p = 0
    for j in range(0,N-1):
        for k in range(0,M):
            if (k != M-1):
                vec_b[n] = vel_div[p]
                p = p + 1
            n = n + 1

obtain_b()
#print(vec_b)
pressure = scipy.sparse.linalg.spsolve(P,vec_b)
print(pressure)

# pressure gradients

def pressure_gradient_x():
    n = 0
    for j in range(0,N-1):  
        for k in range(0,M):
            if (k != 0):
                grad_px[n] = pressure[j*M + k] - pressure[j*M + k-1]
                #print(n,j*M + k,j*M + k-1,pressure[j*M + k],pressure[j*M + k-1])
            n = n + 1

def pressure_gradient_y():
    n = 0
    for j in range(0,N):
        for k in range(0,M-1):
            if (j == 0 or j == N-1):
                grad_py[n] = 0.0
            else:
                grad_py[n] = pressure[j*M + k] - pressure[j*M + k - M]
                print(pressure[j*M + k],pressure[j*M + k - M])
            n = n + 1

grad_px = numpy.zeros(m1*n1)
grad_py = numpy.zeros(m2*n2)
pressure_gradient_x()
pressure_gradient_y()
print(grad_px)
print(grad_py)

u = u + grad_px
v = v + grad_py

print(u)
print(v)

velocity_divergence()
print(vel_div)
print(numpy.linalg.norm(vel_div))
