import numpy
import scipy
import math
import matplotlib.pyplot as plt

# all the variable lists used - some are common to the four schemes
# the grid is staggered which keeps the boundary values at the nodes being evaluated
# diffusion is classic central differencing for the fou, cds and the van Leer schemes
# convection is the primary source of investigation
# the exponential scheme is dependent on the Peclet number - at 0 and very high Pe

L = 1.0
N = 21
v1 = 4.0
v2 = 2.0

viscosity = 0.1
density = 15.0
delta_x = L/(N-1)
alpha_x = density/delta_x
beta_x = viscosity/(delta_x**2)
alpha_exp = (density*delta_x)/viscosity             # needed specifically for the exponential scheme
beta_exp = density                                  # needed specifically for the exponential scheme

# matrix arrays

T = numpy.array(N)
Ap = numpy.zeros(N)
Ae = numpy.zeros(N)
Aw = numpy.zeros(N)
B = numpy.zeros(N)

# first order upwind

def upwind():
    for i in range(0,N):
        if(i == 0):
            Ap[i] = 1.0
            Aw[i] = 0.0
            Ae[i] = 0.0
            B[i] = v1
        elif(i == N-1):
            Ap[i] = 1.0
            Aw[i] = 0.0
            Ae[i] = 0.0
            B[i] = v2
        else:
            Ap[i] = 2.0*beta_x + alpha_x
            Aw[i] = -1.0*beta_x - 1.0*alpha_x
            Ae[i] = -1.0*beta_x
            B[i] = 0.0

# central differencing 

def cds():
    for i in range(0,N):
        if(i == 0):
            Ap[i] = 1.0
            Aw[i] = 0.0
            Ae[i] = 0.0
            B[i] = v1
        elif(i == N-1):
            Ap[i] = 1.0
            Aw[i] = 0.0
            Ae[i] = 0.0
            B[i] = v2
        else:
            Ap[i] = 2.0*beta_x
            Aw[i] = -1.0*beta_x - 0.5*alpha_x
            Ae[i] = -1.0*beta_x + 0.5*alpha_x
            B[i] = 0.0

# exponential scheme

def exponential():
    for i in range(0,N):
        if(i == 0):
            Ap[i] = 1.0
            Aw[i] = 0.0
            Ae[i] = 0.0
            B[i] = v1
        elif(i == N-1):
            Ap[i] = 1.0
            Aw[i] = 0.0
            Ae[i] = 0.0
            B[i] = v2
        else:
            Ap[i] = beta_exp + (2.0*beta_exp)/(math.exp(alpha_exp) - 1.0)
            Aw[i] = -1.0*beta_exp - beta_exp/(math.exp(alpha_exp) - 1.0)
            Ae[i] = -1.0*beta_exp/(math.exp(alpha_exp) - 1.0)
            B[i] = 0.0

# van Leer scheme

def van_Leer():
    for i in range(0,N):
        delta = 1e-7
        re = 0.0
        rw = 0.0
        if(i > 0 and i < N-1):
            if(u[i+1] - u[i] >= 0.0):
                delta_e = delta
            else:
                delta_e = -1.0*delta
            re = (u[i] - u[i-1] + delta_e)/(u[i+1] - u[i] + delta_e)
            if(i == 1):
                rw = 1.0
            else:
                if(u[i] - u[i-1] >= 0.0):
                    delta_w = delta
                else:
                    delta_w = -1.0*delta
                rw = (u[i-1] - u[i-2] + delta_w)/(u[i] - u[i-1] + delta_w)
        phi_e = (re + math.fabs(re))/(1.0 + re)
        phi_w = (rw + math.fabs(rw))/(1.0 + rw)
        if(i == 0):
            Ap[i] = 1.0
            Aw[i] = 0.0
            Ae[i] = 0.0
            B[i] = v1
        elif(i == N-1):
            Ap[i] = 1.0
            Aw[i] = 0.0
            Ae[i] = 0.0
            B[i] = v2
        else:
            Ap[i] = 2.0*beta_x + alpha_x
            Aw[i] = -1.0*beta_x - alpha_x
            Ae[i] = -1.0*beta_x
            B[i] = alpha_x*0.5*phi_w*(u[i] - u[i-1]) - alpha_x*0.5*phi_e*(u[i+1] - u[i])

# construct matrix A

A = scipy.sparse.dia_matrix((N,N))
def fill_matrix_A():
    A.setdiag(Ap,k=0)
    A.setdiag(Ae,k=1)
    A.setdiag(Aw[1:],k=-1)

# finding the solutions

upwind()
fill_matrix_A()
T_upwind = scipy.sparse.linalg.spsolve(A,B)
print(T_upwind)

cds()
fill_matrix_A()
T_cds = scipy.sparse.linalg.spsolve(A,B)
print(T_cds)

exponential()
fill_matrix_A()
T_exp = scipy.sparse.linalg.spsolve(A,B)
print(T_exp)

tol = 1.0e-12
change = 1.0
ctr = 0
u = numpy.zeros(N)
while (change > tol):
    van_Leer()
    fill_matrix_A()
    T_tvd = scipy.sparse.linalg.spsolve(A,B)
    change = numpy.max(numpy.fabs(T_tvd - u))
    #print(change)
    u = T_tvd.copy()
    ctr = ctr + 1

print(T_tvd)

# analyzing the solutions

print('\n')
Peclet = density*L/viscosity
print('Peclet number : ',Peclet,'\n')
r_x = numpy.linspace(0.0,L,N)
coeff1 = numpy.exp((Peclet*r_x)/L)
coeff2 = numpy.exp(Peclet)
profile = v1 + (v2-v1)*((coeff1 - 1.0)/(coeff2 - 1.0))
print('analytical solution \n',profile,'\n')

err_upwind = T_upwind - profile
err_cds = T_cds - profile
err_exp = T_exp - profile
err_tvd = T_tvd - profile
print('RMS error between the numerical result and the analytical result for the upwind scheme:',math.sqrt(numpy.mean(err_upwind*err_upwind)),'\n')
print('RMS error between the numerical result and the analytical result for the central differencing scheme:',math.sqrt(numpy.mean(err_cds*err_cds)),'\n')
print('RMS error between the numerical result and the analytical result for the exponential scheme:',math.sqrt(numpy.mean(err_exp*err_exp)),'\n')
print('RMS error between the numerical result and the analytical result for the van Leer scheme:',math.sqrt(numpy.mean(err_tvd*err_tvd)),'\n')

# plot the graphs

plt.rcParams.update({'font.size': 22})
plt.plot(r_x,profile,'-',color='k',label='Analytical')
plt.plot(r_x,T_upwind,'--o',label='Upwind')
plt.plot(r_x,T_cds,'--s',label='Central')
plt.plot(r_x,T_exp,'--^',label='Exponential')
plt.plot(r_x,T_tvd,'--d',label='van Leer')
plt.xlabel("Length")
plt.ylabel("Velocity")

#plt.legend(loc=2)    # changed 26 Dec 2026: the legend covered the curves
plt.legend(loc=3,fontsize=16)
plt.tight_layout()
plt.savefig('convection_diffusion_1D_schemes.png')
plt.show()
