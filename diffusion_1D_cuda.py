import numpy
import cupy
import math 
import numba
import time
from numba import cuda
import matplotlib.pyplot as plt

t1 = time.time()

length = 0.25
height = 0.25
width = 0.25
M = 51
N = 51
O = 51
delta_x = length/(M-1)

m1 = M
n1 = N-1
o1 = O-1
m2 = M-1
n2 = N
o2 = O-1
m3 = M-1
n3 = N-1
o3 = O
u_nodes = m1*n1*o1
v_nodes = m2*n2*o2
w_nodes = m3*n3*o3
p_nodes = M*(N+1)*(O+1)

v1 = 5.0
v2 = 3.0
viscosity = 0.001
density = 1.0
delta_t = 0.001
k_viscosity = viscosity/density
F = (delta_t)/(delta_x)
coeff = (k_viscosity*delta_t)/(delta_x*delta_x)

# matrix arrays

vel_num = cupy.zeros(m1)
vel_old = cupy.zeros(m1)

u_num = cupy.zeros(m1)
u_old = cupy.zeros(m1)

# obtain the velocity fields

def obtain_x_velocity():
    n = 0
    for k in range(0,m1):
        if (k == 0):
            u_num[n] = v1
        elif (k == m1-1):
            u_num[n] = v2
        else:
            u_num[n] = u_old[n] + coeff*(u_num[n+1] - 2.0*u_num[n] + u_num[n-1])
        n = n + 1

@cuda.jit
def obtain_u(vel_num,vel_old,coeff,v1,v2,m1):
    idx = cuda.grid(1) 
    if idx < vel_num.size:
        if (idx == 0):
            vel_num[idx] = v1
        elif (idx == m1-1):
            vel_num[idx] = v2
        else:
            vel_num[idx] = vel_old[idx] + coeff*(vel_num[idx+1] - 2.0*vel_num[idx] + vel_num[idx-1])

obtain_x_velocity()
#print(u_num)

for i in range(0,200000):
    obtain_u[200, 256](vel_num,vel_old,coeff,v1,v2,m1)
    vel_old = vel_num

print(vel_num)
#print(cupy.allclose(vel_num,vel_old))
u_profile = vel_num.get()

'''
for i in range2500):
    obtain_x_velocity()
    print('completed time step',i)
    u_old = u_num
'''
# print the results

print('\n')
r_x = numpy.linspace(0.0,length,m1)
vel_profile = v1 + (v2*r_x)/length - (v1*r_x)/length
err = u_profile - vel_profile
print('variance of error between the numerical result and the analytical result: ',numpy.var(err),'\n')
t2 = time.time()
print('real time taken',t2-t1)

# plot the graphs

plt.plot(r_x,u_profile,'--o',label='Numerical')
plt.plot(r_x,vel_profile,'--',label='Analytical')
plt.xlabel("Length")
plt.ylabel("T")
plt.rcParams.update({'font.size': 22})
plt.legend(loc=2)
plt.savefig('graph_new')
