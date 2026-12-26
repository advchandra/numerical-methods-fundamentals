# changes on 26 Dec 2026 (originals kept as comments, marked "changed 26 Dec 2026"):
#   line 658: the second bcast of div_offs by rank 0 is commented out
#   lines 686 and 734: the quotes that switched off the pressure solve and projection are commented out
# run with 6 processes: mpirun -n 6 python cough_mpi_latest.py
# (the 82 x 27 x 27 = 59778 pressure unknowns must split evenly over the processes; 4 does not divide 59778)

import numpy
import matplotlib.pyplot as plt
import scipy
import math
import sys
import time
from mpi4py import MPI
numpy.set_printoptions(threshold=sys.maxsize)

# initialize mpi

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# define variables: delta_x should equal delta_y and delta_z

length = 0.81
height = 0.25
width = 0.25
M = 82
N = 26
O = 26
density = 1.0
viscosity = 1.6e-5
k_viscosity = viscosity/density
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

t = 0.35
delta_t = 0.0002

nodes = M*N*O
p_nodes = (M)*(N+1)*(O+1)
alpha_x = (k_viscosity*delta_t)/delta_x**2
beta_x = (delta_t)/delta_x

v_max = 4.8
time_steps1 = int(0.15/delta_t)
time_steps2 = int(0.25/delta_t)
v1 = numpy.linspace(0.0,v_max,time_steps1+1)
v2 = numpy.linspace(v_max,0.0,time_steps2+1)
v2 = v2[1:time_steps2+1]
v3 = numpy.concatenate((v1,v2))
time_steps = int(t/delta_t)
inlet_vel = numpy.zeros(time_steps)
nn = numpy.size(v3)
for i in range(0,time_steps):
    if (i < nn):
        inlet_vel[i] = v3[i]
    else:
        inlet_vel[i] = 0.0

# construct arrays

n_size = int(p_nodes/size)
d_cen = numpy.zeros(n_size)
d1 = numpy.zeros(n_size)
d2 = numpy.zeros(n_size)
d3 = numpy.zeros(n_size)
d4 = numpy.zeros(n_size)
d5 = numpy.zeros(n_size)
d6 = numpy.zeros(n_size)
d7 = numpy.zeros(n_size)
v_div = numpy.zeros(n_size)
vel_mag = numpy.zeros(n_size)
v_b = numpy.zeros(n_size)
p_guess = numpy.ones(n_size)*0.5
p_new = numpy.zeros(n_size)

u_nodes = m1*n1*o1
v_nodes = m2*n2*o2
w_nodes = m3*n3*o3
offs = numpy.zeros(1,dtype='int')
div_offs = numpy.zeros(size,dtype='int')
new_div_offs = numpy.zeros(size,dtype='int')
u_vel = numpy.zeros(n_size)
v_vel = numpy.zeros(n_size)
w_vel = numpy.zeros(n_size)
u_prev = numpy.zeros(n_size)
v_prev = numpy.zeros(n_size)
w_prev = numpy.zeros(n_size)
grad_px = numpy.zeros(n_size)
grad_py = numpy.zeros(n_size)
grad_pz = numpy.zeros(n_size)
u = numpy.zeros(p_nodes)
v = numpy.zeros(p_nodes)
w = numpy.zeros(p_nodes)
vel_div = numpy.zeros(p_nodes)
buffer_arr = numpy.zeros(p_nodes)
pressure = numpy.ones(p_nodes)*0.5

if (rank == 1):                         # buffer in processor 1
    buffer_div = numpy.zeros(p_nodes)
    buffer_u = numpy.zeros(p_nodes)
    
if (rank == 2):                         # buffer in processor 2
    buffer_p = numpy.zeros(p_nodes)
    buffer_v = numpy.zeros(p_nodes)

if (rank == 3):                         # buffer in processor 3
    buffer_mag = numpy.zeros(p_nodes)
    buffer_w = numpy.zeros(p_nodes)

#fill the neighboring coefficients

def obtain_x_velocity(t_step):
    n = 0
    conv_x = 0.0
    conv_y = 0.0
    conv_z = 0.0
    diff_x = 0.0
    diff_y = 0.0
    diff_z = 0.0
    for m in range(rank*n_size,rank*n_size+n_size):
        i = m//(m1*n1)
        j = (m%(m1*n1))//m1
        k = m%m1
        if (m >= u_nodes):
            u_vel[n] = 0.0
        else:
            if (k == 0):
                if (i >= 11 and i <= 13 and j >= 11 and j <= 13):
                    u_vel[n] = inlet_vel[t_step]
                else:
                    u_vel[n] = 0.0
            elif (k == m1-1):
                conv_x = 0.0
                conv_y = 0.0
                conv_z = 0.0
                diff_x = (u[m] - u[m-1])
                diff_y = 0.0
                diff_z = 0.0
                u_vel[n] = u_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
            elif (j == 0):
                if (i == 0):
                    conv_x = 0.5*(u[m + 1]*u[m + 1] - u[m - 1]*u[m - 1])
                    conv_y = 0.0
                    conv_z = 0.0
                    diff_x = (u[m + 1] - 2.0*u[m] + u[m - 1])
                    diff_y = (u[m + m1] - u[m])
                    diff_z = (u[m + m1*n1] - u[m])
                    u_vel[n] = u_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                elif (i == o1-1):
                    conv_x = 0.5*(u[m + 1]*u[m + 1] - u[m - 1]*u[m - 1])
                    conv_y = 0.0
                    conv_z = 0.0
                    diff_x = (u[m + 1] - 2.0*u[m] + u[m - 1])
                    diff_y = (u[m + m1] - u[m])
                    diff_z = (-u[m] + u[m - m1*n1])
                    u_vel[n] = u_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                else:
                    conv_x = 0.5*(u[m + 1]*u[m + 1] - u[m - 1]*u[m - 1])
                    conv_y = 0.0
                    wt = ((w[i*m3*n3 + j*m3 + k-1 + m3*n3] + w[i*m3*n3 + j*m3 + k + m3*n3])/2.0)
                    wb = ((w[i*m3*n3 + j*m3 + k-1] + w[i*m3*n3 + j*m3 + k])/2.0)
                    conv_z = 0.5*(wt*u[m + m1*n1] - wb*u[m - m1*n1])
                    diff_x = (u[m + 1] - 2.0*u[m] + u[m - 1])
                    diff_y = (u[m + m1] - u[m])
                    diff_z = (u[m + m1*n1] - 2.0*u[m] + u[m - m1*n1])
                    u_vel[n] = u_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
            elif (j == n1-1):
                if (i == 0):
                    conv_x = 0.5*(u[m + 1]*u[m + 1] - u[m - 1]*u[m - 1])
                    conv_y = 0.0
                    conv_z = 0.0
                    diff_x = (u[m + 1] - 2.0*u[m] + u[m - 1])
                    diff_y = (-u[m] + u[m - m1])
                    diff_z = (u[m + m1*n1] - u[m])
                    u_vel[n] = u_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                elif (i == o1-1):
                    conv_x = 0.5*(u[m + 1]*u[m + 1] - u[m - 1]*u[m - 1])
                    conv_y = 0.0
                    conv_z = 0.0
                    diff_x = (u[m + 1] - 2.0*u[m] + u[m - 1])
                    diff_y = (-u[m] + u[m - m1])
                    diff_z = (-u[m] + u[m - m1*n1])
                    u_vel[n] = u_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                else:
                    conv_x = 0.5*(u[m + 1]*u[m + 1] - u[m - 1]*u[m - 1])
                    conv_y = 0.0
                    wt = ((w[i*m3*n3 + j*m3 + k-1 + m3*n3] + w[i*m3*n3 + j*m3 + k + m3*n3])/2.0)
                    wb = ((w[i*m3*n3 + j*m3 + k-1] + w[i*m3*n3 + j*m3 + k])/2.0)
                    conv_z = 0.5*(wt*u[m + m1*n1] - wb*u[m - m1*n1])
                    diff_x = (u[m + 1] - 2.0*u[m] + u[m - 1])
                    diff_y = (-u[m] + u[m - m1])
                    diff_z = (u[m + m1*n1] - 2.0*u[m] + u[m - m1*n1])
                    u_vel[n] = u_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
            elif (i == 0):
                conv_x = 0.5*(u[m + 1]*u[m + 1] - u[m - 1]*u[m - 1])
                vn = ((v[(i)*(m2*n2) + (j)*m2 + k-1 + m2] + v[(i)*(m2*n2) + (j)*m2 + k + m2])/2.0)
                vs = ((v[(i)*(m2*n2) + (j)*m2 + k-1] + v[(i)*(m2*n2) + (j)*m2 + k])/2.0)
                conv_y = 0.5*(vn*u[m + m1] - vs*u[m - m1])
                conv_z = 0.0
                diff_x = (u[m + 1] - 2.0*u[m] + u[m - 1])
                diff_y = (u[m + m1] - 2.0*u[m] + u[m - m1])
                diff_z = (u[m + m1*n1] - u[m])
                u_vel[n] = u_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
            elif (i == o1-1):
                conv_x = 0.5*(u[m + 1]*u[m + 1] - u[m - 1]*u[m - 1])
                vn = ((v[(i)*(m2*n2) + (j)*m2 + k-1 + m2] + v[(i)*(m2*n2) + (j)*m2 + k + m2])/2.0)
                vs = ((v[(i)*(m2*n2) + (j)*m2 + k-1] + v[(i)*(m2*n2) + (j)*m2 + k])/2.0)
                conv_y = 0.5*(vn*u[m + m1] - vs*u[m - m1])
                conv_z = 0.0
                diff_x = (u[m + 1] - 2.0*u[m] + u[m - 1])
                diff_y = (u[m + m1] - 2.0*u[m] + u[m - m1])
                diff_z = (-u[m] + u[m - m1*n1]) 
                u_vel[n] = u_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
            elif ( i != 0 and i != o1-1 and j != 0 and j != n1-1 and k != 0 and k != m1-1 ):
                conv_x = 0.5*(u[m + 1]*u[m + 1] - u[m - 1]*u[m - 1])
                vn = ((v[(i)*(m2*n2) + (j)*m2 + k-1 + m2] + v[(i)*(m2*n2) + (j)*m2 + k + m2])/2.0)
                vs = ((v[(i)*(m2*n2) + (j)*m2 + k-1] + v[(i)*(m2*n2) + (j)*m2 + k])/2.0)
                conv_y = 0.5*(vn*u[m + m1] - vs*u[m - m1])
                wt = ((w[i*m3*n3 + j*m3 + k-1 + m3*n3] + w[i*m3*n3 + j*m3 + k + m3*n3])/2.0)
                wb = ((w[i*m3*n3 + j*m3 + k-1] + w[i*m3*n3 + j*m3 + k])/2.0)
                conv_z = 0.5*(wt*u[m + m1*n1] - wb*u[m - m1*n1])
                diff_x = (u[m + 1] - 2.0*u[m] + u[m - 1])
                diff_y = (u[m + m1] - 2.0*u[m] + u[m - m1])
                diff_z = (u[m + m1*n1] - 2.0*u[m] + u[m - m1*n1])
                u_vel[n] = u_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                #print(n,i1,i2,i3,i4,i5,i6,i7,i8)
        n = n + 1

def obtain_y_velocity():
    n = 0
    conv_x = 0.0
    conv_y = 0.0
    conv_z = 0.0
    diff_x = 0.0
    diff_y = 0.0
    diff_z = 0.0
    for m in range(rank*n_size,rank*n_size+n_size):
        i = m//(m2*n2)
        j = (m%(m2*n2))//m2
        k = m%m2
        if (m >= v_nodes):
            v_vel[n] = 0.0
        else:
            if (j == 0):
                diff_y = v[m + m2] - v[m] 
                v_vel[n] = v_prev[n] + alpha_x*diff_y
            elif (j == n2-1):
                diff_y = v[m] - v[m - m2]
                v_vel[n] = v_prev[n] + alpha_x*diff_y
            elif (k == 0):
                if (i == 0):
                    conv_x = 0.0
                    conv_y = 0.5*(v[m + m2]*v[m + m2] - v[m - m2]*v[m - m2])
                    conv_z = 0.0
                    diff_x = (v[m + 1] - v[m] - 2.0*v[m] + 2.0*0.0)
                    diff_y = (v[m + m2] - 2.0*v[m] + v[m - m2])
                    diff_z = (v[m + m2*n2] - v[m])
                    v_vel[n] = v_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                elif (i == o2-1):
                    conv_x = 0.0
                    conv_y = 0.5*(v[m + m2]*v[m + m2] - v[m - m2]*v[m - m2])
                    conv_z = 0.0
                    diff_x = (v[m + 1] - v[m] - 2.0*v[m] + 2.0*0.0)
                    diff_y = (v[m + m2] - 2.0*v[m] + v[m - m2])
                    diff_z = (-v[m] + v[m - m2*n2])
                    v_vel[n] = v_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                else:
                    conv_x = 0.0
                    conv_y = 0.5*(v[m + m2]*v[m + m2] - v[m - m2]*v[m - m2])
                    wt = ((w[i*m3*n3 + (j-1)*m3 + k + m3*n3] + w[i*m3*n3 + j*m3 + k + m3*n3])/2.0)
                    wb = ((w[i*m3*n3 + (j-1)*m3 + k] + w[i*m3*n3 + j*m3 + k])/2.0)
                    conv_z = 0.5*(wt*v[m + m2*n2] - wb*v[m - m2*n2])
                    diff_x = (v[m + 1] - v[m] - 2.0*v[m] + 2.0*0.0)
                    diff_y = (v[m + m2] - 2.0*v[m] + v[m - m2])
                    diff_z = (v[m + m2*n2] - 2.0*v[m] + v[m - m2*n2])
                    v_vel[n] = v_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
            elif (k == m2-1):
                if (i == 0):
                    conv_x = 0.0
                    conv_y = 0.5*(v[m + m2]*v[m + m2] - v[m - m2]*v[m - m2])
                    conv_z = 0.0
                    diff_x = (-v[m] + v[m - 1])
                    diff_y = (v[m + m2] - 2.0*v[m] + v[m - m2])
                    diff_z = (v[m + m2*n2] - v[m])
                    v_vel[n] = v_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                elif (i == o2-1):
                    conv_x = 0.0
                    conv_y = 0.5*(v[m + m2]*v[m + m2] - v[m - m2]*v[m - m2])
                    conv_z = 0.0
                    diff_x = (-v[m] + v[m - 1])
                    diff_y = (v[m + m2] - 2.0*v[m] + v[m - m2])
                    diff_z = (-v[m] + v[m - m2*n2])
                    v_vel[n] = v_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                else:
                    conv_x = 0.0
                    conv_y = 0.5*(v[m + m2]*v[m + m2] - v[m - m2]*v[m - m2])
                    wt = ((w[i*m3*n3 + (j-1)*m3 + k + m3*n3] + w[i*m3*n3 + j*m3 + k + m3*n3])/2.0)
                    wb = ((w[i*m3*n3 + (j-1)*m3 + k] + w[i*m3*n3 + j*m3 + k])/2.0)
                    conv_z = 0.5*(wt*v[m + m2*n2] - wb*v[m - m2*n2])
                    diff_x = (-v[m] + v[m - 1])
                    diff_y = (v[m + m2] - 2.0*v[m] + v[m - m2])
                    diff_z = (v[m + m2*n2] - 2.0*v[m] + v[m - m2*n2])
                    v_vel[n] = v_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
            elif (i == 0):
                ue = ((u[i*m1*n1 + (j-1)*m1 + k+1] + u[i*m1*n1 + j*m1 + k+1])/2.0)
                uw = ((u[i*m1*n1 + (j-1)*m1 + k] + u[i*m1*n1 + j*m1 + k])/2.0)
                conv_x = 0.5*(ue*v[m + 1] - uw*v[m - 1])
                conv_y = 0.5*(v[m + m2]*v[m + m2] - v[m - m2]*v[m - m2])
                conv_z = 0.0
                diff_x = (v[m + 1] - 2.0*v[m] + v[m - 1])
                diff_y = (v[m + m2] - 2.0*v[m] + v[m - m2])
                diff_z = (v[m + m2*n2] - v[m])
                v_vel[n] = v_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
            elif (i == o2-1):
                ue = ((u[i*m1*n1 + (j-1)*m1 + k+1] + u[i*m1*n1 + j*m1 + k+1])/2.0)
                uw = ((u[i*m1*n1 + (j-1)*m1 + k] + u[i*m1*n1 + j*m1 + k])/2.0)
                conv_x = 0.5*(ue*v[m + 1] - uw*v[m - 1])
                conv_y = 0.5*(v[m + m2]*v[m + m2] - v[m - m2]*v[m - m2])
                conv_z = 0.0
                diff_x = (v[m + 1] - 2.0*v[m] + v[m - 1])
                diff_y = (v[m + m2] - 2.0*v[m] + v[m - m2])
                diff_z = (-v[m] + v[m - m2*n2])
                v_vel[n] = v_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
            elif ( i != 0 and i != o2-1 and j != 0 and j != n2-1 and k != 0 and k != m2-1 ):
                ue = ((u[i*m1*n1 + (j-1)*m1 + k+1] + u[i*m1*n1 + j*m1 + k+1])/2.0)
                uw = ((u[i*m1*n1 + (j-1)*m1 + k] + u[i*m1*n1 + j*m1 + k])/2.0)
                conv_x = 0.5*(ue*v[m + 1] - uw*v[m - 1])
                conv_y = 0.5*(v[m + m2]*v[m + m2] - v[m - m2]*v[m - m2])
                wt = ((w[i*m3*n3 + (j-1)*m3 + k + m3*n3] + w[i*m3*n3 + j*m3 + k + m3*n3])/2.0)
                wb = ((w[i*m3*n3 + (j-1)*m3 + k] + w[i*m3*n3 + j*m3 + k])/2.0)
                conv_z = 0.5*(wt*v[m + m2*n2] - wb*v[m - m2*n2])
                diff_x = (v[m + 1] - 2.0*v[m] + v[m - 1])
                diff_y = (v[m + m2] - 2.0*v[m] + v[m - m2])
                diff_z = (v[m + m2*n2] - 2.0*v[m] + v[m - m2*n2])
                v_vel[n] = v_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                #print(n,i1,i2,i3,i4,i5,i6,i7,i8)
        n = n + 1

def obtain_z_velocity():
    n = 0
    conv_x = 0.0
    conv_y = 0.0
    conv_z = 0.0
    diff_x = 0.0
    diff_y = 0.0
    diff_z = 0.0
    for m in range(rank*n_size,rank*n_size+n_size):
        i = m//(m3*n3)
        j = (m%(m3*n3))//m3
        k = m%m3
        if(m >= w_nodes):
            w_vel[n] = 0.0
        else:
            if (i == 0):
                diff_z = w[m + m3*n3] - w[m]
                w_vel[n] = w_prev[n] + alpha_x*diff_z
            elif (i == o3-1):
                diff_z = w[m] - w[m - m3*n3]
                w_vel[n] = w_prev[n] + alpha_x*diff_z
            elif (j == 0):
                if (k == 0):
                    conv_x = 0.0
                    conv_y = 0.0
                    conv_z = 0.5*(w[m + m3*n3]*w[m + m3*n3] - w[m - m3*n3]*w[m - m3*n3])
                    diff_x = (w[m + 1] - w[m] - 2.0*w[m] + 2.0*0.0)
                    diff_y = (w[m + m3] - w[m])
                    diff_z = (w[m + m3*n3] - 2.0*w[m] + w[m - m3*n3])
                    w_vel[n] = w_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                elif (k == m3-1):
                    conv_x = 0.0
                    conv_y = 0.0
                    conv_z = 0.5*(w[m + m3*n3]*w[m + m3*n3] - w[m - m3*n3]*w[m - m3*n3])
                    diff_x = (-w[m] + w[m - 1])
                    diff_y = (w[m + m3] - w[m])
                    diff_z = (w[m + m3*n3] - 2.0*w[m] + w[m - m3*n3])
                    w_vel[n] = w_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                else:
                    ue = ((u[(i-1)*m1*n1 + j*m1 + k+1] + u[i*m1*n1 + j*m1 + k+1])/2.0)
                    uw = ((u[(i-1)*m1*n1 + j*m1 + k] + u[i*m1*n1 + j*m1 + k])/2.0)
                    conv_x = 0.5*(ue*w[m + 1] - uw*w[m - 1])
                    conv_y = 0.0
                    conv_z = 0.5*(w[m + m3*n3]*w[m + m3*n3] - w[m - m3*n3]*w[m - m3*n3])
                    diff_x = (w[m + 1] - 2.0*w[m] + w[m - 1]) 
                    diff_y = (w[m + m3] - w[m])
                    diff_z = (w[m + m3*n3] - 2.0*w[m] + w[m - m3*n3])
                    w_vel[n] = w_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
            elif (j == n3-1):
                if (k == 0):
                    conv_x = 0.0
                    conv_y = 0.0
                    conv_z = 0.5*(w[m + m3*n3]*w[m + m3*n3] - w[m - m3*n3]*w[m - m3*n3])
                    diff_x = (w[m + 1] - w[m] - 2.0*w[m] + 2.0*0.0)
                    diff_y = (-w[m] + w[m - m3])
                    diff_z = (w[m + m3*n3] - 2.0*w[m] + w[m - m3*n3])
                    w_vel[n] = w_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                elif (k == m3-1):
                    conv_x = 0.0
                    conv_y = 0.0
                    conv_z = 0.5*(w[m + m3*n3]*w[m + m3*n3] - w[m - m3*n3]*w[m - m3*n3])
                    diff_x = (-w[m] + w[m - 1])
                    diff_y = (-w[m] + w[m - m3])
                    diff_z = (w[m + m3*n3] - 2.0*w[m] + w[m - m3*n3])
                    w_vel[n] = w_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                else:
                    ue = ((u[(i-1)*m1*n1 + j*m1 + k+1] + u[i*m1*n1 + j*m1 + k+1])/2.0)
                    uw = ((u[(i-1)*m1*n1 + j*m1 + k] + u[i*m1*n1 + j*m1 + k])/2.0)
                    conv_x = 0.5*(ue*w[m + 1] - uw*w[m - 1])
                    conv_y = 0.0
                    conv_z = 0.5*(w[m + m3*n3]*w[m + m3*n3] - w[m - m3*n3]*w[m - m3*n3])
                    diff_x = (w[m + 1] - 2.0*w[m] + w[m - 1]) 
                    diff_y = (-w[m] + w[m - m3])
                    diff_z = (w[m + m3*n3] - 2.0*w[m] + w[m - m3*n3])
                    w_vel[n] = w_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
            elif (k == 0):
                conv_x = 0.0
                vn = ((v[(i)*(m2*n2) + (j)*m2 + k + m2] + v[(i-1)*(m2*n2) + (j)*m2 + k + m2])/2.0)
                vs = ((v[(i)*(m2*n2) + (j)*m2 + k] + v[(i-1)*(m2*n2) + (j)*m2 + k])/2.0)
                conv_y = 0.5*(vn*w[m + m3] - vs*w[m - m3])
                conv_z = 0.5*(w[m + m3*n3]*w[m + m3*n3] - w[m - m3*n3]*w[m - m3*n3])
                diff_x = (w[m + 1] - w[m] - 2.0*w[m] + 2.0*0.0)
                diff_y = (w[m + m3] - 2.0*w[m] + w[m - m3])
                diff_z = (w[m + m3*n3] - 2.0*w[m] + w[m - m3*n3])
                w_vel[n] = w_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
            elif (k == m3-1):
                conv_x = 0.0
                vn = ((v[(i)*(m2*n2) + (j)*m2 + k + m2] + v[(i-1)*(m2*n2) + (j)*m2 + k + m2])/2.0)
                vs = ((v[(i)*(m2*n2) + (j)*m2 + k] + v[(i-1)*(m2*n2) + (j)*m2 + k])/2.0)
                conv_y = 0.5*(vn*w[m + m3] - vs*w[m - m3])
                conv_z = 0.5*(w[m + m3*n3]*w[m + m3*n3] - w[m - m3*n3]*w[m - m3*n3])
                diff_x = (-w[m] + w[m - 1])
                diff_y = (w[m + m3] - 2.0*w[m] + w[m - m3])
                diff_z = (w[m + m3*n3] - 2.0*w[m] + w[m - m3*n3])
                w_vel[n] = w_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
            elif ( i != 0 and i != o3-1 and j != 0 and j != n3-1 and k != 0 and k != m3-1 ):
                ue = ((u[(i-1)*m1*n1 + j*m1 + k+1] + u[i*m1*n1 + j*m1 + k+1])/2.0)
                uw = ((u[(i-1)*m1*n1 + j*m1 + k] + u[i*m1*n1 + j*m1 + k])/2.0)
                conv_x = 0.5*(ue*w[m + 1] - uw*w[m - 1])
                vn = ((v[(i)*(m2*n2) + (j)*m2 + k + m2] + v[(i-1)*(m2*n2) + (j)*m2 + k + m2])/2.0)
                vs = ((v[(i)*(m2*n2) + (j)*m2 + k] + v[(i-1)*(m2*n2) + (j)*m2 + k])/2.0)
                conv_y = 0.5*(vn*w[m + m3] - vs*w[m - m3])
                conv_z = 0.5*(w[m + m3*n3]*w[m + m3*n3] - w[m - m3*n3]*w[m - m3*n3])
                diff_x = (w[m + 1] - 2.0*w[m] + w[m - 1])
                diff_y = (w[m + m3] - 2.0*w[m] + w[m - m3])
                diff_z = (w[m + m3*n3] - 2.0*w[m] + w[m - m3*n3])
                w_vel[n] = w_prev[n] - beta_x*(conv_x + conv_y + conv_z) + alpha_x*(diff_x + diff_y + diff_z)
                #print(n,i1,i2,i3,i4,i5)
        n = n + 1

# obtain the pressure matrix

def obtain_diagonals():
    n = 0
    for m in range(rank*n_size,rank*n_size+n_size):
        i = m//(M*(N+1))
        j = (m%(M*(N+1)))//M
        k = m%M
        if (i == 0 or i == O or j == 0 or j == N or k == M-1):
            d1[n] = 1.0
        elif (k == 0):
            d1[n] = 5.0
            d2[n] = -1.0
            d3[n] = -1.0
            d4[n] = -1.0
            d5[n] = -1.0
            d6[n] = -1.0
            d7[n] = -1.0
        else:
            d1[n] = 6.0
            d2[n] = -1.0
            d3[n] = -1.0
            d4[n] = -1.0
            d5[n] = -1.0
            d6[n] = -1.0
            d7[n] = -1.0
        n = n + 1

def obtain_Dinv():
    for i in range(0,n_size):
        d_cen[i] = 1.0/d1[i]
        d2[i] = d_cen[i]*d2[i]
        d3[i] = d_cen[i]*d3[i]
        d4[i] = d_cen[i]*d4[i]
        d5[i] = d_cen[i]*d5[i]
        d6[i] = d_cen[i]*d6[i]
        d7[i] = d_cen[i]*d7[i]

# find the divergence of velocity

def find_div_offs():
    ctr = 0
    for m in range(rank*n_size,rank*n_size+n_size):
        i = m//((M)*(N+1))
        j = (m%((M)*(N+1)))//(M)
        k = m%(M)
        if (i != 0 and i != O and j != 0 and j != N and k != M-1):
            ctr = ctr + 1
    offs[0] = ctr

def obtain_offs():
    new_div_offs[0] = div_offs[0]
    for i in range(1,size):
        new_div_offs[i] = new_div_offs[i-1] + div_offs[i]

def v_divergence():
    n = 0
    div = numpy.zeros(n_size)
    for m in range(rank*n_size,rank*n_size+n_size):
        i = m//((M-1)*(N-1))
        j = (m%((M-1)*(N-1)))//(M-1)
        k = m%(M-1)
        i1 = i*m1*n1 + j*m1 + k
        i2 = i*m1*n1 + j*m1 + k+1
        i3 = i*m2*n2 + j*m2 + k
        i4 = i*m2*n2 + j*m2 + k + m2
        i5 = i*m3*n3 + j*m3 + k
        i6 = i*m3*n3 + j*m3 + k + m3*n3
        if (m >= ((M-1)*(N-1)*(O-1))):
            div[n] = 0.0
        else:
            div[n] = u[i2] - u[i1] + v[i4] - v[i3] + w[i6] - w[i5]
            vel_mag[n] = math.sqrt(((u[i2]+u[i1])*(u[i2]+u[i1]))/4.0 + ((v[i4]+v[i3])*(v[i4]+v[i3]))/4.0 + ((w[i6]+w[i5])*(w[i6]+w[i5]))/4.0)
        n = n + 1
    return div

def vector_B():
    n = 0
    new_b = numpy.zeros(n_size)
    if (rank == 0):
        p = 0
    else:
        p = new_div_offs[rank-1] 
    for m in range(rank*n_size,rank*n_size+n_size):
        i = m//((M)*(N+1))
        j = (m%((M)*(N+1)))//(M)
        k = m%(M)
        if (i != 0 and i != O and j != 0 and j != N and k != M-1):
            if (p >= (M-1)*(N-1)*(O-1)):
                new_b[n] = 0.0
            else:
                new_b[n] = vel_div[p]
            p = p + 1
        n = n + 1
    return new_b

# find the pressure gradients

def pressure_gradient_x():
    n = 0
    for m in range(rank*n_size,rank*n_size+n_size):
        i = m//((M)*(N-1))
        j = (m%((M)*(N-1)))//(M)
        k = m%(M)
        if ( k != 0 ):
            if (m >= M*(N-1)*(O-1)):
                grad_px[n] = 0.0
            else:
                grad_px[n] = pressure[(i+1)*(N+1)*M + (j+1)*M + k] - pressure[(i+1)*(N+1)*M + (j+1)*M + k-1]
        n = n + 1

def pressure_gradient_y():
    n = 0
    for m in range(rank*n_size,rank*n_size+n_size):
        i = m//((M-1)*(N))
        j = (m%((M-1)*(N)))//(M-1)
        k = m%(M-1)
        if (m >= (M-1)*N*(O-1)):
            grad_py[n] = 0.0
        else:
            grad_py[n] = pressure[(i+1)*(N+1)*M + (j+1)*M + k] - pressure[(i+1)*(N+1)*M + j*M + k]
        n = n + 1

def pressure_gradient_z():
    n = 0
    for m in range(rank*n_size,rank*n_size+n_size):
        i = m//((M-1)*(N-1))
        j = (m%((M-1)*(N-1)))//(M-1)
        k = m%(M-1)
        if (m >= (M-1)*(N-1)*O):
            grad_pz[n] = 0.0
        else:
            grad_pz[n] = pressure[(i+1)*(N+1)*M + (j+1)*M + k] - pressure[i*(N+1)*M + (j+1)*M + k]
        n = n + 1

# in-built matrix solver (Jacobi iterative method)

def obtain_X():
	return_array = numpy.zeros(n_size)
	for i in range(0,n_size):
		if ((rank*n_size + i + 1) >= p_nodes):
			idx1 = 0.0
		else:
			idx1 = pressure[rank*n_size + i + 1]
		if ((rank*n_size + i + M) >= p_nodes):
			idx2 = 0.0
		else:
			idx2 = pressure[rank*n_size + i + M]
		if ((rank*n_size + i + (M*(N+1))) >= p_nodes):
			idx3 = 0.0
		else:
			idx3 = pressure[rank*n_size + i + (M*(N+1))]
		if ((rank*n_size + i - 1) < 0):
			idx4 = 0.0
		else:
			idx4 = pressure[rank*n_size + i - 1]
		if ((rank*n_size + i - M) < 0):
			idx5 = 0.0
		else:
			idx5 = pressure[rank*n_size + i - M]
		if ((rank*n_size + i - (M*(N+1))) < 0):
			idx6 = 0.0
		else:
			idx6 = pressure[rank*n_size + i - (M*(N+1))]
		return_array[i] = idx1*d2[i] + idx2*d4[i] + idx3*d6[i] + idx4*d3[i] + idx5*d5[i] + idx6*d7[i]
	return return_array

# plotting the graph

def plot_graph(arg,v_m):
	v_mag = numpy.zeros((n3,m3))
	n = index*(n3*m3)
	for i in range(0,n3):
	    for j in range(0,m3):
	        v_mag[i,j] = v_m[n]
	        n = n + 1
	x = numpy.linspace(delta_x/2.0,length-delta_x/2.0,m3)
	y = numpy.linspace(delta_x/2.0,height-delta_x/2.0,n3)
	X,Y = numpy.meshgrid(x,y)
	fig,ax = plt.subplots(1,1)
	cp = ax.contourf(X,Y,v_mag)
	fig.colorbar(cp)
	ax.set_title('velocity magnitude contour plot')
	ax.set_xlabel('distance along x ')
	char = 'vel_mag'+str(arg)+'.jpg'
	plt.savefig(char)

# set up the simulation

ctr = 0
index = 12
net_vel_div = 0.0
err1 = numpy.zeros(n_size)
err2 = numpy.zeros(n_size)

find_div_offs()
gather_offs = comm.gather(offs,root=0)
if (rank == 0):
    div_offs = numpy.concatenate(gather_offs)
    #div_offs = comm.bcast(div_offs,root=0)    # changed 26 Dec 2026: rank 0 called this bcast twice, the other ranks once, so all later bcasts were out of step

div_offs = comm.bcast(div_offs,root=0)
obtain_offs()
obtain_diagonals()
obtain_Dinv()
#print(rank,offs,div_offs,new_div_offs)
print()

# carry out the simulation

for i in range(1,3000):
    obtain_x_velocity(i)
    buffer_u = comm.gather(u_vel,root=1)
    if (rank == 1):
        t1 = time.time()
        u = numpy.concatenate(buffer_u)
    u = comm.bcast(u,root=1)
    obtain_y_velocity()
    buffer_v = comm.gather(v_vel,root=2)
    if (rank == 2):
        v = numpy.concatenate(buffer_v)
    v = comm.bcast(v,root=2)
    obtain_z_velocity()
    buffer_w = comm.gather(w_vel,root=3)
    if (rank == 3):
        w = numpy.concatenate(buffer_w)
    w = comm.bcast(w,root=3)
    #'''    # changed 26 Dec 2026: the pressure solve and the projection below were switched off by these quotes
    v_div = v_divergence()
    buffer_div = comm.gather(v_div,root=1)
    if (rank == 1):
        vel_div = numpy.concatenate(buffer_div)
    vel_div = comm.bcast(vel_div,root=1)
    v_b = vector_B()
    local_norm_sq = numpy.sum(v_b**2)
    global_norm_sq = comm.allreduce(local_norm_sq, op=MPI.SUM)
    global_norm = numpy.sqrt(global_norm_sq)
    if (rank == 1):
        print()
        print('time step',i,'initial net velocity divergence',global_norm)
    d1 = d_cen*v_b
    ctr = 0
    global_err = 100.0
    while(global_err > 1.0e-12):
        ctr = ctr + 1
        p_new = p_guess
        return_arr = obtain_X()
        p_guess = d1 - return_arr
        err1 = (p_new-p_guess)
        local_norm_err = numpy.sum(err1**2)
        global_norm_err = comm.allreduce(local_norm_err,op=MPI.SUM)
        global_err = numpy.sqrt(global_norm_err)
        buffer_p = comm.gather(p_guess,root=2)
        if (rank == 2):
            pressure = numpy.concatenate(buffer_p)
            #print('time step',i,'and iteration',ctr,'with net error',global_err)
        pressure = comm.bcast(pressure,root=2)
    pressure_gradient_x()
    pressure_gradient_y()
    pressure_gradient_z()
    u_vel = u_vel + grad_px
    v_vel = v_vel + grad_py
    w_vel = w_vel + grad_pz
    buffer_u = comm.gather(u_vel,root=1)
    if (rank == 1):
        u = numpy.concatenate(buffer_u)
    u = comm.bcast(u,root=1)
    buffer_v = comm.gather(v_vel,root=2)
    if (rank == 2):
        v = numpy.concatenate(buffer_v)
    v = comm.bcast(v,root=2)
    buffer_w = comm.gather(w_vel,root=3)
    if (rank == 3):
        w = numpy.concatenate(buffer_w)
    w = comm.bcast(w,root=3)
    #'''    # changed 26 Dec 2026: end of the block that was switched off
    v_div = v_divergence()
    local_norm_sq = numpy.sum(v_div**2)
    global_norm_sq = comm.allreduce(local_norm_sq, op=MPI.SUM)
    global_norm = numpy.sqrt(global_norm_sq)
    if (rank == 1):
        t2 = time.time()
        print('net velocity divergence after projection',global_norm)
        print(numpy.linalg.norm(u),numpy.linalg.norm(v),numpy.linalg.norm(w))
        print('time taken to complete time step',i,'is',(t2-t1)/60.0)
        print()
    if (i%25 == 0):
        buffer_mag = comm.gather(vel_mag,root=3)
        if (rank == 3):
            buffer_arr = numpy.concatenate(buffer_mag)
            plot_graph(i,buffer_arr)
    u_prev = u_vel
    v_prev = v_vel
    w_prev = w_vel


#print('\n')

