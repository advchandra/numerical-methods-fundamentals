import numpy
import scipy
import math
import sys
import matplotlib.pyplot as plt
numpy.set_printoptions(threshold=sys.maxsize)

length = 0.25
height = 0.25
width = 0.25
M = 26
N = 26
O = 26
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
viscosity = 0.01
density = 1.0
delta_t = 0.001
k_viscosity = viscosity/density
F = (delta_t)/(delta_x)
coeff = (k_viscosity*delta_t)/(delta_x*delta_x)

# matrix arrays

u = numpy.zeros(p_nodes)
u_source = numpy.zeros(p_nodes)
u_prev = numpy.zeros(p_nodes)
grad_px = numpy.zeros(p_nodes)

v = numpy.zeros(p_nodes)
v_source = numpy.zeros(p_nodes)
v_prev = numpy.zeros(p_nodes)
grad_py = numpy.zeros(p_nodes)

w = numpy.zeros(p_nodes)
w_source = numpy.zeros(p_nodes)
w_prev = numpy.zeros(p_nodes)
grad_pz = numpy.zeros(p_nodes)

Ap = numpy.ones(p_nodes)
Ae = numpy.zeros(p_nodes)
Aw = numpy.zeros(p_nodes)
An = numpy.zeros(p_nodes)
As = numpy.zeros(p_nodes)
At = numpy.zeros(p_nodes)
Ab = numpy.zeros(p_nodes)

A = scipy.sparse.dia_matrix((p_nodes,p_nodes))
B = scipy.sparse.dia_matrix((p_nodes,p_nodes))
C = scipy.sparse.dia_matrix((p_nodes,p_nodes))

# fill the arrays

def fill_coefficients_x():
    n = 0
    for i in range(0,o1):
        for j in range(0,n1):
            for k in range(0,m1):
                if(k == 0):
                    Ap[n] = 2.0
                    u_source[n] = 0.0
                elif(k == m1-1):
                    Ap[n] = 2.0
                    u_source[n] = 0.0
                elif (j == 0):
                    Ap[n] = 1.0 + 3.0*coeff
                    An[n] = - coeff
                    u_source[n] = 2.0*coeff*0.0
                elif (j == n1-1):
                    Ap[n] = 1.0 + 3.0*coeff
                    As[n] = - coeff
                    u_source[n] = 2.0*coeff*1.0
                elif (i == 0):
                    Ap[n] = 1.0 + 3.0*coeff
                    At[n] = - coeff
                    u_source[n] = 2.0*coeff*0.0
                elif (i == o1-1):
                    Ap[n] = 1.0 + 3.0*coeff
                    Ab[n] = - coeff
                    u_source[n] = 2.0*coeff*0.0
                else:
                    Ap[n] = 1.0 + 6.0*coeff + F + F + F
                    Ae[n] = - coeff
                    Aw[n] = - coeff - F
                    An[n] = - coeff
                    As[n] = - coeff - F
                    At[n] = - coeff
                    Ab[n] = - coeff - F
                    u_source[n] = 0.0
                n = n + 1

def fill_coefficients_y():
    n = 0
    for i in range(0,o2):
        for j in range(0,n2):
            for k in range(0,m2):
                if(j == 0):
                    Ap[n] = 2.0
                    v_source[n] = 0.0
                elif(j == n2-1):
                    Ap[n] = 2.0
                    v_source[n] = 0.0
                elif (k == 0):
                    Ap[n] = 1.0 + 3.0*coeff
                    Ae[n] = - coeff
                    v_source[n] = 2.0*coeff*0.0
                elif (k == m2-1):
                    Ap[n] = 1.0 + 3.0*coeff
                    Aw[n] = - coeff
                    v_source[n] = 2.0*coeff*1.0
                elif (i == 0):
                    Ap[n] = 1.0 + 3.0*coeff
                    At[n] = - coeff
                    v_source[n] = 2.0*coeff*0.0
                elif (i == o2-1):
                    Ap[n] = 1.0 + 3.0*coeff
                    Ab[n] = - coeff
                    v_source[n] = 2.0*coeff*0.0
                else:
                    Ap[n] = 1.0 + 6.0*coeff + F + F + F
                    Ae[n] = - coeff
                    Aw[n] = - coeff - F
                    An[n] = - coeff
                    As[n] = - coeff - F
                    At[n] = - coeff
                    Ab[n] = - coeff - F
                    v_source[n] = 0.0
                n = n + 1

def fill_coefficients_z():
    n = 0
    for i in range(0,o3):
        for j in range(0,n3):
            for k in range(0,m3):
                if(i == 0):
                    Ap[n] = 2.0
                    w_source[n] = 0.0
                elif(i == o3-1):
                    Ap[n] = 2.0
                    w_source[n] = 0.0
                elif (k == 0):
                    Ap[n] = 1.0 + 3.0*coeff
                    Ae[n] = - coeff
                    w_source[n] = 2.0*coeff*0.0
                elif (k == m3-1):
                    Ap[n] = 1.0 + 3.0*coeff
                    Aw[n] = - coeff
                    w_source[n] = 2.0*coeff*1.0
                elif (j == 0):
                    Ap[n] = 1.0 + 3.0*coeff
                    An[n] = - coeff
                    w_source[n] = 2.0*coeff*0.0
                elif (j == n3-1):
                    Ap[n] = 1.0 + 3.0*coeff
                    As[n] = - coeff
                    w_source[n] = 2.0*coeff*0.0
                else:
                    Ap[n] = 1.0 + 6.0*coeff + F + F + F
                    Ae[n] = - coeff
                    Aw[n] = - coeff - F
                    An[n] = - coeff
                    As[n] = - coeff - F
                    At[n] = - coeff
                    Ab[n] = - coeff - F
                    w_source[n] = 0.0
                n = n + 1

# set arrays to zero

def clear_arrays():
    for i in range(0,p_nodes):
        Ap[i] = 1.0
        Ae[i] = 0.0
        Aw[i] = 0.0
        An[i] = 0.0
        As[i] = 0.0
        At[i] = 0.0
        Ab[i] = 0.0

# in-built matrix solver (Jacobi iterative method)

def obtain_Dmatrix():
    for i in range(0,p_nodes):
        App[i] = 1.0/Ap[i]
        Ae[i] = App[i]*Ae[i]
        Aw[i] = App[i]*Aw[i]
        An[i] = App[i]*An[i]
        As[i] = App[i]*As[i]
        At[i] = App[i]*At[i]
        Ab[i] = App[i]*Ab[i]

# obtain the [(D^-1).(L+U)].X^i vector

def column_dot(f_arr,xn,yn,zn):		                # f_arr refers to the guess vector
	return_array = numpy.zeros(p_nodes)
	for i in range(0,p_nodes):
		if ((i+xn) >= p_nodes):
			idx1 = 0.0
		else:
			idx1 = f_arr[i+xn]
		if ((i+yn) >= p_nodes):
			idx2 = 0.0
		else:
			idx2 = f_arr[i+yn]
		if ((i+(yn*zn)) >= p_nodes):
			idx3 = 0.0
		else:
			idx3 = f_arr[i+(yn*zn)]
		if ((i-xn)<0):
			idx4 = 0.0
		else:
			idx4 = f_arr[i-xn]
		if ((i-yn)<0):
			idx5 = 0.0
		else:
			idx5 = f_arr[i-yn]
		if ((i-(yn*zn))<0):
			idx6 = 0.0
		else:
			idx6 = f_arr[i-(yn*zn)]
		return_array[i] = idx1*Ae[i] + idx2*An[i] + idx3*At[i] + idx4*Aw[i] + idx5*As[i] + idx6*Ab[i]
	return return_array

# iterate to find the solution

def linalg_solver(f_arr,xn,yn,zn):
	err = 100.0
	iterations = 0
	Ap = App*vec_b
	return_array = numpy.zeros(p_nodes)
	while(err>1e-16):
		grid_array = column_dot(f_arr,xn,yn,zn)
		return_array = Ap - grid_array
		formatted_array = return_array - f_arr
		err = numpy.linalg.norm(formatted_array,2)
		f_arr = return_array
		iterations = iterations+1
		#print('error',err,'iterations',iterations)
	#print('\n')
	#print('Jacobi solver iterations = ',iterations)
	return return_array

# iterate in time to find steady state solution

App = numpy.zeros(p_nodes)
vec_b = numpy.zeros(p_nodes)

error = 10000.0
ctr = 0

for i in range(0,20):
    fill_coefficients_x()
    obtain_Dmatrix()
    vec_b = u_source+u_prev
    u = linalg_solver(u_prev,1,m1,n1)
    clear_arrays()
    fill_coefficients_y()
    obtain_Dmatrix()
    vec_b = v_source+v_prev
    v = linalg_solver(v_prev,1,m2,n2)
    clear_arrays()
    fill_coefficients_z()
    obtain_Dmatrix()
    vec_b = w_source+w_prev
    w = linalg_solver(w_prev,1,m3,n3)
    clear_arrays()
    print(i,numpy.linalg.norm(u-u_prev))
    u_prev = u
    v_prev = v
    w_prev = w

# print the results

index = 12

r_x = numpy.linspace(0.0,length,m1)
u_sol = numpy.zeros(m1)
u_sol = u[index*m1:(index+1)*m1]

r_y = numpy.linspace(0.0,height,n2)
v_sol = numpy.zeros(n2)
ctr = index
for i in range(0,n2):
    v_sol[i] = v[ctr]
    ctr = ctr + m2

r_z = numpy.linspace(0.0,width,o3)
w_sol = numpy.zeros(o3)
ctr = index
for i in range(0,o3):
    w_sol[i] = w[ctr]
    ctr = ctr + m3*n3

r = numpy.linspace(0.0,length,M)
peclet = density*width/viscosity
coeff1 = numpy.exp((peclet*r)/width)
coeff2 = numpy.exp(peclet)
vel_profile = v1 + (v2-v1)*((coeff1 - 1.0)/(coeff2 - 1.0))
err = w_sol - vel_profile
print('\n')
print('Peclet number : ',peclet,'\n')
#print('variance of error between the numerical result and the analytical result: ',numpy.var(err),'\n')
print(numpy.allclose(u_sol,v_sol))
print(numpy.allclose(u_sol,w_sol))
print(numpy.mean(u),numpy.mean(v),numpy.mean(w))

# plot the graphs

plt.plot(r,u_sol,'--o',label='Numerical u')
plt.plot(r,v_sol,'--x',label='Numerical v')
plt.plot(r,w_sol,'--d',label='Numerical w')
plt.xlabel("Distance")
plt.ylabel("Velocity")
plt.rcParams.update({'font.size': 22})
plt.legend(loc=2)
plt.show()

if (numpy.max(u) <= 1.0):
    #print(u)
    print('max u vel does not exceed 1.0')
    print(numpy.linalg.norm(u),numpy.linalg.norm(v),numpy.linalg.norm(w))

# plot the graphs

def plot_graphs(arg):
	u_vel = numpy.zeros((n1,m1))
	v_vel = numpy.zeros((n2,m2))
	w_vel = numpy.zeros((n3,m3))
	n = index*(n1*m1)
	for i in range(0,n1):
		for j in range(0,m1):
			u_vel[i,j] = u[n]
			n = n+1
	n = index*(n2*m2)
	for i in range(0,n2):
	    for j in range(0,m2):
	        v_vel[i,j] = v[n]
	        n = n + 1
	n = index*(n3*m3)
	for i in range(0,n3):
	    for j in range(0,m3):
	        w_vel[i,j] = w[n]
	        n = n + 1
	x = numpy.linspace(0.0,length,m1)
	y = numpy.linspace(delta_x/2.0,height-delta_x/2.0,n1)
	X,Y = numpy.meshgrid(x,y)
	fig1,ax = plt.subplots(1,1)
	cp1 = ax.contourf(X,Y,u_vel)
	fig1.colorbar(cp1)
	ax.set_title('x-velocity contour plot')
	ax.set_xlabel('distance along x ')
	char = 'u_vel'+str(arg)+'.jpg'
	plt.savefig(char)
	x = numpy.linspace(delta_x/2.0,length-delta_x/2.0,m2)
	y = numpy.linspace(0.0,height,n2)
	X,Y = numpy.meshgrid(x,y)
	fig2,ax = plt.subplots(1,1)
	cp2 = ax.contourf(X,Y,v_vel)
	fig2.colorbar(cp2)
	ax.set_title('y-velocity contour plot')
	ax.set_xlabel('distance along x ')
	char = 'v_vel'+str(arg)+'.jpg'
	plt.savefig(char)
	x = numpy.linspace(delta_x/2.0,length-delta_x/2.0,m3)
	y = numpy.linspace(delta_x/2.0,height-delta_x/2.0,n3)
	X,Y = numpy.meshgrid(x,y)
	fig3,ax = plt.subplots(1,1)
	cp3 = ax.contourf(X,Y,w_vel)
	fig3.colorbar(cp3)
	ax.set_title('z-velocity contour plot')
	ax.set_xlabel('distance along x ')
	char = 'w_vel'+str(arg)+'.jpg'
	plt.savefig(char)

plot_graphs(1)

