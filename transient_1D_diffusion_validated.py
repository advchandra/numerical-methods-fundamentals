import numpy
import scipy
import math 

k = 1.0
L = 1.0
N = 50
T1 = 1.0
T_init = 0.1
delta_x = L/N
delta_t = delta_x/100
coeff_x = (k*delta_t)/(delta_x**2)

# matrix arrays
T = numpy.array(N)
Ap = numpy.zeros(N)
Ae = numpy.zeros(N)
Aw = numpy.zeros(N)
B = numpy.zeros(N)

# fill the arrays
for i in range(0,N):
	Ap[i] = Ap[i] = Ap[i] + 1.0
	if(i == 0):
		Ap[i] = Ap[i] + 3.0*coeff_x
		Aw[i] = -1.0*coeff_x
		Ae[i] = -1.0*coeff_x
		B[i] = 2.0*coeff_x*T1
	elif(i == N-1):
		Ap[i] = Ap[i] + 3.0*coeff_x
		Aw[i] = 0.0
		Ae[i] = 0.0
		B[i] = 2.0*coeff_x*T1
	else:
		Ap[i] = Ap[i] + 2.0*coeff_x
		Aw[i] = -1.0*coeff_x
		Ae[i] = -1.0*coeff_x

A = scipy.sparse.dia_matrix((N,N))
A.setdiag(Ap,k=0)
A.setdiag(Aw,k=-1)
A.setdiag(Ae,k=1)

# find the analytical solution for a given time


def calc_ana_sol(t_value):
	r_x = numpy.linspace(delta_x/2,L-delta_x/2,N)
	r = numpy.ones(N)
	t_ana = numpy.zeros(N)
	coeff_a = (T1-T_init)*(4/math.pi)
	#coeff_a = 4/math.pi
	summation = 0.0
	for n in range(0,75):
		m = (2.0*n) + 1
		part1 = (m*m*math.pi*math.pi*k*t_value)/(L*L)
		part2 = (1/m)*math.exp(-1.0*part1)
		part3 = numpy.sin((m*math.pi*r_x)/(L))
		part4 = part2*part3
		summation = summation+part4
	t_ana = T1 - coeff_a*summation
	return t_ana

# iterate in time to find steady state solution

formatted_array = numpy.zeros(N)
T_prod = numpy.zeros(N)
T_prev = numpy.ones(N) * T_init
T_sol = numpy.zeros(N)
t_new = numpy.zeros(N)
error = 10000.0
time_step = 0

while(error>1e-9):
	T_prod = T_prev + B
	T_sol = scipy.sparse.linalg.spsolve(A,T_prod)
	formatted_array = T_sol - T_prev
	error = numpy.linalg.norm(formatted_array,2)
	#print ('Completed time-step',time_step,'with error = ',error,'\n')
	if (time_step % 500 == 0):
		t_new = calc_ana_sol(delta_t*time_step)
		print('\n')
		print('Analytical solution at time t = ',time_step*delta_t,'s:')
		print(t_new)
		print('\n')
		print('Numerical solution obtained:')
		print(T_sol,'\n')
		print("Answers are identical - True/Flase: ",numpy.allclose(T_sol,t_new))
		print('magnitude of error between the two results = ',numpy.linalg.norm(t_new-T_sol),'\n')
	T_prev = T_sol
	time_step = time_step + 1

print('time step value = ',delta_t)
print('number of time steps =',time_step+1)
print('numerical solution \n',T_sol,'\n')
'''
print('\n')
print('numerical solution \n',T_sol,'\n')
x = numpy.linspace(delta_x/2,L-delta_x/2,N)
T = T1 #+ (((T2-T1)*x)/L)
print('analytical solution \n',T,'\n')
print("Answers are identical - True/Flase: ",numpy.allclose(T_sol,T))
'''
