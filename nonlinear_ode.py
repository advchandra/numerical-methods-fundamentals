import numpy
import scipy
import matplotlib.pyplot as plt

# in this code we solve the system of equations using the Richardson iteration technique
#differential equation: du/dt = u(1-u) 
# changed 24 Dec 2026: the equation solved is du/dx + u^2 = 0 with u(0) = 1, exact solution u = 1/(1+x)
# (the linear test before it solves du/dx - u = 0, exact solution exp(x))

L = 1.0
N = 40
viscosity = 1.0
vo = 1.0
delta_x = L/N
coeff_x = viscosity/(2.0*delta_x)

# matrix arrays

T = numpy.array(N)
Ap = numpy.zeros(N)
Ae = numpy.zeros(N)
Aw = numpy.zeros(N)
B = numpy.zeros(N)

# fill the arrays

def fill_matrix(bc1,bc2):
	for i in range(0,N):
		if(i == 0):
			Ap[i] = coeff_x
			Aw[i] = 0.0
			Ae[i] = coeff_x
			B[i] = B[i] + 2.0*vo*coeff_x 
		elif(i == N-1):
			Ap[i] = coeff_x
			Aw[i] = -coeff_x
			Ae[i] = 0.0
			B[i] = B[i] 
		else:
			Ap[i] = 0.0
			Aw[i] = -coeff_x
			Ae[i] = coeff_x
			B[i] = B[i] 

# find the solution using the scipy solver

fill_matrix(1,1)
A = scipy.sparse.dia_matrix((N,N))
Aww = numpy.zeros(N)
#ux = scipy.sparse.coo_array(N)	# changed 24 Dec 2026: newer scipy does not accept a scalar here; ux is set by spsolve below
Aww = Aw[1:N]
A.setdiag(Ap,k=0)
A.setdiag(Aww,k=-1)
A.setdiag(Ae,k=1)

ux = scipy.sparse.linalg.spsolve(A,B)
print('continuity equation solution: \n',ux,'\n')
App = Ap - 1.0
A.setdiag(App,k=0)
ux = scipy.sparse.linalg.spsolve(A,B)
print('linear ode solution: \n',ux,'\n')
r_x = numpy.linspace(delta_x/2, L-delta_x/2, N)
ana = numpy.exp(r_x)
print('Analytical solution\n',ana,'\n')

omega = 0.001
App = Ap
A.setdiag(App,k=0)
guess = numpy.ones(N)*0.9
#vec = scipy.sparse.coo_array(N)	# changed 24 Dec 2026: newer scipy does not accept a scalar here; vec and source are set below
#source = scipy.sparse.coo_array(N)
AA = A.todense()
print('matrix A \n',AA)
print('vector B \n',B,'\n')

vec = scipy.sparse.dia_matrix.dot(A,guess)
source = B - guess*guess
print('source vector \n',source)
print('A.guess \n',vec)
ux = guess + omega*(source - vec)
print('guess + omega*(source - A.guess)\n',ux,'\n')
guess = ux

for i in range(0,20000):
	source = B - guess*guess
	vec = scipy.sparse.csr_matrix.dot(A,guess)
	ux = guess + omega*(source - vec)
	error = numpy.linalg.norm(ux-guess)
	print('updated solution \n',ux)
	print('error = ',error)
	guess = ux

# print the results

print('\n')
print('solution obtained after',i+1,'iterations \n',ux,'\n')
ana = 1.0/(1.0+r_x)
print('analytical solution \n',ana,'\n')
err = ana - ux
err1 = (err/ana)*100
err2 = numpy.abs(err1)
err3 = numpy.sum(err2)/N
err4 = numpy.var(err1)
print('Percentage of error between the numerical result and the analytical result as calculated using the mean of magnitude %error: ',err3,'\n')
print('Percentage of error between the numerical result and the analytical result as calculated using the variance of %error: ',err4,'\n')

# plotting the graphs

plt.plot(r_x,ux,'--o',label='Numerical')
plt.plot(r_x,ana,'--x',label='Analytical')
plt.xlabel("x")
plt.ylabel("u")
plt.rcParams.update({'font.size': 22})
plt.legend(loc=4)
plt.axis((0,1,0,1))
plt.show()


