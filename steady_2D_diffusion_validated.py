import numpy
import matplotlib.pyplot as plt
import scipy

# define variables
length = 1.0     
width = 1.5    
delta_t = 0.01
delta_x = 0.05
delta_y = 0.05
k = 0.1
T1 = 1.0
T2 = 2.0

# compute auxiliary variables
M = int(length / delta_x)
N = int(width / delta_y) 
nodes = M*N
print('M',M,'N',N)

# construct arrays
Ap = numpy.zeros([nodes,])
Ae = numpy.zeros([nodes,])
Aw = numpy.zeros([nodes,])
An = numpy.zeros([nodes,])
As = numpy.zeros([nodes,])
T_bc = numpy.zeros([nodes,])
T_new = numpy.zeros([nodes,])
coeff_x = k/delta_x**2
coeff_y = k/delta_y**2

#fill the neighboring coefficients

CV = 0
for i in range(0,N):		# rows
	for j in range(0,M):	# columns
		#Ap[CV] = Ap[CV]
		if j > 0 and j < M-1:		# the intermediate columns of the slab
			Ap[CV] = Ap[CV] + coeff_x*2
			Ae[CV] = Ae[CV] + coeff_x
			Aw[CV] = Aw[CV] + coeff_x
		if i > 0 and i < N-1:		# the intermediate rows of the slab
			Ap[CV] = Ap[CV] + coeff_y*2
			An[CV] = An[CV] + coeff_y
			As[CV] = As[CV] + coeff_y
		if j == 0:			# the first column
			Ap[CV] = Ap[CV] + coeff_x*3
			Ae[CV] = Ae[CV] + coeff_x
			Aw[CV] = 0.0
			T_bc[CV] = T_bc[CV] + 2.0*coeff_x*T1
		if j == M-1:			# the last column
			Ap[CV] = Ap[CV] + coeff_x*3
			Ae[CV] = 0.0
			Aw[CV] = Aw[CV] + coeff_x
			T_bc[CV] = T_bc[CV] + 2.0*coeff_x*T1
		if i == 0:			# the first row
			Ap[CV] = Ap[CV] + coeff_y*3
			An[CV] = An[CV] + coeff_y
			As[CV] = 0.0
			T_bc[CV] = T_bc[CV] + 2.0*coeff_y*T1
		if i == N-1:			# the last row
			Ap[CV] = Ap[CV] + coeff_y*3
			An[CV] = 0.0
			As[CV] = As[CV] + coeff_y
			T_bc[CV] = T_bc[CV] + 2.0*coeff_y*T2
		CV = CV + 1

# construct matrices
offset1 = 1
offset2 = M
A = scipy.sparse.dia_matrix((nodes,nodes))
Aee = numpy.zeros([nodes,])
Aww = numpy.zeros([nodes,])
Ann = numpy.zeros([nodes,])
Ass = numpy.zeros([nodes,])

def format_array(f_arr,a):
	return_array = numpy.zeros([nodes,])
	for i in range(0,nodes):
		if((i+a)<nodes):
			return_array[i] = -1.0*f_arr[i+a]
	return return_array

Aee = -1.0*Ae
Ann = -1.0*An
Aww = format_array(Aw,offset1)
Ass = format_array(As,offset2)

A.setdiag(Ap,k=0)
A.setdiag(Aee,k=offset1)
A.setdiag(Aww,k=-offset1)
A.setdiag(Ann,k=offset2)
A.setdiag(Ass,k=-offset2)

T_new = scipy.sparse.linalg.spsolve(A,T_bc)

# solution matrix

Temp = numpy.zeros([N,M])
CV = 0
for i in range(0,N):
    for j in range(0,M):
        Temp[i,j] = T_new[CV]
        CV = CV+1

# other post-processing of data

print('finite difference')
t_data = Temp[:,19]
print(t_data)

r_x = numpy.linspace(delta_x/2,length-delta_x/2,M)
r_y = numpy.linspace(delta_y/2,width-delta_y/2,N)
t_ana = numpy.zeros([N,M])
coeff_a = (T2-T1)*(2/numpy.pi)
summation = 0.0
y = width - (delta_y/2)
x = length - (delta_x/2)
for n in range(1,100):
	part1 = (numpy.power(-1,n+1)+1)/n
	part2 = numpy.sin((n*numpy.pi*x)/length)
	part3 = numpy.sinh((n*numpy.pi*r_y)/length)
	part4 = numpy.sinh((n*numpy.pi*width)/length)
	part5 = part1*part2*(part3/part4)
	summation = summation+part5
	#print(summation)

temp_x = T1 + coeff_a*summation
print('analytical')
print(temp_x)
err = t_data-temp_x
error = numpy.linalg.norm(err)
print(error)

plt.plot(r_y,t_data,'--o',label='Numerical')
plt.plot(r_y,temp_x,'--',label='Analytical')
#plt.axis((1,2,1,2))
plt.legend(loc=4)
plt.show()

xlist = numpy.linspace(0.0, length, M)
ylist = numpy.linspace(T1, T2, N)
X,Y = numpy.meshgrid(xlist, ylist)
fig,ax=plt.subplots(1,1)
cp = ax.contourf(X,Y,Temp)
fig.colorbar(cp) # Add a colorbar to a plot
ax.set_title('Temperature contour plot')
ax.set_xlabel('distance along x (cm)')
ax.set_ylabel('temperature distribution along y (K)')
plt.savefig('graph')
