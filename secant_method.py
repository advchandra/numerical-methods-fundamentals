import numpy

x1 = 1
x2 = 2
print('equation: x^3 - x - 1')
print('x1 =',x1,'x2 =',x2)
fx1 = x1*x1*x1 - x1 - 1
fx2 = x2*x2*x2 - x2 - 1
print('f(x1) =',fx1,'f(x2) =',fx2)
a = fx2/(fx2 - fx1)
#print('alpha =',a)
a1 = a
a2 = 1.0 - a
#print('alpha1 =',a1,'alpha2 =',a2)
x3 = a1*x1 + a2*x2
print('x3 =',x3)
x1 = x2
x2 = x3
fx3 = x3*x3*x3 - x3 - 1
print('f(x3) =',fx3)
#print('updated guesses: x1 =',x1,'x2 =',x2,'\n')

for i in range(0,8):
	print('iteration ',i+1)
	fx1 = x1*x1*x1 - x1 - 1
	fx2 = x2*x2*x2 - x2 - 1
	a = fx2/(fx2 - fx1)
	a1 = a
	a2 = 1.0 - a
	#print('alpha1 =',a1,'alpha2 =',a2)
	x3 = a1*x1 + a2*x2
	print('x3 =',x3)
	x1 = x2
	x2 = x3
	fx3 = x3*x3*x3 - x3 - 1
	print('f(x3) =',fx3,'\n')
	#print('updated f(x1) =',fx1,'updated f(x2) =',fx2)
	#print('updated guesses: x1 =',x1,'x2 =',x2,'\n')

print('obtained solution: x3 =',x3)


# check (added 24 Dec 2026): the root, f at the root, and the order of convergence
# the error is taken against the real root of x^3 - x - 1 = 0 from numpy.roots; the secant method should show order 1.618
r = numpy.roots([1,0,-1,-1])
x_exact = r[numpy.abs(r.imag) < 1e-12].real[0]
x1 = 1.0
x2 = 2.0
err = []
for i in range(0,9):
	fx1 = x1*x1*x1 - x1 - 1
	fx2 = x2*x2*x2 - x2 - 1
	if (fx2 == fx1):
		break
	a = fx2/(fx2 - fx1)
	x3 = a*x1 + (1.0 - a)*x2
	x1 = x2
	x2 = x3
	err.append(abs(x3 - x_exact))
print('root =',x3,'exact root =',x_exact,'f(root) =',x3*x3*x3 - x3 - 1)
for i in range(2,len(err)):
	if (err[i] > 1e-13):		# below this the error is round-off
		print('step',i+1,'error',err[i],'order',numpy.log(err[i]/err[i-1])/numpy.log(err[i-1]/err[i-2]))
