import numpy

xo = 5
#y = xo*xo - 3*xo + 3		# changed 24 Dec 2026: x^2 - 3x + 3 has no real root (9 - 12 < 0), so the cubic below is the active case
#yy = 2*xo - 3

y = xo**3 - 2*xo**2 - 11*xo + 12	# this set has 3 roots: 4, -3, 1
yy = 3*xo*xo - 4*xo - 11		# xo = 0.05 gives 1, xo = 2.35283 gives 4, and xo = 2.35284 gives -3

#print('f(x)',y)  
#print('ff(x)',yy)
x = xo - (y/yy)
print('initial guess',xo)
print('updated x',x)
xo = x

#for i in range(0,5):		# changed 24 Dec 2026: 8 steps, so that the root is reached to round-off
for i in range(0,8):
	#y = xo*xo - 3*xo + 3
	#yy = 2*xo - 3
	y = xo**3 - 2*xo**2 - 11*xo + 12
	yy = 3*xo*xo - 4*xo - 11
	x = xo - (y/yy)
	xo = x
	print('updated x',x)

# check (added 24 Dec 2026): the root, f at the root, and the order of convergence
# the error is taken against the exact root; Newton-Raphson should show order 2 (the correct digits double each step)
x_exact = 4.0
xo = 5
err = []
for i in range(0,8):
	y = xo**3 - 2*xo**2 - 11*xo + 12
	yy = 3*xo*xo - 4*xo - 11
	xo = xo - (y/yy)
	err.append(abs(xo - x_exact))
print('root =',xo,'exact root =',x_exact,'f(root) =',xo**3 - 2*xo**2 - 11*xo + 12)
for i in range(2,len(err)):
	if (err[i] > 0.0):
		print('step',i+1,'error',err[i],'order',numpy.log(err[i]/err[i-1])/numpy.log(err[i-1]/err[i-2]))
