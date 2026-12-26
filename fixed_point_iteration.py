import numpy

# equation 1 is 1x + 1y + 4z - 4 = x^2
# equation 2 is 2x + 0y + 3z + 6 = y^2
# equation 3 is 0x + 2y + 1z + 0 = z^2

xo = 2.12
yo = 5.58
zo = 9.33

eqn1 = xo + yo + 4*zo - 4
eqn2 = 2*xo + 3*zo + 6
eqn3 = 0*xo + 2*yo + zo
x = numpy.sqrt(eqn1)
y = numpy.sqrt(eqn2)
z = numpy.sqrt(eqn3)

print('xo =',xo,'yo =',yo,'zo =',zo)
print('updated x,y,z:',x,y,z,'\n')
xo = x
yo = y
zo = z

error = 100000.0
ctr = 0

#while(error>1e-8):
for i in range(0,55):
	eqn1 = xo + yo + 4*zo - 4
	eqn2 = 2*xo + 3*zo + 6
	eqn3 = 0*xo + 2*yo + zo
	x = numpy.sqrt(eqn1)
	y = numpy.sqrt(eqn2)
	z = numpy.sqrt(eqn3)
	error = numpy.sqrt((yo-y)**2 + (xo-x)**2 + (zo-z)**2)
	xo = x
	yo = y
	zo = z
	#print('updated x,y,z:',x,y,z)
	#print('error',error)

print('obtained solution: x',x,'y',y,'z',z,'error',error)
print('value of each equation upon substitution of obtained solutions:')
eqn1 = x + y + 4*zo - 4 - x*x
eqn2 = 2*x + 3*z + 6 - y*y
eqn3 = 0*x + 2*y + z - z*z
print('eqn 1:',eqn1,'eqn 2:',eqn2,'eqn 3:',eqn3)

# the solution set to the above system of equations is: (4.543,5.129,3.742)

