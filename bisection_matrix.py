import numpy
import math

# equation 1: x - y - 4 = 0 
# equation 2: x + y^2 - 9 = 0
# written as f(v) = X v + Y + Z v*v with v = (x, y)

# changed 25 Dec 2026: nested bisection
#   the earlier version (kept at the end of the file, commented out) bisected along the straight line between a and b;
#   the root is not on that line, so it stopped at (2, -3), where f = (1, 2)
#   here the outer bisection is on y, between the y values of a and b; for every y tried, an inner bisection on x
#   solves equation 1; the outer bisection then looks at the sign of equation 2 at that (x, y)

N = 2
a = numpy.array([3.0,-3.0])
b = numpy.array([2.0,-1.0])
X = numpy.array(([1,-1],[1,0]))
Y = numpy.array([-4,-9])
Z = numpy.array([0,1])
tol = 1.0e-12

def f(v):
    return numpy.dot(X,v) + Y + Z*v*v

# inner bisection: x for which equation 1 is zero at a given y

def solve_x(y):
    x1 = -20.0
    x2 = 20.0
    while (x2 - x1 > tol):
        xm = (x1 + x2)/2
        if (f(numpy.array([x1,y]))[0]*f(numpy.array([xm,y]))[0] <= 0):
            x2 = xm
        else:
            x1 = xm
    return (x1 + x2)/2

# outer bisection on y

y1 = a[1]
y2 = b[1]
g1 = f(numpy.array([solve_x(y1),y1]))[1]
g2 = f(numpy.array([solve_x(y2),y2]))[1]
print('equation 2 at y =',y1,':',g1,'  at y =',y2,':',g2)
if (g1*g2 > 0):
    print('no sign change of equation 2 between the two y values')
ctr = 0
while (abs(y2 - y1) > tol):
    ym = (y1 + y2)/2
    gm = f(numpy.array([solve_x(ym),ym]))[1]
    if (g1*gm <= 0):
        y2 = ym
        g2 = gm
    else:
        y1 = ym
        g1 = gm
    ctr = ctr + 1
    if (ctr%5 == 0):
        print('iteration',ctr,'y between',y1,'and',y2)

c = numpy.array([solve_x((y1 + y2)/2),(y1 + y2)/2])
print('')
print('obtained solution ',c,'after',ctr,'outer iterations')
print('f(solution) ',f(c))

# check: equation 1 gives x = y + 4, so equation 2 becomes y^2 + y - 5 = 0
y_exact = (-1.0 - math.sqrt(21.0))/2
print('exact solution    ',numpy.array([y_exact + 4.0,y_exact]))
print('error ',numpy.max(numpy.fabs(c - numpy.array([y_exact + 4.0,y_exact]))))

# original version (until 24 Dec 2026) - does not reach a root, see the note at the top
'''
import numpy

# equation 1: x - y - 4 = 0 
# equation 2: x + y^2 - 9 = 0

N = 2
a = numpy.array([3,-3])
b = numpy.array([2,-1])
print('old vector a',a,'old vector b',b)
a2 = numpy.zeros(N)
b2 = numpy.zeros(N)
fa = numpy.array(N)
fb = numpy.array(N)
fc = numpy.array(N)
X = numpy.array(([1,-1],[1,0]))
Y = numpy.array([-4,-9])
Z = numpy.array([0,1])
#print('matrix X \n',X)
#print('vector Y \n',Y,'\n')

def obtain_c(m,n,o):		# m is a, n is b, o is a2 
	q = numpy.zeros(N)	# a produces all positive values and b produces all negative values
	r = (m + n)/2		# a2/o always produces all positive values
	fr = numpy.dot(X,r) + Y + Z*r*r
	print('f(r)',fr)
	s = r
	if (numpy.all(fr > 0) == True):
		q = r
	elif(numpy.any(fr < 0)):
		if(fr[0] < 0):
			for i in range(0,30):
				s[0] = (m[0] + r[0])/2
				r[0] = s[0]
				fr = numpy.dot(X,r) + Y + Z*r*r
		if(fr[1] < 0):
			for i in range(0,30):
				s[1] = (m[1] + r[1])/2
				r[1] = s[1]
				fr = numpy.dot(X,r) + Y + Z*r*r
	print('f(r)',fr)
	q = s
	return q

fa = numpy.dot(X,a) + Y + Z*a*a
fb = numpy.dot(X,b) + Y + Z*b*b      
c = (a + b)/2
fc = numpy.dot(X,c) + Y + Z*c*c
a2 = a
b2 = b
print('updated f(a)',fa,'updated f(b)',fb)
print('vector c',c,'f(c)',fc)

if(numpy.all(fc<0) == True):
	b = c
elif(numpy.all(fc>0) == True):
	a = c
else:
	print('function called')
	c = obtain_c(a,b,a2)
	a = c

print('updated vector a',a,'updated vector b',b,'\n')
a2 = a
b2 = b

for i in range(0,30):
	print('old vector a',a2,'old vector b',b2)
	fa = numpy.dot(X,a) + Y + Z*a*a
	fb = numpy.dot(X,b) + Y + Z*b*b
	c = (a + b)/2
	fc = numpy.dot(X,c) + Y + Z*c*c
	print('updated f(a)',fa,'updated f(b)',fb)
	print('vector c',c,'f(c)',fc)
	if(numpy.all(fc<0) == True):
		b = c
	elif(numpy.all(fc>0) == True):
		a = c
	else:
		print('function called')
		c = obtain_c(a,b,a2)
		a = c
	a2 = a
	b2 = b
	print('updated vector a',a,'updated vector b',b,'\n')

#c = (a + b)/2
print('')
print('obtained solution ',a)

'''
