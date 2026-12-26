import numpy

# 1D projection, 2nd order (CDS), pressure solved with SOR
#   faces j = 0..N-1 hold u; u[0] = u[N-1] = 1 (what comes in goes out)
#   cells i = 0..nc-1 (nc = N-1) hold phi; cell i sits between faces i and i+1
#   the projected velocity must come out as u = 1 everywhere
#
#   divergence (faces -> cells):   d[i]   = (u[i+1] - u[i])/dx
#   gradient   (cells -> faces):   g[j]   = (phi[j] - phi[j-1])/dx      interior faces; g = 0 on the two wall faces
#   Laplacian = divergence of the gradient:
#       interior cells:  (phi[i-1] - 2 phi[i] + phi[i+1])/dx^2
#       first cell:      (phi[1] - phi[0])/dx^2            the missing neighbour is dropped (mirror: phi[-1] = phi[0])
#       last cell:       (phi[nc-2] - phi[nc-1])/dx^2
#   solve  Laplacian(phi) = d,  then  u = u - g

N = 50
L = 1.0
dx = L/(N-1)
nc = N-1                           # number of cells

omega_sor = 1.9                    # SOR over-relaxation
tol = 1.0e-12                      # stop when the largest change in a sweep is below this

numpy.random.seed(0)
u = numpy.random.rand(N)           # random face velocities between 0 and 1
u[0] = 1.0
u[N-1] = 1.0

d = numpy.zeros(nc)                # velocity divergence at the cells
phi = numpy.zeros(nc)              # pseudo pressure at the cells
g = numpy.zeros(N)                 # gradient of phi at the faces

def velocity_divergence(w):
    for i in range(0,nc):
        d[i] = (w[i+1] - w[i])/dx

def pressure_gradient():
    g[0] = 0.0                     # wall faces: Neumann, the velocity there is not corrected
    g[N-1] = 0.0
    for j in range(1,N-1):
        g[j] = (phi[j] - phi[j-1])/dx

# one SOR sweep on  Laplacian(phi) = d ;  returns the largest change

def pressure_sweep():
    change = 0.0
    for i in range(0,nc):
        if (i == 0):
            phi_gs = phi[1] - d[i]*dx*dx                         # (phi[1] - phi[0])/dx^2 = d[0]
        elif (i == nc-1):
            phi_gs = phi[nc-2] - d[i]*dx*dx                      # (phi[nc-2] - phi[nc-1])/dx^2 = d[nc-1]
        else:
            phi_gs = (phi[i-1] + phi[i+1] - d[i]*dx*dx)/2.0
        new = phi[i] + omega_sor*(phi_gs - phi[i])
        change = max(change, abs(new - phi[i]))
        phi[i] = new
    return change

# ---------------------------------------------------------------- the projection

velocity_divergence(u)
print('max |divergence| before = %.3e,   sum of divergence x dx = %.3e (inflow - outflow)' % (numpy.max(numpy.abs(d)), numpy.sum(d)*dx))

sweeps = 0
change = 100.0
while(change > tol and sweeps < 100000):
    change = pressure_sweep()
    phi[:] = phi - numpy.mean(phi)     # phi is defined up to a constant: keep its mean at zero
    sweeps = sweeps + 1
print('SOR converged in %d sweeps' % sweeps)

pressure_gradient()
u_new = u - g

velocity_divergence(u_new)
print('after projection:   max |divergence| = %.3e,   max |u - 1| = %.3e' % (numpy.max(numpy.abs(d)), numpy.max(numpy.abs(u_new - 1.0))))
