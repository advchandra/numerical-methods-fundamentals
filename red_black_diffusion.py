import numpy as np
from numba import cuda, float32

# Define 3D grid size
Nx, Ny, Nz = 501, 501, 501
h = 1.0/(Nx - 1)
h2 = h*h
omega = 1.85
iterations = 1000

@cuda.jit
def red_black_sor(phi, f, Nx, Ny, Nz, h2, omega, red_black):
    i, j, k = cuda.grid(3)
    if 1 <= i < Nx - 1 and 1 <= j < Ny - 1 and 1 <= k < Nz - 1:
        if (i + j + k) % 2 != red_black:
            return
        phi_new = (1.0/6.0)*(phi[i+1, j, k] + phi[i-1, j, k] + phi[i, j+1, k] + phi[i, j-1, k] + phi[i, j, k+1] + phi[i, j, k-1] - h2*f[i, j, k])
        phi[i, j, k] = (1.0 - omega)*phi[i, j, k] + omega * phi_new

# Allocate arrays on host
phi_h = np.zeros((Nx, Ny, Nz), dtype=np.float32)
f_h = np.zeros_like(phi_h)

# Point source at center
f_h[Nx//2, Ny//2, Nz//2] = 100.0

# Copy to device
phi_d = cuda.to_device(phi_h)
f_d = cuda.to_device(f_h)

# Set block and grid dimensions
threads_per_block = (8, 8, 8)
blocks_per_grid = (
    (Nx + threads_per_block[0] - 1) // threads_per_block[0],
    (Ny + threads_per_block[1] - 1) // threads_per_block[1],
    (Nz + threads_per_block[2] - 1) // threads_per_block[2],
)

# Time iteration loop
from time import time
start = time()

for it in range(iterations):
    red_black_sor[blocks_per_grid, threads_per_block](phi_d, f_d, Nx, Ny, Nz, h2, omega, 0)  # Red
    red_black_sor[blocks_per_grid, threads_per_block](phi_d, f_d, Nx, Ny, Nz, h2, omega, 1)  # Black

cuda.synchronize()
end = time()

# Copy result back to host
phi_result = phi_d.copy_to_host()

print(f"Solved in {end - start:.2f} seconds")
print(f"Center value φ(N/2,N/2,N/2) = {phi_result[Nx//2, Ny//2, Nz//2]:.4f}")

