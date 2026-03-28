import numpy as np
from scipy.interpolate import interp1d, RegularGridInterpolator

import numpy as np

from scipy import integrate
from scipy import sparse
from scipy import interpolate
from scipy.interpolate import RegularGridInterpolator
from IPython.display import clear_output

import os
import scipy.io as sio
import scipy.optimize
import itertools
import time
from IPython.display import clear_output

#  ============= diffusion functions ========================

def diffusion_func1(u, theta):
    return np.full_like(u, theta[0])

def diffusion_func2(u, theta):
    return theta[0] + theta[1] * u

def diffusion_func3(u, theta):
    return theta[0] + theta[1]* u**2

def diffusion_func4(u, theta):
    return theta[0] + theta[1] * (1 - np.exp(-theta[2] * u))


#  ============= growth functions ========================

def growth_func1(u, theta):
    return np.full_like(u, theta[0])/2

def growth_func2(u, theta):
    return (theta[0] + theta[1] * u)/2

def growth_func3(u, theta):
    return (theta[0] + theta[1] * u**2)/2

def growth_func4(u, theta):
    return (theta[0] + theta[1] * (1 - np.exp(-theta[2] * u)))/2

# =========== initial conditions ===========


# Initial condition
def ic1D2(x1,x2):
    mean_x1 = np.mean(x1)
    mean_x2 = np.mean(x2)
    L2 = np.max(x2) - np.min(x2)
    L1 = np.max(x1) - np.min(x1)

    factor1 = np.cos(2 * np.pi * (x1 - mean_x1) / L1)
    factor2 = np.cos(2 * np.pi * (x2 - mean_x2) / L2)
    return 1/2 - 1/2 * factor1*factor2[:, np.newaxis]  # Ensure correct shape for broadcasting


def scratch(u, x):
    """
    Resample the last axis of the input array `u` to have `num_x` points
    using linear interpolation.

    Parameters:
        u: np.ndarray
            Original data with shape (..., 38) assumed on the last axis.
        num_x: int
            Desired number of x-points in the output.

    Returns:
        np.ndarray with shape (..., num_x)
    """
    num_x = len(x)
    original_num_x = u.shape[-1]
    x_original = np.linspace(0, 1, original_num_x)
    x_new = np.linspace(0, 1, num_x)

    # Interpolate along the last axis
    interpolator = interp1d(x_original, u, axis=-1, kind='linear')
    return interpolator(x_new)


def scratchD2(u, x1, x2):
    """
    Resample u along its last axis (1D) or last two axes (2D) using linear interpolation.

    Parameters
    ----------
    u : np.ndarray
        For 1D: shape (..., n)
        For 2D: shape (..., n1, n2)  [x1 is second-to-last, x2 is last]
    x1 : array-like
        Target coordinate array for x1 (1D: this is the only axis). Only its length is used.
    x2 : array-like, optional
        Target coordinate array for x2 (2D case). Only its length is used.

    Returns
    -------
    np.ndarray
        For 1D: shape (..., len(x1))
        For 2D: shape (..., len(x1), len(x2))

    Notes
    -----
    - Like the original function, we assume the original grid is uniform on [0, 1].
    - We also place the new grid uniformly on [0, 1].
    """
    # -------------------------------
    # 2D case: resample last two axes
    # -------------------------------
    num_x1 = len(x1)
    num_x2 = len(x2)

    n1 = u.shape[-2]
    n2 = u.shape[-1]

    x1_original = np.linspace(0, 1, n1)
    x2_original = np.linspace(0, 1, n2)
    x1_new = np.linspace(0, 1, num_x1)
    x2_new = np.linspace(0, 1, num_x2)

    # Move spatial axes to the front so RegularGridInterpolator treats them as grid axes.
    # u: (..., n1, n2) -> (n1, n2, ...)
    values = np.moveaxis(u, (-2, -1), (0, 1))

    rgi = RegularGridInterpolator(
        (x1_original, x2_original),
        values,
        method='linear',
        bounds_error=False,
        fill_value=None
    )

    # Build query points on the new uniform grid
    X1, X2 = np.meshgrid(x1_new, x2_new, indexing='ij')  # shapes: (num_x1, num_x2)
    pts = np.stack([X1.ravel(), X2.ravel()], axis=-1)     # (num_x1*num_x2, 2)

    interp_vals = rgi(pts).reshape(num_x1, num_x2, *values.shape[2:])

    # Move axes back: (n1', n2', ...) -> (..., n1', n2')
    out = np.moveaxis(interp_vals, (0, 1), (-2, -1))
    return out


# def RDEq(x, t, u0, clear=False):
#     return PDE_sim_old(PDE_RHS_1D, u0, x, t, diffusion_func, growth_func, clear=clear)



# Initial condition
def gaussABM(x1, x2, num_particles, IC_params):

    """Place particles with continuous positions in a Gaussian distribution."""
    sigma = IC_params["dataICsigma"]
    seed = IC_params["dataICseed"]
    Lx = x1[-1] - x1[0]
    Ly = x2[-1] - x2[0]


    np.random.seed(seed)
    x_positions = np.random.normal(Lx / 2, sigma, num_particles) % Lx
    np.random.seed(seed+1)
    y_positions = np.random.normal(Ly / 2, sigma, num_particles) % Ly
    return np.column_stack((x_positions, y_positions))

import numpy as np

def gaussABM(x1, x2, num_particles, IC_params):
    """
    Draw particle positions from a Gaussian centered at the domain center
    and wrap them periodically back into [xmin, xmax] × [ymin, ymax].
    """
    sigma = float(IC_params["dataICsigma"])
    seed = IC_params["dataICseed"]

    xmin, xmax = float(x1[0]), float(x1[-1])
    ymin, ymax = float(x2[0]), float(x2[-1])
    Lx, Ly = xmax - xmin, ymax - ymin

    # domain center
    x0 = 0.5 * (xmin + xmax)
    y0 = 0.5 * (ymin + ymax)

    rngx = np.random.default_rng(seed)
    rngy = np.random.default_rng(seed + 1)

    # sample around center and wrap into domain
    x_raw = rngx.normal(loc=x0, scale=sigma, size=num_particles)
    y_raw = rngy.normal(loc=y0, scale=sigma, size=num_particles)

    # periodic wrap: ((x - xmin) % Lx) + xmin ∈ [xmin, xmax)
    x_positions = ((x_raw - xmin) % Lx) + xmin
    y_positions = ((y_raw - ymin) % Ly) + ymin

    return np.column_stack((x_positions, y_positions))


def estimate_density(positions, max_density, data_obj_params):
    """
    Estimate number density on the x1 × x2 grid (histogram per cell),
    then normalize by 'max_density'. Returns an array of shape
    (len(x1), len(x2)) aligned with the cell centers.

    If you want raw counts per cell, remove the '/ (dx*dy)' line.
    """
    x1 = np.asarray(data_obj_params["RDEq_params_store"]["x1"], dtype=float)
    x2 = np.asarray(data_obj_params["RDEq_params_store"]["x2"], dtype=float)

    dx = x1[1] - x1[0]
    dy = x2[1] - x2[0]
    xmin, xmax = x1[0], x1[-1]
    ymin, ymax = x2[0], x2[-1]

    # Bin edges so that each cell is centered on (x1[i], x2[j])
    # Gives exactly len(x1) × len(x2) bins
    # Add a tiny epsilon to include the rightmost edge in arange
    eps = 1e-12
    x_edges = np.arange(xmin - 0.5 * dx, xmax + 0.5 * dx + eps, dx)
    y_edges = np.arange(ymin - 0.5 * dy, ymax + 0.5 * dy + eps, dy)

    positions = np.asarray(positions, dtype=float)
    x_coords = positions[:, 0]
    y_coords = positions[:, 1]

    # 2D histogram -> counts per cell with shape (len(x1), len(x2))
    density, _, _ = np.histogram2d(x_coords, y_coords, bins=[x_edges, y_edges])

    
    return density/ max_density



import numpy as np
from scipy.integrate import solve_ivp

def logistic_solution(u0, shape, r, K, t):
    """
    Solve the logistic equation for a 3D array of initial conditions u0(x2, x1, t).

    Parameters:
        u0 (numpy.ndarray): A 3D array of initial conditions.
        r (float): Growth rate.
        k (float): Carrying capacity.
        t (float): Time at which to compute the solution.

    Returns:
        numpy.ndarray: A 3D array of the solution u(x2, x1, t).
    """
    # Ensure u0 is a numpy array
    u0 = np.array(u0).reshape([*shape,1])

    # Compute A = u0 / (k - u0) for each element in the array
    A = u0 / (K - u0)

    t = t[None,:]

    # Compute the solution u(t) for each element in the array
    u = (K * A * np.exp(r * t)) / (1 + A * np.exp(r * t))

    return u/K


def exp_solution(u0, shape, r, K, t):
    """
    Solve the logistic equation for a 3D array of initial conditions u0(x2, x1, t).

    Parameters:
        u0 (numpy.ndarray): A 3D array of initial conditions.
        r (float): Growth rate.
        k (float): Carrying capacity.
        t (float): Time at which to compute the solution.

    Returns:
        numpy.ndarray: A 3D array of the solution u(x2, x1, t).
    """
    # Ensure u0 is a numpy array
    u0 = np.array(u0).reshape(*shape,1)

    t = t[None,:]

    # Compute the solution u(t) for each element in the array
    u = u0*np.exp(r * t)

    return u/K


def euler_method(data_obj, dataDiffLabel,dataGrowLabel, numt=None):

    x1 = data_obj.x1 
    x2 = data_obj.x2
    t_orig = data_obj.t
    K = data_obj.K


    # ============= diffusion functions ========================
    if dataDiffLabel =="zero":
        theta_D = [0.0]  # diffusion parameters
        def diffusion_func(u):
            return diffusion_func1(u, theta_D)
    if dataDiffLabel =="const":
        theta_D = [0.02472]  # diffusion parameters
        def diffusion_func(u):
            return diffusion_func1(u, theta_D)

    if dataDiffLabel =="linear":
        theta_D = [0.015, 0.06]  # diffusion parameters
        def diffusion_func(u):
            return diffusion_func2(u, theta_D)
        
    if dataDiffLabel =="quadratic":
        theta_D = [0.01, 0.044]  # diffusion parameters
        def diffusion_func(u):
            return diffusion_func3(u, theta_D)

    if dataDiffLabel =="exp":
        theta_D = [0.003, 0.095, 2.5]  # diffusion parameters
        def diffusion_func(u):
            return diffusion_func4(u, theta_D) 
    
    # ============= growth functions ========================
    if dataGrowLabel =="const":
        theta_G = [1.3]
        def growth_func(u):
            return growth_func1(u, theta_G)

    if dataGrowLabel =="linear":
        theta_G = [2.4,-3]
        def growth_func(u):
            return growth_func2(u, theta_G)
        
    if dataGrowLabel =="quadratic":
        theta_G = [2.1,-0.29]
        def growth_func(u):
            return growth_func3(u, theta_G)

    if dataGrowLabel =="exp":
        theta_G = [0.7, -1.3, 4]  
        def growth_func(u):
            return growth_func4(u, theta_G)
    if dataGrowLabel =="zero":
        theta_G = [0]
        def growth_func(u):
            return growth_func1(u, theta_G)
        

    u0 = data_obj.u_clean[...,0]/K
    shape_2d = np.shape(u0)
    dx = x1[1]-x1[0]
    dy = x2[1]-x2[0]


    def diffusion_continuous(t, u):
        Du_mat = Du_2d(diffusion_func(u).flatten(), dx, dy, shape_2d[0],shape_2d[1]) 
        return Du_mat.dot(u) + u*growth_func(u)
    

    if numt:
        teval = np.linspace(t_orig[0],t_orig[-1],numt)
    else:
        teval = t_orig
    
    t0, tf = teval[0], teval[-1]
    dt = teval[1] - teval[0]  # Time step based on teval
    n_steps = len(teval)
    u = np.zeros([shape_2d[0], shape_2d[1], len(teval)])  
    t = t0

    u[...,0] = u0
    u_i = u0.flatten()

    j =0 
    for i in range(1, n_steps):
        u_i = u_i + dt * diffusion_continuous(t, u_i) # Euler update
        u[...,i] = u_i.reshape(shape_2d)
        t += dt

        #if t in t_orig:
         #   u_return[...,j] = u[...,i]
          #  j+=1
    
    if numt:
        u = downsample_u(u, shape_2d, teval, t_orig) / K  # shape: (nx1, nx2, nt)
    
    return u

def downsample_u(u, shape_2d, teval, t_orig):
    
    u_return = np.zeros([shape_2d[0], shape_2d[1], len(t_orig)])
    n_steps = len(teval)
    # --- nearest-neighbor sampling from teval to t_orig ---
    # For each t_orig[k], find closest index in teval (O(n log n))
    idx_right = np.searchsorted(teval, t_orig)  # first teval >= t_orig
    idx_right = np.clip(idx_right, 1, n_steps - 1)
    idx_left = idx_right - 1

    choose_right = (t_orig - teval[idx_left]) > (teval[idx_right] - t_orig)
    nearest_idx = np.where(choose_right, idx_right, idx_left)  # (nt,)

    return u[..., nearest_idx]

def ivp_method(sim_params_obj):
    
    shape = sim_params_obj.shape_3d
    dx = sim_params_obj.grid_size
    teval = sim_params_obj.teval
    dt = sim_params_obj.dt
    u0_flat = sim_params_obj.u0_flat
    K = sim_params_obj.K

    def diffusion_continuous(t, u):
        Du_mat = Du(sim_params_obj.diffusion(u), dx, dx, shape[0], shape[1]) 
        return Du_mat.dot(u) + u*sim_params_obj.growth(u)


    sol = solve_ivp(diffusion_continuous,
                                    [0, (len(sim_params_obj.teval)-1) * sim_params_obj.dt], 
                                    sim_params_obj.u0_flat,
                                    t_eval=teval) 
    
    print("")
    print("Continuous Solution Complete")

    u = sol.y.reshape(shape)

    return sol, u/K
    
def Du_2d(D_flat, dx, dy, nx, ny):


    """
    Function that generates the matrix finite difference expression.

    This is the second alternative implementation and serves to demonstrate how 
    `Du` can be made more efficient.

    This function forms `Du` in BINN the module.

    Parameters:
        u: sympy.Matrix: N1xN2
            The cell density matrix.
        D: sympy.Matrix: N1xN2
            The diffusion matrix.
        dx1 : sympy.Symbol
            The symbolic delta value for the step-size in the x1-direction.
        dx2 : sympy.Symbol
            The symbolic delta value for the step-size in the x2-direction.
        N1: int
            Number of rows in u.
        N2: int
            Number of cols in u.
    Returns:
        sympy.Symbol:
            The finite difference expression evaluted at (i,j).
            
    """

    size = nx * ny

    D = D_flat.reshape((nx, ny))


    # Precompute constants
    inv_dx2 = 1 / (2 * dx ** 2)
    inv_dy2 = 1 / (2 * dy ** 2)

    # X-direction neighbors (left and right)
    D_left = np.roll(D, shift=1, axis=0)  # Left neighbor (i-1)
    D_right = np.roll(D, shift=-1, axis=0)  # Right neighbor (i+1)
    
    # Handle boundary conditions in x-direction
    D_left[0, :] = D[1, :]  # Enforce BC at left edge
    D_right[-1, :] = D[-2, :]  # Enforce BC at right edge

    # Y-direction neighbors (up and down)
    D_up = np.roll(D, shift=1, axis=1)  # Upper neighbor (j-1)
    D_down = np.roll(D, shift=-1, axis=1)  # Lower neighbor (j+1)

    # Handle boundary conditions in y-direction

    D_up[:, 0] = D[:, 1]  # Enforce BC at top edge
    D_down[:, -1] = D[:, -2]  # Enforce BC at bottom edge

    # X-direction contributions
    data_x_left = (D_left + D) * inv_dx2
    data_x_center = -(2 * D + D_left + D_right) * inv_dx2
    data_x_right = (D + D_right) * inv_dx2


    # Y-direction contributions
    data_y_up = (D_up + D) * inv_dy2
    data_y_center = -(2 * D + D_up + D_down) * inv_dy2
    data_y_down = (D + D_down) * inv_dy2

    # Combine data for x and y directions
    data = np.dstack((data_x_left, data_x_center, data_x_right,
        data_y_up, data_y_center, data_y_down))
    data = np.swapaxes(data, 0,1).flatten()
        
    # Construct row and column indices
    indices = np.arange(nx * ny).reshape(nx, ny)
    

    # X-direction indices
    row_x = np.repeat(indices, 3)  # Replicate for left, center, right
    row_y =  np.repeat(indices, 3) # Replicate for up, center, down
    row = np.dstack((row_x,row_y)).flatten()
    
    col_x_left = np.where(indices % nx > 0, indices - 1, indices + 1)
    col_x_right = np.where(indices % nx < nx - 1, indices + 1, indices - 1)
    col_y_upper = np.where(indices // nx > 0, indices - nx, indices + nx)
    col_y_lower = np.where(indices // nx < ny - 1, indices + nx, indices - nx)
    
    col = np.dstack((
        col_x_left,
        indices,
        col_x_right,
        col_y_upper,
        indices,
        col_y_lower,
    )).flatten()

    return sparse.coo_matrix((data, (row, col)), shape=(size, size))
