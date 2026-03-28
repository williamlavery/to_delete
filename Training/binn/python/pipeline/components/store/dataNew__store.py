import numpy as np
from scipy.interpolate import interp1d, RegularGridInterpolator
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


def gaussABM(x1, x2, num_particles, IC_params):

    """Place particles with continuous positions in a Gaussian distribution."""
    sigma = IC_params["ICsigma"]
    seeds = IC_params["ICseeds"]
    Lx = len(x1)
    Ly = len(x2)


    np.random.seed(1)
    x_positions = np.random.normal(Lx / 2, sigma, num_particles) % Lx
    np.random.seed(2)
    y_positions = np.random.normal(Ly / 2, sigma, num_particles) % Ly
    return np.column_stack((x_positions, y_positions))