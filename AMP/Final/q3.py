import numpy as np
from scipy.optimize import fsolve

##constant
a0 = 5.29e-11 #Bohr radius in meters

### Loop over all elements
Z = np.arange(1, 94, 1) #all element z

first_ionization_eV = [
    13.5984, 24.5874,  # H, He
    5.3917, 9.3227, 8.2980, 11.2603, 14.5341, 13.6181, 17.4228, 21.5645,  # Li-Ne
    5.1391, 7.6462, 5.9858, 8.1517, 10.4867, 10.3600, 12.9676, 15.7596,   # Na-Ar
    4.3407, 6.1132, 6.5615, 6.8281, 6.7462, 6.7665, 7.4340, 7.9025,       # K-Fe
    7.8810, 7.6398, 7.7264, 9.3942, 5.9993, 7.8994, 9.7886, 9.7524,       # Co-Se
    11.8138, 13.9996,                                                      # Br, Kr
    4.1771, 5.6949, 6.2173, 6.6339, 6.7589, 7.0924, 7.28, 7.3605,         # Rb-Ru
    7.4589, 8.3369, 7.5762, 8.9938, 5.7864, 7.3439, 8.6084, 9.0097,       # Rh-Te
    10.4513, 12.1298,                                                      # I, Xe
    3.8939, 5.2117, 5.5769, 5.5386, 5.4702, 5.5250, 5.5820, 5.6437,       # Cs-Sm
    5.6704, 6.1498, 5.8638, 5.9389, 6.0215, 6.1077, 6.1843, 6.2542,       # Eu-Yb
    5.4259, 6.8251, 7.5496, 7.8640, 7.8335, 8.4382, 8.9670, 8.9588,       # Lu-Pt
    9.2256, 10.4375, 6.1082, 7.4167, 7.2855, 8.414, 9.3175, 10.7485,      # Au-Rn
    4.0727, 5.2784, 5.3802, 6.3067, 5.89, 6.1941, 6.2657, 6.0260,         # Fr-Pu
]

### define func to calc nmax
ngas = 10**20  # number density of gas in m^-3
dmin = 217e-9  # minimum distance between atoms in meters

def nmax(Z):
    rnl = lambda n: a0 * n**2 / Z  # radius of nth shell
    ### solve for when rnl(n) = dmin
    n_guess = 1
    n_sol = fsolve(lambda n: rnl(n) - dmin, n_guess)

    return int(np.floor(n_sol[0]))  # return the largest integer n


def Enl(I, nmax):
    return I *(1 - 1/nmax**2)

Es = np.zeros(len(Z))
for i, z in enumerate(Z):
    nmax_i = nmax(z)
    Es[i] = Enl(first_ionization_eV[i], nmax_i)

print(f'Maximum energy transitoin: {np.max(Es)} eV for element Z = {Z[np.argmax(Es)]}')




