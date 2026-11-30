import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad, dblquad

'''Code 2D integral of macroscopic broadening:
Integral: int_{-R_*}^{R_*} dy int_{-sqrt(R_*^2 - y^2)}^{sqrt(R_*^2 - y^2)} dz -Veq*(y/R_*)*(1 + epsion * (z/R_*)^2) * delta(v - vobs(y, z)) dz
substitutions:
q = y/R_* = v - v_0/c
Dv_R = v_0/c * V_eq
Know: 
v_obs - v_0 = v_0/c * Veq * y/Rs * (1 + eps * (z/Rs)^2)
'''

Rs = 1.0 # Some normalized value of r_star
v_0 = 1.0 # Some normalized value of v_0
Veq = 1.0 # Some normalized value of V_eq
eps = 0.1 # Some normalized value of epsilon
v = 1.0 # Some normalized value of v


denom = np.pi * Rs**2

def deltaish(x, a):
    """
    Approx delta function
    """
    return (a / np.pi) / (x**2 + a**2)

def q(y):
    """
    Substitution: q = y/Rs
    """
    return y / Rs

### Write v - v_obs(y, z) = v - v_0 - Veq * (y / Rs) * (1 + eps * (z / Rs)**2)
delta_inside = lambda z, y, v: v - v_0 - Veq * (y / Rs) * (1 + eps * (z / Rs)**2)

Integrand = lambda z, y: -Veq * (y / Rs) * (1 + eps * (z / Rs)**2) * deltaish(delta_inside(z, y, v), 0.01)

zbound_low = lambda y: -np.sqrt(Rs**2 - y**2)
zbound_high = lambda y: np.sqrt(Rs**2 - y**2)

phi = dblquad(Integrand, -Rs, Rs, zbound_low, zbound_high)

### plot phi(v) vs q, sign flips with q
qs = np.linspace(-1, 1, 50)
phis = []
for q in qs:
    v = v_0 + Veq * q
    if q < 0:
        phi =  dblquad(Integrand, -Rs, Rs, zbound_low, zbound_high)[0]
    if q > 0:
        phi = -dblquad(Integrand, -Rs, Rs, zbound_low, zbound_high)[0]
    
    phis.append(phi)

fig, ax = plt.subplots()
ax.plot(qs, phis)
ax.set(
    xlabel='q = y/Rs',
    ylabel='phi(v)',
    title='phi(v) vs q'
)

plt.show()
