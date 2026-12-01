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
v_0 = 0.0 # Some normalized value of v_0
Veq = 1.0 # Some normalized value of V_eq
eps = 0.1 # Some normalized value of epsilon
v = 1.0 # Some normalized value of v
a = 0.01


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
def delta_arg(z, y, v, eps):
    """Argument of the approximated delta function."""
    return v - v_0 - Veq * (y / Rs) * (1 + eps * (z / Rs)**2)

def integrand(z, y, v, eps):
    return deltaish(delta_arg(z, y, v, eps), a)

def zbound_low(y):
    return -np.sqrt(Rs**2 - y**2)

def zbound_high(y):
    return np.sqrt(Rs**2 - y**2)



### plot phi(v) vs q, sign flips with q
qs = np.linspace(-3, 3, 100)
epss = [-0.8, -0.4, 0.0, 0.4, 0.8]


## initialize plot
fig, ax = plt.subplots()
for eps in epss:
    phis = []
    for q in qs:
        v = v_0 + Veq * q

        integral = dblquad(
            integrand,
            -Rs, Rs,
            zbound_low, zbound_high,
            args=(v, eps)
        )[0]

        phi = integral / denom
        phis.append(phi)
        

    ax.plot(qs, phis, label=r'$\epsilon = {:.1f}$'.format(eps))

ax.set(
    xlabel='q',
    ylabel=r'$\langle \phi(v) \rangle$',
)
ax.legend()
fig.tight_layout()

plt.savefig('/Users/teddysmith/CU Boulder/1st Year/AMP/HWs/Hw6/q2_phi_vs_q.pdf',bbox_inches='tight', dpi=300)
plt.show()




