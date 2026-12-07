import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import matplotlib.pyplot as plt
from tqdm import tqdm


plt.rcParams.update({
    'font.size': 14,
    'font.family': 'serif',
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 5,
    'ytick.major.size': 5,
    'xtick.minor.size': 3,
    'ytick.minor.size': 3,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,

})

###Set random seed
np.random.seed(420)

# --- parameters ---
D0, k, xc = 0.0015, 0.24, 0.35
x0, sigma0 = 0.74, 0.06
T  = 26.0      # years
N  = 1000       # number of cells
dt = 0.005

# --- grid (cell-centered finite volume) ---
dx = 1.0 / N
x      = (np.arange(N) + 0.5) * dx   # cell centers: where u lives
x_face = np.arange(N + 1) * dx       # faces: where flux J lives


def Dfunc(x):
    """
    Return diffusion coefficient D(x) as a function of x.
    """
    return D0 * (1 + (x0 - x))  # for 

# --- initial condition ---
u = np.exp(-(x - x0)**2 / (2 * sigma0**2))
u /= np.sum(u) * dx

def build_L(N, dx, x_face, D0, k, xc):
    """
    Return sparse (N x N) matrix L so that du/dt = L @ u.

    Finite-volume idea:  du_i/dt = -(J_{i+1/2} - J_{i-1/2}) / dx
    with the flux at each interior face approximated using u_i and u_{i+1}.
    """
    #for each interior face, write J in terms of u_i and u_{i+1}
    #       (central difference for u_x, average of neighbors for u).

    ## Know J = D*u_x + k(x - xc)*u
    xfi = x_face[1:-1]

    
    ### Play around with D, if you want to make it depend on x, you can do that here.  For example:
    ## Make D larger for smaller x (i.e., for worse teams, the diffusion is larger)
    D = D0   # for example, make D larger for smaller x

    a = D / dx - k * (xfi - xc) / 2  # for right J
    b = -D / dx - k * (xfi - xc) / 2  # for left J

    upper = -b / dx
    main = np.concatenate(([-a[0]], b[:-1] - a[1:], [b[-1]])) / dx
    lower = a / dx

    L = sp.diags([lower, main, upper], [-1, 0, 1], format="csc")
    

    return L, [upper, main, lower]





# --- sanity check before going any further ---
# TODO: what should the column sums of L be if probability is conserved?



# --- Crank-Nicolson matrices ---
I = sp.identity(N, format="csc")


# --- time loop ---
nsteps = int(round(T / dt))
# TODO: allocate storage for whatever you want to track
#       (the mean, the variance, P(playoffs), snapshots of u, ...)
mean_winpct_x = np.zeros(nsteps)
p50 = np.zeros(nsteps)
p40 = np.zeros(nsteps)
p30 = np.zeros(nsteps)
p20 = np.zeros(nsteps)
variance_winpct_x = np.zeros(nsteps)

for n in tqdm(range(nsteps)):
    # one CN step using lu.solve and B
    L, _ = build_L(N, dx, x_face, Dfunc(x_face[1:-1]), k, xc)
    if np.abs(L.sum(axis=0)).max() > 1e-5:
        raise ValueError("Column sums of L are not zero! Probability is not conserved.")
    
    A = I - 0.5 * dt * L
    B = I + 0.5 * dt * L
    lu = splu(A)
    u = lu.solve(B @ u)
    winpct = np.sum(x*u) * dx
    mean_winpct_x[n] = winpct

    P_playoffs = np.sum(u[x > 0.5]) * dx
    p50[n] = P_playoffs
    p40[n] = np.sum(u[(x > 0.4) & (x < 0.5)]) * dx
    p30[n] = np.sum(u[(x > 0.3) & (x < 0.4)]) * dx
    p20[n] = np.sum(u[x <0.3]) * dx

    win_variance = np.sum((x - winpct)**2 * u) * dx
    variance_winpct_x[n] = win_variance
    
    # print(f"t={n*dt:.2f} years: win pct = {winpct:.4f}")

### Actual stats of kings from historical data
actual_T = np.arange(2002, 2027)
real_wpct = np.array([
    0.720, 0.671, 0.610, 0.537, 0.402, 0.463, 0.207, 0.305, 0.293, 0.333, 0.341, 0.341, 0.354, 0.402, 0.39, 0.329, 0.476, 0.431, 0.431, 0.366, 0.585, 0.561, 0.488, 0.268, 0.095
])

### Plot playoff probability over time
fig, ax = plt.subplots(1, 2, figsize=(12, 6), sharex=True, gridspec_kw={'wspace': 0.0})
ax[0].plot(np.arange(nsteps) * dt + 2002, p50, color='k', lw=2, label = r'P(winpct > 50%)', ls = '-')
ax[0].plot(np.arange(nsteps) * dt + 2002, p40, color='k', lw=2, label = r'P(40 < winpct < 50%)', ls = '--')
ax[0].plot(np.arange(nsteps) * dt + 2002, p30, color='k', lw=2, label = r'P(30 < winpct < 40%)', ls = ':')
ax[0].plot(np.arange(nsteps) * dt + 2002, p20, color='k', lw=2, label = r'P(winpct < 30%)', ls = '-.')
ax[0].set(
    # xlabel='Time (years)',
    ylabel='Probability of Making Playoffs',
    title='Probability of Making Playoffs Over Time',
    xlim=(2002, T + 2002),
    ylim=(0, 1)
)
# ax[0].plot(actual_T, real_wpct, color='r', lw=2, label = r'Actual Win Percentage', marker = 'o', ls = '')
ax[1].plot(np.arange(nsteps) * dt + 2002, variance_winpct_x, color='r', lw=2, label = r'Mean Win Percentage', ls = '-')
ax[1].set(
    xlabel='Time (years)',
    ylabel='Variance of Win Percentage',
    title='Variance of Win Percentage Over Time',
    xlim=(2002, T + 2002),
)
ax[0].legend()
ax[1].yaxis.set_label_position("right")
ax[1].yaxis.tick_right()

plt.savefig('/Users/teddysmith/CU Boulder/1st Year/MathMeth/Final/playoff_chances.pdf', bbox_inches='tight')

plt.show()


fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(actual_T, real_wpct, color='r', lw=2, label = r'Actual Win Percentage', marker = 'o')
ax.plot(np.arange(nsteps) * dt + 2002, mean_winpct_x, color='k', lw=2, label = r'Mean Win Percentage', ls = '-')
ax.fill_between(np.arange(nsteps) * dt + 2002, mean_winpct_x - 1 * np.sqrt(variance_winpct_x), mean_winpct_x + 1 *np.sqrt(variance_winpct_x), color='k', alpha=0.2, label = r'$\pm 1\sigma$')

ax.set(
    xlabel='Time (years)',
    ylabel='Mean Win Percentage',
    title='Mean Win Percentage Over Time',
    xlim=(2002, T + 2002),
    ylim=(0, 1)
)

ax.legend()

plt.savefig('/Users/teddysmith/CU Boulder/1st Year/MathMeth/Final/winpct.pdf', bbox_inches='tight')
plt.show()



### Function that calculates probability of the kings having a certain win percentage for a certain year
def P_win(winpct, year):
    """
    Calculate the probability of the kings having a certain win percentage for a certain year.
    """
    nstep = int(round((year - 2002) / dt))
    if nstep < 0 or nstep >= nsteps:
        raise ValueError("Year out of range. Must be between 2002 and 2026.")
    
    return u[np.argmin(np.abs(x - winpct))] * dx


### Draw randomly from gaussian each year to see if kings make playoffs 
# for n in tqdm(range(nsteps)):
#     winpct_gaussian = np.random.normal(mean_winpct_x[n], np.sqrt(variance_winpct_x[n]))
#     ### Draw a random point on gaussian

#     ## if a whole number year, check if kings make playoffs
#     ## is a year every 1000th time step
#     if n % 1000 == 0:
#         year = int(n * dt + 2002)
#         if winpct_gaussian > 0.5:
#             # print(f"In {year}, the Kings made the playoffs with a win percentage of {winpct_gaussian:.3f}.")
#         else:
#             print(f"In {year}, the Kings did not make the playoffs with a win percentage of {winpct_gaussian:.3f}.")
    
 

### Monte Carlo simulation to see how many times the kings make the playoffs in 1000 simulated seasons each season
for n in range(nsteps):
    winpct_gaussian = np.random.normal(mean_winpct_x[n], np.sqrt(variance_winpct_x[n]), size=10000)
    ### Draw a random point on gaussian

    ## if a whole number year, check if kings make playoffs
    ## is a year every 1000th time step
    if n % 200 == 0:
        year = int(n * dt + 2002)
        playoffs = np.sum(winpct_gaussian > 0.519)
        print(f"In {year}, the Kings made the playoffs {playoffs} times out of 10000 simulated seasons.")


for n in range(nsteps):
    winpct_gaussian = np.random.normal(mean_winpct_x[n], np.sqrt(variance_winpct_x[n]), size=10000)
    ### Draw a random point on gaussian

    ## if a whole number year, check if kings make playoffs
    ## is a year every 1000th time step
    if n % 200 == 0:
        year = int(n * dt + 2002)
        p_2027 = np.sum(winpct_gaussian < 0.095)
        print(f"In {year}, the Kings had teh same winpct as teh 2027 season {p_2027} times out of 10000 simulated seasons.")







