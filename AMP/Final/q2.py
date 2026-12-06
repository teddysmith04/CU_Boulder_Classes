import numpy as np
from matplotlib import pyplot as plt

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

#### Saha Ioniation eq question


### Set up constants in SI
me = 9.10938356e-31  # Electron mass in kg
h = 6.62607015e-34  # Planck's constant in J*s
kb = 1.380649e-23  # Boltzmann's constant in J/K
ne = 10**20  # Electron density in m^-3
eV = 1.602176634e-19  # Electron volt in J


### Define Hydrogen degeneracy term

def gH(n):
    return 2 * n**2

### Partition function for hydrogen
def ZH(T, n_max = 50):
    Z = 0
    for n in range(1, n_max + 1):
        Z += gH(n) * np.exp(-13.6 / (kb * T) * (1 - 1/n**2))
    return Z

### Saha eq
def sahaH(T):
    ZH_val = ZH(T)
    ZH_plus_val = 1  # For H+, degeneracy is 1
    return (2 * np.pi * me * kb * T / h**2)**(3/2) * (2 * ZH_plus_val / ZH_val) * np.exp(-(13.6 * eV) / (kb * T)) / ne

### Run for T range 
Tstart, Tend = 3000, 100000
T = np.geomspace(Tstart, Tend, 1000)

nII_tot = sahaH(T) / (1 + sahaH(T))
nI_tot = 1 / (1 + sahaH(T))




fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(T, nII_tot, label=r'$n_{\rm H\ II}/n_H$', color='blue')
ax.plot(T, nI_tot, label=r'$n_{\rm H \ I}/n_H$', color='orange')
ax.set_xlabel('Temperature (K)', fontsize=14)
ax.set_ylabel('Ionization Fraction', fontsize=14)
ax.set(
    xscale = 'log'
)

ax.set_title('Saha Ionization Fraction vs Temperature', fontsize=16)
ax.legend(frameon=False, fontsize=12)

plt.savefig('/Users/teddysmith/CU Boulder/1st Year/AMP/Final/HSaha.pdf', dpi=300, bbox_inches='tight')
plt.show()
plt.cla()
plt.clf()
plt.close()


##### Now for Helium

### G factor for ground state neutral
g1 = 1
g2 = 2
g3 = 1

def saha_gen(T, chi, g1, g2, ne):
    """General Saha equation for ionization fraction."""
    return (2 * np.pi * me * kb * T / h**2)**(3/2) * 2 * (g2 / g1) * np.exp(-chi / (kb * T)) / ne

nI_nHe = 1 / (1 + saha_gen(T, 24.6 * eV, g1, g2, ne) + saha_gen(T, 54.4 * eV, g2, g3, ne) * saha_gen(T, 24.6 * eV, g1, g2, ne))
nII_nHe = saha_gen(T, 24.6 * eV, g1, g2, ne) / (1 + saha_gen(T, 24.6 * eV, g1, g2, ne) + saha_gen(T, 54.4 * eV, g2, g3, ne) * saha_gen(T, 24.6 * eV, g1, g2, ne))
nIII_nHe = saha_gen(T, 54.4 * eV, g2, g3, ne) * saha_gen(T, 24.6 * eV, g1, g2, ne) / (1 + saha_gen(T, 24.6 * eV, g1, g2, ne) + saha_gen(T, 54.4 * eV, g2, g3, ne) * saha_gen(T, 24.6 * eV, g1, g2, ne))

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(T, nI_nHe, label=r'$n_{\rm He\ I}/n_{\rm He}$', color='blue')
ax.plot(T, nII_nHe, label=r'$n_{\rm He\ II }/n_{\rm He}$', color='orange')
ax.plot(T, nIII_nHe, label=r'$n_{\rm He\ III}/n_{\rm He}$', color='green')

ax.set(
    xlabel='Temperature (K)',
    ylabel='Ionization Fraction',
    # title='Saha Ionization Fractions for Helium',
    xscale = 'log'
)

ax.legend(frameon=False, fontsize=12)

plt.savefig('/Users/teddysmith/CU Boulder/1st Year/AMP/Final/HeSaha.pdf', dpi=300, bbox_inches='tight')
plt.show()
plt.cla()
plt.clf()
plt.close()


#### Now do different excited states

## neutral hydrogen n = 2/n_H

def boltzmann(T, g2, g1, E1, E2):
    return g2/g1 * np.exp(-(E2 - E1) / (kb * T))

neutralH_g1 = 2
neutralH_g2 = 8

boltzmann_H_n2 = boltzmann(T, neutralH_g2, neutralH_g1, -13.6 * eV, -3.4 * eV)

nA_nH = (boltzmann_H_n2 / (1 + boltzmann_H_n2)) * (nI_tot)

peak = np.max(nA_nH)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(T, nA_nH, label=r'$n_{\rm H\ I}^{(n=2)}/n_{H}$', color='r')

ax.set(
    xlabel='Temperature (K)',
    xscale='log',
    ylabel='Excited State Fraction',
    # title='Boltzmann Excitation Fraction for Hydrogen n=2'
)




#### Helium He I 4471 line, lower state n = 2 3P2


def boltzmann(T, g2, g1, deltaE):
    return g2/g1 * np.exp(-(deltaE) / (kb * T))

boltzmann_HeI_4471 = boltzmann(T, 1, 1, (20.096) * eV)

nB_nHe = (boltzmann_HeI_4471 / (1 + boltzmann_HeI_4471)) * (nI_nHe)

peakB = np.max(nB_nHe)
### Scale to peak A
peak_scale = peak / peakB
nB_nHe *= peak_scale


ax.plot(T, nB_nHe, label=r'$n_{\rm He\ I}^{(2^3P_2)}/n_{\rm He}$', color='g')
ax.set(
    xlabel='Temperature (K)',
    xscale='log',
    ylabel='Excited State Fraction',
    # title='Boltzmann Excitation Fraction for Helium He I 4471'
    ylim = (0, peak * 1.05)
)


### He II n = 9 -> n = 4, assume 2 level atom 4 - 1


heII_chi = 54.4 * eV
line_eV = 51 * eV

boltzmann_HeII = boltzmann(T, 1, 1, line_eV)


nC_nHeII = (boltzmann_HeII / (1 + boltzmann_HeII)) * (nII_nHe)
peakC = np.max(nC_nHeII)
peakC_scale = peak / peakC
nC_nHeII *= peakC_scale


ax.plot(T, nC_nHeII, label=r'$n_{\rm He \ II}^{(n=4)}/n_{\rm He}$', color='b')

T_Arange = [8000, 12000]
T_Brange = [14000, 22000]
T_Orange = [30000, 60000]

ax.fill_between(T_Arange, 0, peak * 1.05, color='r', alpha=0.1)
ax.fill_between(T_Brange, 0, peak * 1.05, color='g', alpha=0.1)
ax.fill_between(T_Orange, 0, peak * 1.05, color='b', alpha=0.1)

ax.text(8000, peak * 0.5, 'A-Type Star', color='r', fontsize=12)
ax.text(16000, peak * 0.6, 'B-Type Star', color='g', fontsize=12)
ax.text(40000, peak * 0.7, 'O-Type Star', color='b', fontsize=12)


ax.legend(frameon=False, fontsize=12)
plt.savefig('/Users/teddysmith/CU Boulder/1st Year/AMP/Final/ExcitedStates.pdf', dpi=300, bbox_inches='tight')
plt.show()