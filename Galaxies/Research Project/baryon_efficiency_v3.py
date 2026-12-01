import sys
import numpy as np
from astropy.table import Table
from astropy.io import fits
from matplotlib import pyplot as plt
from scipy.integrate import cumulative_trapezoid
from astropy.cosmology import FlatLambdaCDM

from colossus.cosmology import cosmology
from colossus.lss import mass_function



### Test case
## Definisiotns
zmin = 6.0
zmax = 7.0
eps = 0.14 # test case for eps observed
f_baryon = 0.16 # baryon fraction

survey_area = 0.54 #deg^2
m_lim = 10.0 # log(Mstar / Msun)

cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

### Open survey file
MASTER_PATH = (sys.argv[1] if len(sys.argv) > 1
               else '/Volumes/Research/COSMOS-Web/COSMOSWeb_mastercatalog_v1.1.fits')
mfile = fits.open(MASTER_PATH)
phot = Table(mfile[1].data)
phys = Table(mfile[2].data)

condition_clean = np.logical_and.reduce((
    phot['warn_flag'] == 0,                       # No warning flag
    np.abs(phot['mag_auto_f444w']) < 30,          # Remove very faint objects
    np.abs(phot['mag_auto_f277w']) < 30,
    phot['flag_star_hsc'] == 0,                   # Remove objects in HSC star mask area
    phot['flux_auto_f277w'] > 0,                  # Remove objects with negative flux
    phot['flux_auto_f444w'] > 0,
    phys['chi_star'] > 10.0,
    np.abs(phys['zfinal'] - phys['zpdf_l68']) < 1.0,
    phot['snr_f277w'] > 5,
    phot['snr_f444w'] > 5,
))

parent = condition_clean & (phys['mass_med'] >= 10.0)

## physical propreties

# Mass
mass = phys['mass_med'][parent]
m_hi = phys['mass_u68'][parent]
m_lo = phys['mass_l68'][parent]

## zs
z = phys['zfinal'][parent]
z_hi = phys['zpdf_u68'][parent]
z_lo = phys['zpdf_l68'][parent]


# Find shell volume
dmin, dmax = cosmo.comoving_distance(zmin).value, cosmo.comoving_distance(zmax).value
omega = survey_area * (np.pi / 180)**2 ## str
shell_vol = omega / 3.0 * (dmax**3 - dmin**3) ## Mpc^3

### Find number of galaxies above mass limit in bin from test casne z range
counts = []
counts_hi = []
counts_lo = []


for i in range(len(z)):
    in_bin = (z[i] >= zmin) & (z[i] < zmax) & (mass[i] >= 10.0)
    in_hi = (z[i] >= zmin) & (z[i] < zmax) & (m_hi[i] >= 10.0)
    in_lo = (z[i] >= zmin) & (z[i] < zmax) & (m_lo[i] >= 10.0)
    if in_bin:
        counts.append(1)
    if in_hi:
        counts_hi.append(1)
    if in_lo:
        counts_lo.append(1)
    

density = np.sum(counts) / shell_vol
density_hi = np.sum(counts_hi) / shell_vol
density_lo = np.sum(counts_lo) / shell_vol


#### Theoretical density
cosmology.setCosmology('planck18')
h_hmf = cosmology.getCurrent().h
ln_m = np.linspace(8, 13, 1000) # ln(mhalo / h)


z_med = (zmin + zmax) / 2.0

## Calculate n(>MHalo) on ln_m grid at z _med
dndlnM = mass_function.massFunction(
    np.exp(ln_m), z_med, mdef = 'vir', model = 'rodriguezpuebla16',
    q_in = 'M',
    q_out = 'dndlnM'
)
# integrate from the high-mass end downwards
n_above = -cumulative_trapezoid(dndlnM, ln_m, initial = 0.0)
mh_min = 10 ** m_lim / (eps * f_baryon) # minimum halo mass corresponding to the stellar mass limit
ln_mh = np.log(mh_min * h_hmf) # Msun/h

theor_density = np.interp(ln_mh, ln_m, n_above) * h_hmf**3 # Mpc^-3








