import sys
import numpy as np
from astropy.table import Table
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits

### Settings and path
master_path = (sys.argv[1] if len(sys.argv) > 1 else 
               '/Volumes/Research/COSMOS-Web/COSMOSWeb_mastercatalog_v1.1.fits')

m_lim = 10.0
color_cut = 1.5
cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

### Read in the master catalog
mfile = fits.open(master_path)
phot = Table(mfile[1].data)
phys = Table(mfile[2].data)
del mfile ## free memory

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


parent = condition_clean & (phys['mass_med'] >= m_lim)
color = phot['mag_auto_f277w'] - phot['mag_auto_f444w']
is_ero = np.asarray(color > color_cut)[parent]

masses = phys['mass_med'][parent] ## Log Msun
m_lo = phys['mass_l68'][parent]
m_hi = phys['mass_u68'][parent]
ra = phot['ra'][parent]
dec = phot['dec'][parent]
ID = phot['id'][parent]
ID_str = np.asarray(['COSMOS-' + str(x) for x in ID])

flux_f277w = phot['mag_auto_f277w'][parent]

zphot = phys['zpdf_med'][parent]

### Has zspec if phot['id_specz_khostovan25'] is not nan or None
has_zspec = ~np.isnan(phot['id_specz_khostovan25'][parent]) & (phot['id_specz_khostovan25'][parent] != 0)
specz = phys['zfinal'][parent][has_zspec]

### Has miri if phot['snr_f770w'] is not nan or None
has_miri = ~np.isnan(phot['snr_f770w'][parent]) & (phot['snr_f770w'][parent] != 0)

print(masses)
exit()



