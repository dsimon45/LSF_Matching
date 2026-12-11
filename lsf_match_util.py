"""
Utilities for LSFs described by Gauss-Hermite series klist = [V, sigma, h3, h4, ...] (wavelength units).

losvd       : evaluate the GH series
lsf_fwhm    : FWHM of a GH-series LSF
fwhm_scale  : rescale a GH-series LSF to a given FWHM
klist_function : build the klist function lsf_match needs for an LSF of fixed shape and varying FWHM
"""
import numpy as np
from scipy import special
from scipy.special import factorial, factorial2
from scipy.optimize import root_scalar

c = 299792.458
fwhm_factor = 2*np.sqrt(2*np.log(2)) #approx 2.355


def losvd_norm(pars):
    """
    Normalisation term of the GH series
    """
    herm = pars[3::2] #grab only the even moments since others are zero
    m = (np.arange(len(herm))+2)*2
    
    return 1 + np.sum(herm*factorial2(m-1)/np.sqrt(factorial(m)))

def losvd(v,pars):
    """
    GH series with parameters pars evaluated at v
    """
    V,sigma = pars[:2]
    mom = len(pars)
    n=np.arange(3,mom+1)
    nrm = np.sqrt(special.factorial(n)*2**n)
    coeff = np.append([1,0,0],pars[2:]/nrm)
    y = (v-V)/sigma
    hseries = np.polynomial.hermite.hermval(y,coeff)
    
    out = np.exp(-y**2/2)/(np.sqrt(2*np.pi)*sigma)*hseries
    out = np.atleast_1d(out)
        
    norm = losvd_norm(pars)
    
    return out/norm
    
def lsf_fwhm(klist):
    """
    klist is the terms in the GH series for the LSF [V,sigma,h3,h4,...]
    """
    sig = klist[1]
    v = np.linspace(-10*sig,10*sig,1001)
    los = losvd(v,klist)

    mlos = np.max(los)
    ind = np.argmax(los)
    vmid = v[ind]

    def root(v):
        return losvd(np.atleast_1d(v),klist)[0]-mlos/2

    sol1 = root_scalar(root, bracket=[v[0], vmid], method='brentq')
    sol2 = root_scalar(root, bracket=[vmid,  v[-1]], method='brentq')

    return sol2.root - sol1.root

def fwhm_scale(fwhm,klist):
    """
    scale GH series LSF klist so it has desired fwhm
    """

    klist_c = klist.copy()
    fwhm1 = lsf_fwhm(klist_c)
    
    klist_c[1] *= fwhm/fwhm1

    return klist_c


def klist_function(lam, klist, sigma):
    """
    Vectorized function waves -> GH parameters, for use with lsf_match, describing an LSF with the
    fixed shape of klist whose FWHM varies with wavelength as 2.355*sigma.

    lam   = wavelengths at which sigma is given
    klist = GH series parameters [V,sigma,h3,h4,...] giving the LSF shape
    sigma = LSF width at each lam, as sigma = FWHM/2.355 (a scalar for a constant width)

    The returned function stretches klist so that its FWHM is 2.355*sigma(wave) (interpolated in lam).
    For a non-Gaussian shape the returned GH sigma parameter is therefore not equal to sigma(wave).
    """
    klist = np.asarray(klist, dtype=float)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), np.shape(lam))
    klist_fwhm = lsf_fwhm(klist)

    def klist_at(waves):
        waves = np.atleast_1d(waves)
        klists = np.tile(klist, (waves.size, 1))
        klists[:, 1] *= fwhm_factor*np.interp(waves, lam, sigma)/klist_fwhm
        return klists

    return klist_at
