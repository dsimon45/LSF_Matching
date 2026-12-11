"""
Functions to build mock template and target spectra with non-Gaussian, wavelength dependent LSFs,
used to test the LSF matching (see examples/LSF_Matching_Example.ipynb).

convolve_variable_lsf : convolve a linearly spaced spectrum with a wavelength dependent GH-series LSF
target_spectrum       : apply a target LSF, log rebin, and convolve with a LOSVD
"""
import numpy as np
from scipy.interpolate import CubicSpline

from ppxf.ppxf import losvd_rfft
from ppxf.ppxf_util import convolve_gauss_hermite, log_rebin, interp

from lsf_match_util import c, fwhm_scale


def convolve_variable_lsf(x, y, sig_x, lsf_list, xout=None, oversample=10,velscale_ratio=1,cubic=1):
    """
    Function to convolve a linearly spaced spectrum with a wavelength dependent LSF 

    x = linearly spaced wavelength
    y = linearly spaced spectrum
    sig_x = wavelength dependent sigma (sigma = FWHM/2.355)
    lsf_list = GH series coeffients for the LSF [V, sigma, h3, h4, ...]

    This functions combines Varsmooth and Convolve_Gauss_hermite from the pPXF package
    """
    fwhm_factor = 2*np.sqrt(2*np.log(2)) #approx 2.355

    n_sigs = len(np.unique(sig_x))
    if n_sigs==1:
        dx = np.diff(x)
        assert np.all(np.isclose(
            dx[0], dx)), "`x` must be uniformly spaced, when `sig_x` is a scalar"
        n = len(x)
        sig_max = sig_x[0]*(n - 1)/(x[-1] - x[0])
        y_new = y.T
    else:
        assert len(x) == len(sig_x), "`x` and `sig_x` must have the same length"
            
        # Stretches spectrum to have equal sigma in the new coordinate
        sig = sig_x/np.gradient(x)
        sig = sig.clip(0.1)   # Clip to >=0.1 pixels
        sig_max = np.max(sig)*oversample
        xs = np.cumsum(sig_max/sig)
        n = int(np.ceil(xs[-1] - xs[0]))
        x_new = np.linspace(xs[0], xs[-1], n)
        #y_new = interp(x_new, xs, y.T)
        if cubic:
            y_new = CubicSpline(xs, y.T)(x_new)
        else:
            y_new = interp(x_new, xs, y.T)

    #Take FFT of template spectrum
    npad = 2**int(np.ceil(np.log2(n)))
    templates_rfft = np.fft.rfft(y_new, npad)

    #Set the LSF shape to have a sigma of sig_max
    lsf_list = fwhm_scale(sig_max*fwhm_factor,lsf_list)
    
    # Generate FFT of GH series
    lvd_rfft = losvd_rfft(lsf_list, 1, lsf_list.shape, templates_rfft.shape[0],
                          1, 0, velscale_ratio, 0)

    yout = np.fft.irfft(templates_rfft*lvd_rfft[:, 0,0], npad)[..., :n]

    if n_sigs != 1:
        if xout is not None:
            xs = np.interp(xout, x, xs)  # xs is 1-dim
        if cubic:
            yout = CubicSpline(x_new, yout)(xs)
        else:
            yout = interp(xs, x_new, yout)

    return yout.T


    
def target_spectrum(lam,template,sigma_lsf,klist_lsf,klist_losvd,lam_range=[4800,8950],cubic=1):
    """
    This function generates the target spectrum from an original ideal, linearly spaced spectrum

    lam = linearly spaced wavelength
    template = linearly spaced spectrum
    sigma_lsf = wavelength dependent sigma (sigma = FWHM/2.355)
    klist_lsf = GH series coeffients for the LSF [V, sigma, h3, h4, ...]
    klist_losvd = GH series coeffients for the LOSVD [V, sigma, h3, h4, ...]
    """
    #perform wavelength dependent convolution
    lsf_spec = convolve_variable_lsf(lam, template, sigma_lsf, klist_lsf,oversample=10,cubic=cubic)

    #log rebin
    velscale = c*np.log(lam[-1]/lam[-2])
    template,lam,_ = log_rebin(lam,lsf_spec,velscale=velscale)
    lam = np.exp(lam)

    #Perform GH Convolution
    template = convolve_gauss_hermite(template, velscale, klist_losvd, template.size)

    #cut to muse region
    lam_ind = np.logical_and(lam>=lam_range[0],lam<=lam_range[1])
    lam = lam[lam_ind]
    template = template[lam_ind]
    
    return lam,template
