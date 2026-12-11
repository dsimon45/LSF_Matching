"""
LSF matching of template spectra to target spectra with non-Gaussian, wavelength dependent LSFs.

Main functions
--------------
lsf_match       : match the LSF of template spectra to a target LSF (GH series shapes, varying widths)
                  and log rebin, ready for pPXF
lsf_match_wave  : as lsf_match, with LSF shapes and widths given as functions of wavelength
varsmooth_hann  : Hann-window replacement for ppxf.ppxf_util.varsmooth(x, y, sig_x)

Helpers to build test spectra: convolve_variable_lsf, target_spectrum
GH-series LSF utilities: losvd, lsf_fwhm, fwhm_scale

LSFs are described by Gauss-Hermite series parameters klist = [V, sigma, h3, h4, ...] in wavelength units.
"""
import numpy as np
from scipy import special
from scipy.special import factorial, factorial2
from scipy.optimize import root_scalar
from scipy.interpolate import CubicSpline

from ppxf.ppxf import losvd_rfft
from ppxf.ppxf_util import convolve_gauss_hermite, log_rebin, interp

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


def losvd_rfft_multi(klists, nl):
    """
    Vectorized ppxf losvd_rfft for a single kinematic component: analytic rfft of the GH series
    for many parameter sets at once.

    klists = GH parameters [V,sigma,h3,h4,...] in pixels, shape (nsets, nmom)
    nl = number of rfft frequencies
    Returns array of shape (nsets, nl)
    """
    klists = np.atleast_2d(klists)
    vel, sig = klists[:, 0], klists[:, 1]
    w = np.pi*sig[:, None]*np.linspace(0, 1, nl)
    ft = np.exp(1j*(vel/sig)[:, None]*w - 0.5*w**2)

    mom = klists.shape[1]
    if mom > 2:
        n = np.arange(3, mom + 1)
        nrm = np.sqrt(special.factorial(n)*2**n)
        coeff = np.zeros((mom + 1, klists.shape[0]), dtype=complex)
        coeff[0] = 1
        coeff[3:] = (1j**n/nrm)[:, None]*klists[:, 2:].T
        ft *= np.polynomial.hermite.hermval(w.T, coeff, tensor=False).T

    return np.conj(ft)


def optimal_convolution_fft_multi(lam, nl, klists_target, klists_template):
    """
    Vectorized optimal_convolution_fft: Wiener-regularised matching kernels in Fourier space
    for many (target, template) LSF pairs at once. Does not modify its inputs.

    klists_target, klists_template = GH parameters in wavelength units, shape (nsets, nmom)
    Returns array of shape (nsets, nl)
    """
    dx = np.diff(lam)[0]
    klists_target   = np.array(klists_target,   dtype=float, ndmin=2)
    klists_template = np.array(klists_template, dtype=float, ndmin=2)
    klists_target[:, :2]   /= dx
    klists_template[:, :2] /= dx
    ft_target   = losvd_rfft_multi(klists_target,   nl)
    ft_template = losvd_rfft_multi(klists_template, nl)

    eps = 1e-12*np.max(np.abs(ft_template), axis=1, keepdims=True)
    return (np.conj(ft_template)*ft_target)/(np.abs(ft_template)**2 + eps)


def _hann_block_centres(N, block_size, overlap=0.5):
    """
    Pixel centres and [i0, i1) extents of the Hann blocks used by nonstationary_convolve
    """
    step = int(block_size * (1 - overlap))
    centres = np.arange(0, N, step)
    i0 = np.maximum(0, centres - block_size//2)
    i1 = np.minimum(N, centres + block_size//2)

    return centres, i0, i1


def _hann_block_convolve(lam, templates, klists_target, klists_template, block_size, overlap=0.5, max_bytes=2**27):
    """
    Core of the vectorized Hann-block matching convolution.

    lam = linearly spaced template spectrum wavelength, shape (N,)
    templates = linearly spaced template spectra, shape (n, N)
    klists_target, klists_template = GH parameters of the target/template LSF for each block,
                                     shape (nblocks, nmom), in wavelength units
    max_bytes = approximate memory limit for the working arrays of one slab of pixels

    As in nonstationary_convolve, each block uses a circular convolution of length
    npad = 2**ceil(log2(N)), and the same matching kernel is applied to the windowed templates
    and to the window (normalisation).

    Rather than looping over blocks, the Hann weights are folded into the kernels: pixel i gets
    the combined kernel c_i = sum_b win_b[i] k_b, so that
        result[:, j] = sum_i templates[:, i] c_i[(j - i) mod npad]
        norm[j]      = sum_i c_i[(j - i) mod npad]
    This is evaluated for slabs of pixels at a time (to bound memory) as one matrix product per slab.
    Returns an array of shape (n, N)
    """
    N = lam.size
    npad = 2**int(np.ceil(np.log2(N)))
    nrfft = npad//2 + 1
    centres, i0, i1 = _hann_block_centres(N, block_size, overlap)
    width = i1 - i0

    #slab of pixels whose (S, 2*npad) working arrays fit in max_bytes
    S = int(np.clip(max_bytes//(16*npad), 1, N))

    result = np.zeros(templates.shape)
    norm = np.zeros(N)

    for a in range(0, N, S):
        pix = np.arange(a, min(a + S, N))

        #blocks overlapping this slab, and their kernels
        bsel = np.nonzero((i0 < pix[-1] + 1) & (i1 > a))[0]
        H = optimal_convolution_fft_multi(lam, nrfft, klists_target[bsel], klists_template[bsel])
        kernels = np.fft.irfft(H, npad, axis=-1)

        #Hann weight of block b at pixel i (same formula as np.hanning), zero outside the block
        M = width[bsel][None, :]
        r = pix[:, None] - i0[bsel][None, :]
        with np.errstate(divide='ignore', invalid='ignore'):
            hann = np.where(M == 1, 1.0, 0.5 + 0.5*np.cos(np.pi*(2*r + 1 - M)/(M - 1)))
        W = np.where((r >= 0) & (r < M), hann, 0.0)

        #combined kernel per pixel, rolled so that row s is indexed by (j - s) mod npad
        C = np.roll(W @ kernels, a, axis=1)

        #circulant view: K[s, j] = C[s, (j - s) mod npad] for j in 0..N-1, without copying
        CC = np.concatenate([C, C], axis=1)
        st = CC.strides
        K = np.lib.stride_tricks.as_strided(CC[:, npad:], shape=(pix.size, N), strides=(st[0] - st[1], st[1]), writeable=False)

        result += templates[:, pix] @ K
        norm += K.sum(axis=0)

    return result/norm


def _log_rebin_cut(lam, spectra, velscale, lam_range=(4700, 9100)):
    """
    Log rebin spectra of shape (n, N) and cut to lam_range
    """
    #log rebin (ppxf wants wavelength along axis 0)
    spectra,lam,_ = log_rebin(lam,spectra.T,velscale=velscale)
    lam = np.exp(lam)
    spectra = spectra.T

    lam_ind = np.logical_and(lam>=lam_range[0],lam<=lam_range[1])

    return lam[lam_ind], spectra[:, lam_ind]


def nonstationary_convolve(lam, templates, klist_target, klist_template, sigma_target, sigma_template, block_size, overlap=0.5):
    """
    Convolves templates with the kernel that matches klist_template to klist_target, with the
    LSF widths varying with wavelength. Each Hann window uses the widths at its central wavelength.

    lam = linearly spaced template spectrum wavelength, shape (N,)
    templates = linearly spaced template spectra, shape (N,) or (n, N)
    klist_target   = target LSF GH series parameters [V,sigma,h3,h4,...]
    klist_template = template LSF GH series parameters [V,sigma,h3,h4,...]
    sigma_target   = wavelength dependent sigma of the target spectrum   (sigma = FWHM/2.355)
    sigma_template = wavelength dependent sigma of the template spectrum (sigma = FWHM/2.355)
    block_size = number of samples per Hann window
    overlap    = fractional overlap between blocks (0.5 = 50%)

    Returns an array with the same shape as templates.
    """
    templates = np.asarray(templates, dtype=float)
    single = templates.ndim == 1
    templates = np.atleast_2d(templates)

    centres, _, _ = _hann_block_centres(lam.size, block_size, overlap)

    target_fwhm = lsf_fwhm(klist_target)
    template_fwhm = lsf_fwhm(klist_template)

    template_fwhm_vary = fwhm_factor*np.interp(lam[centres],lam,sigma_template)
    target_fwhm_vary   = fwhm_factor*np.interp(lam[centres],lam,sigma_target)

    klists_target   = np.tile(np.asarray(klist_target,   dtype=float), (centres.size, 1))
    klists_template = np.tile(np.asarray(klist_template, dtype=float), (centres.size, 1))
    klists_target[:, 1]   *= target_fwhm_vary/target_fwhm
    klists_template[:, 1] *= template_fwhm_vary/template_fwhm

    result = _hann_block_convolve(lam, templates, klists_target, klists_template, block_size, overlap)

    return result[0] if single else result


def lsf_match(lam,templates,template_lsf_sigma,target_lsf_sigma,klist_template,klist_target,velscale=1,block=5,lam_range=(4700,9100)):
    """
    Main function: matches the LSF of the template spectra to that of the target, then log rebins.

    lam = linearly spaced template spectrum wavelength
    templates = linearly spaced template spectra, shape (N,) or (n, N) with N = lam.size
    template_lsf_sigma = wavelength dependent sigma of the template spectrum (sigma = FWHM/2.355)
    target_lsf_sigma   = wavelength dependent sigma of the target spectrum   (sigma = FWHM/2.355)
    klist_template = template LSF GH series parameters [V,sigma,h3,h4,...]
    klist_target   = target LSF GH series parameters [V,sigma,h3,h4,...]

    velscale = pPXF velscale = c*ln(Delta Lambda) (logarthmically binned lambda)
    block = width of the Hann window in pixels
    lam_range = wavelength range kept after log rebinning
    Returns lam (log-rebinned, cut) and templates with shape (lam.size,) or (n, lam.size)
    """
    templates = np.asarray(templates, dtype=float)
    single = templates.ndim == 1

    lsf_spec = nonstationary_convolve(lam, np.atleast_2d(templates), klist_target, klist_template, target_lsf_sigma, template_lsf_sigma, block, overlap=0.5)
    lam, templates = _log_rebin_cut(lam, lsf_spec, velscale, lam_range)

    return lam, (templates[0] if single else templates)


def _klists_at(klist_func, waves):
    """
    Evaluate a vectorized klist function at waves, returning GH parameters of shape (nwave, nmom)
    """
    klists = np.asarray(klist_func(waves), dtype=float)
    if klists.ndim != 2:
        raise ValueError(f"klist function must return a 2D array, got shape {klists.shape}")
    if klists.shape[0] != waves.size:
        if klists.shape[1] != waves.size:
            raise ValueError(f"klist function returned shape {klists.shape} for {waves.size} wavelengths")
        klists = klists.T

    return klists


def nonstationary_convolve_wave(lam, templates, klist_target, klist_template, block_size=5, overlap=0.5):
    """
    Hann-block matching convolution with wavelength dependent LSF shapes.

    lam = linearly spaced template spectrum wavelength, shape (N,)
    templates = linearly spaced template spectra, shape (N,) or (n, N)
    klist_target   = vectorized function waves -> target LSF GH parameters [V,sigma,h3,h4,...] (wavelength units)
    klist_template = vectorized function waves -> template LSF GH parameters [V,sigma,h3,h4,...] (wavelength units)
                     each takes an array of nwave wavelengths and returns shape (nwave, nmom) or (nmom, nwave)
    block_size = number of samples per Hann window
    overlap    = fractional overlap between blocks (0.5 = 50%)

    Each function is called once, on the central wavelengths of all Hann windows, and each block
    is convolved with the matching kernel between the two LSFs at its centre.
    Returns an array with the same shape as templates.
    """
    templates = np.asarray(templates, dtype=float)
    single = templates.ndim == 1
    templates = np.atleast_2d(templates)

    centres, _, _ = _hann_block_centres(lam.size, block_size, overlap)

    klists_target   = _klists_at(klist_target,   lam[centres])
    klists_template = _klists_at(klist_template, lam[centres])

    result = _hann_block_convolve(lam, templates, klists_target, klists_template, block_size, overlap)

    return result[0] if single else result


def lsf_match_wave(lam,templates,klist_template,klist_target,velscale=1,block=5,lam_range=(4700,9100)):
    """
    As lsf_match, but with LSFs (shape and width) given as functions of wavelength.

    lam = linearly spaced template spectrum wavelength
    templates = linearly spaced template spectra, shape (N,) or (n, N) with N = lam.size
    klist_template = vectorized function waves -> template LSF GH parameters [V,sigma,h3,h4,...] (wavelength units)
    klist_target   = vectorized function waves -> target LSF GH parameters [V,sigma,h3,h4,...] (wavelength units)
                     (see nonstationary_convolve_wave for the expected output shape)

    velscale = pPXF velscale = c*ln(Delta Lambda) (logarthmically binned lambda)
    block = width of the Hann window in pixels
    lam_range = wavelength range kept after log rebinning
    Returns lam (log-rebinned, cut) and templates with shape (lam.size,) or (n, lam.size)
    """
    templates = np.asarray(templates, dtype=float)
    single = templates.ndim == 1

    lsf_spec = nonstationary_convolve_wave(lam, np.atleast_2d(templates), klist_target, klist_template, block, overlap=0.5)
    lam, templates = _log_rebin_cut(lam, lsf_spec, velscale, lam_range)

    return lam, (templates[0] if single else templates)


def varsmooth_hann(x, y, sig_x, block=5):
    """
    Replacement for ppxf.ppxf_util.varsmooth(x, y, sig_x) using the Hann-block convolution.

    x = uniformly spaced coordinates of the input signal y
    y = input signal with shape (N, ...), first axis along x, other axes index independent signals
    sig_x = Gaussian sigma (same units as x), scalar or array with the shape of x.
            Widths below 0.1 pixel are treated as 0.1 pixel; identically zero widths return
            y unchanged (as in varsmooth)
    block = width of the Hann window in pixels

    y is convolved with a Gaussian whose sigma is sig_x evaluated at the centre of each Hann window
    (Gaussian target LSF, delta-function template LSF).
    Unlike varsmooth (reflective boundaries), the convolution is circular over the padded
    FFT length, so results differ within a few kernel widths of the ends of x.
    Returns the convolved signal with the same shape as y.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    sigma = np.asarray(sig_x, dtype=float)
    assert x.ndim == 1 and y.ndim >= 1 and y.shape[0] == x.size, "y must have shape (len(x), ...)"
    assert sigma.ndim == 0 or sigma.shape == x.shape, "sig_x must be scalar or have the same shape as x"
    dx = np.diff(x)
    assert np.allclose(dx, dx[0]), "x must be uniformly spaced"
    sigma = np.broadcast_to(sigma, x.shape)

    if np.all(sigma == 0):
        return y.copy()

    sigma = np.maximum(sigma, 0.1*dx[0])
    #delta-function template: a negligibly narrow Gaussian, whose Fourier transform is 1 to machine precision
    delta_sigma = 1e-8*dx[0]

    def klist_target(waves):
        return np.column_stack([np.zeros(waves.size), np.interp(waves, x, sigma)])

    def klist_template(waves):
        return np.column_stack([np.zeros(waves.size), np.full(waves.size, delta_sigma)])

    spectra = y.reshape(x.size, -1).T  #(n, N)
    conv = nonstationary_convolve_wave(x, spectra, klist_target, klist_template, block_size=block)

    return conv.T.reshape(y.shape)
