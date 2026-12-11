"""
LSF matching of template spectra to target spectra with non-Gaussian, wavelength dependent LSFs.

lsf_match       : convolve template spectra so their LSF matches a target LSF (GH series shapes,
                  wavelength dependent widths). Output is on the input linear grid; log rebin it for pPXF
lsf_match_wave  : as lsf_match, with LSF shapes and widths given as functions of wavelength
varsmooth_hann  : Hann-window replacement for ppxf.ppxf_util.varsmooth(x, y, sig_x)

As in varsmooth, spectra have wavelength along the first axis: shape (N, ...).
LSFs are described by Gauss-Hermite series parameters klist = [V, sigma, h3, h4, ...] in wavelength units.
GH-series utilities are in lsf_match_util.py; functions to build mock spectra are in mock_spectra.py.
"""
import numpy as np
from scipy import special

from lsf_match_util import fwhm_factor, lsf_fwhm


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


def nonstationary_convolve(lam, templates, klist_target, klist_template, sigma_target, sigma_template, block_size, overlap=0.5):
    """
    Convolves templates with the kernel that matches klist_template to klist_target, with the
    LSF widths varying with wavelength. Each Hann window uses the widths at its central wavelength.

    lam = linearly spaced template spectrum wavelength, shape (N,)
    templates = linearly spaced template spectra, shape (N, ...): first axis along lam,
                other axes index independent spectra (as in varsmooth)
    klist_target   = target LSF GH series parameters [V,sigma,h3,h4,...]
    klist_template = template LSF GH series parameters [V,sigma,h3,h4,...]
    sigma_target   = wavelength dependent sigma of the target spectrum   (sigma = FWHM/2.355)
    sigma_template = wavelength dependent sigma of the template spectrum (sigma = FWHM/2.355)
    block_size = number of samples per Hann window
    overlap    = fractional overlap between blocks (0.5 = 50%)

    Returns an array with the same shape as templates.
    """
    templates = np.asarray(templates, dtype=float)
    assert templates.ndim >= 1 and templates.shape[0] == lam.size, "templates must have shape (len(lam), ...)"
    spectra = templates.reshape(lam.size, -1).T  #(n, N) for the block convolution

    centres, _, _ = _hann_block_centres(lam.size, block_size, overlap)

    target_fwhm = lsf_fwhm(klist_target)
    template_fwhm = lsf_fwhm(klist_template)

    template_fwhm_vary = fwhm_factor*np.interp(lam[centres],lam,sigma_template)
    target_fwhm_vary   = fwhm_factor*np.interp(lam[centres],lam,sigma_target)

    klists_target   = np.tile(np.asarray(klist_target,   dtype=float), (centres.size, 1))
    klists_template = np.tile(np.asarray(klist_template, dtype=float), (centres.size, 1))
    klists_target[:, 1]   *= target_fwhm_vary/target_fwhm
    klists_template[:, 1] *= template_fwhm_vary/template_fwhm

    result = _hann_block_convolve(lam, spectra, klists_target, klists_template, block_size, overlap)

    return result.T.reshape(templates.shape)


def lsf_match(lam,templates,template_lsf_sigma,target_lsf_sigma,klist_template,klist_target,block=5):
    """
    Main function: convolves the template spectra so that their LSF matches that of the target.

    lam = linearly spaced template spectrum wavelength
    templates = linearly spaced template spectra, shape (N, ...): first axis along lam,
                other axes index independent spectra (as in varsmooth)
    template_lsf_sigma = wavelength dependent sigma of the template spectrum (sigma = FWHM/2.355)
    target_lsf_sigma   = wavelength dependent sigma of the target spectrum   (sigma = FWHM/2.355)
    klist_template = template LSF GH series parameters [V,sigma,h3,h4,...]
    klist_target   = target LSF GH series parameters [V,sigma,h3,h4,...]
    block = width of the Hann window in pixels

    Returns the matched templates on the input grid lam, with the same shape as templates.
    For pPXF, log rebin the result (e.g. with ppxf.ppxf_util.log_rebin).
    """
    return nonstationary_convolve(lam, templates, klist_target, klist_template, target_lsf_sigma, template_lsf_sigma, block, overlap=0.5)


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
    templates = linearly spaced template spectra, shape (N, ...): first axis along lam,
                other axes index independent spectra (as in varsmooth)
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
    assert templates.ndim >= 1 and templates.shape[0] == lam.size, "templates must have shape (len(lam), ...)"
    spectra = templates.reshape(lam.size, -1).T  #(n, N) for the block convolution

    centres, _, _ = _hann_block_centres(lam.size, block_size, overlap)

    klists_target   = _klists_at(klist_target,   lam[centres])
    klists_template = _klists_at(klist_template, lam[centres])

    result = _hann_block_convolve(lam, spectra, klists_target, klists_template, block_size, overlap)

    return result.T.reshape(templates.shape)


def lsf_match_wave(lam,templates,klist_template,klist_target,block=5):
    """
    As lsf_match, but with LSFs (shape and width) given as functions of wavelength.

    lam = linearly spaced template spectrum wavelength
    templates = linearly spaced template spectra, shape (N, ...): first axis along lam,
                other axes index independent spectra (as in varsmooth)
    klist_template = vectorized function waves -> template LSF GH parameters [V,sigma,h3,h4,...] (wavelength units)
    klist_target   = vectorized function waves -> target LSF GH parameters [V,sigma,h3,h4,...] (wavelength units)
                     (see nonstationary_convolve_wave for the expected output shape)
    block = width of the Hann window in pixels

    Returns the matched templates on the input grid lam, with the same shape as templates.
    """
    return nonstationary_convolve_wave(lam, templates, klist_target, klist_template, block, overlap=0.5)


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

    return nonstationary_convolve_wave(x, y, klist_target, klist_template, block_size=block)
