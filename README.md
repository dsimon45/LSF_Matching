# Overview
This repository provides code and example notebooks showing how to match the (non-Gaussian) LSF of a template spectrum to the LSF of a target spectrum using the algorithm described in [Simon (2026)](https://scixplorer.org/abs/2026OJAp....968763S/abstract).

Very happy to receive comments or questions on the code.

# Contents
* `lsf_match.py` - the main functions:
  * `lsf_match` - convolves one or many template spectra so that their LSF matches a target LSF, with the LSF shapes and widths (Gauss-Hermite series) free to vary with wavelength. Like `varsmooth`, it only convolves: the output is on the input linear grid.
  * `varsmooth_hann` - a replacement for `ppxf.ppxf_util.varsmooth(x, y, sig_x)` using the same Hann-window method, for Gaussian smoothing with a wavelength dependent width.
* `lsf_match_util.py` - utilities for Gauss-Hermite LSFs (`losvd`, `lsf_fwhm`, `fwhm_scale`, and `klist_function` to describe an LSF of fixed shape and varying width for `lsf_match`) and constants (`c`, `fwhm_factor`).
* `mock_spectra.py` - functions to build mock template and target spectra for testing (`convolve_variable_lsf`, `target_spectrum`).
* `examples/LSF_Matching_Example.ipynb` - matches a MARCS template with a boxy LSF to a target with a winged LSF and checks the kinematics recovered by pPXF.
* `examples/varsmooth_vs_varsmooth_hann.ipynb` - compares `varsmooth_hann` with pPXF's `varsmooth` on the MARCS spectrum, for constant, smoothly varying and discontinuous widths.
* `examples/MARCS_template.npz` - the MARCS template spectrum used in the examples.

The example notebooks import the modules from the repository root, so run them from inside `examples/`.

# Usage
The modules in the repository root (`lsf_match.py`, `lsf_match_util.py`, `mock_spectra.py`) need to be importable, e.g. by adding the repository to your Python path. Requires `numpy`, `scipy` and `ppxf`.

## `lsf_match`: matching non-Gaussian LSFs
`lsf_match` convolves template spectra so that their LSF matches the LSF of the target (e.g. galaxy) spectrum, when the LSFs are not Gaussian. Each LSF is given as a vectorized function of wavelength that returns its Gauss-Hermite parameters `[V, sigma, h3, h4, ...]` (in Angstroms) for an array of wavelengths, so both the shape and the width of each LSF can vary with wavelength. Like `varsmooth`, it only convolves: the output has the same shape as `templates` and is on the same linear wavelength grid.

The most common case is an LSF with a fixed shape whose resolution varies with wavelength. `klist_function` builds the function for this from a GH series `klist` giving the shape and an array `sigma` giving the width (sigma = FWHM/2.355, in Angstroms):

```python
from lsf_match import lsf_match
from lsf_match_util import klist_function

lsf_template = klist_function(lam_lin, klist_template, sigma_template)
lsf_target   = klist_function(lam_lin, klist_target,   sigma_target)

templates_matched = lsf_match(lam_lin, templates, lsf_template, lsf_target)
```
`lam_lin` must be linearly sampled, and as in `varsmooth` the first axis of `templates` is wavelength, so it can be a single spectrum or an array of shape `(n_pixels, n_templates)`.

To let the LSF shape change with wavelength as well, pass your own functions instead. Each should take an array of wavelengths and return an array of GH parameters of shape `(n_wavelengths, n_moments)`. Note that `sigma` in the GH parameters is the series' own width parameter, which for a non-Gaussian shape is not FWHM/2.355 (`klist_function` takes care of this conversion). See `examples/LSF_Matching_Example.ipynb` for a full example, including a pPXF fit.

## `varsmooth_hann`: drop-in replacement for pPXF's `varsmooth`
If your LSFs are Gaussian, `varsmooth_hann` takes the same `x`, `y` and `sig_x` arguments as `ppxf.ppxf_util.varsmooth` and returns an array with the same shape as `y`, so it can replace it directly. For example, to broaden templates to the resolution of the galaxy spectrum:

```python
import numpy as np
from lsf_match import varsmooth_hann   # instead of: from ppxf.ppxf_util import varsmooth

sigma_diff = np.sqrt(sigma_gal**2 - sigma_temp**2)       # sigma (not FWHM) in Angstroms, per pixel
templates = varsmooth_hann(lam_temp, templates, sigma_diff)  # instead of: varsmooth(lam_temp, templates, sigma_diff)
```
For a constant `sig_x` the result agrees with `varsmooth` to rounding error; for a wavelength dependent `sig_x` it is more accurate (see `examples/varsmooth_vs_varsmooth_hann.ipynb`). Differences from `varsmooth`:
* `x` must be uniformly spaced (linear wavelength), and the `xout` and `oversample` keywords are not available;
* the optional `block` keyword (default 5) sets the width of the Hann windows in pixels;
* the ends of the spectrum are treated differently, so results differ within a few kernel widths of the edges;
* it is considerably slower.

# Citation
If you use this code in your research, please cite [Simon (2026), The Open Journal of Astrophysics](https://scixplorer.org/abs/2026OJAp....968763S/abstract), which describes the method.

If you also use the functions in `mock_spectra.py`, please additionally cite [Cappellari (2017), MNRAS, 466, 798](https://ui.adsabs.harvard.edu/abs/2017MNRAS.466..798C), as they are built on pPXF's analytic Fourier transform of the Gauss-Hermite LOSVD from that paper.
