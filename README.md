# Overview
This repository provides code and example notebooks showing how to match the (non-Gaussian) LSF of a template spectrum to the LSF of a target spectrum using the algorithm described in [Simon (2026)](https://scixplorer.org/abs/2026OJAp....968763S/abstract).

Very happy to receive comments or questions on the code.

# Contents
* `lsf_match.py` - the main functions:
  * `lsf_match` - convolves one or many template spectra so that their LSF matches a target LSF (Gauss-Hermite LSF shapes, wavelength dependent widths). Like `varsmooth`, it only convolves: the output is on the input linear grid.
  * `lsf_match_wave` - as `lsf_match`, but with the LSF shapes and widths given as functions of wavelength.
  * `varsmooth_hann` - a replacement for `ppxf.ppxf_util.varsmooth(x, y, sig_x)` using the same Hann-window method, for Gaussian smoothing with a wavelength dependent width.
* `lsf_match_util.py` - utilities for Gauss-Hermite LSFs (`losvd`, `lsf_fwhm`, `fwhm_scale`) and constants (`c`, `fwhm_factor`).
* `mock_spectra.py` - functions to build mock template and target spectra for testing (`convolve_variable_lsf`, `target_spectrum`).
* `examples/LSF_Matching_Example.ipynb` - matches a MARCS template with a boxy LSF to a target with a winged LSF and checks the kinematics recovered by pPXF.
* `examples/varsmooth_vs_varsmooth_hann.ipynb` - compares `varsmooth_hann` with pPXF's `varsmooth` on the MARCS spectrum, for constant, smoothly varying and discontinuous widths.
* `examples/MARCS_template.npz` - the MARCS template spectrum used in the examples.

The example notebooks import the modules from the repository root, so run them from inside `examples/`.

# Usage
```python
import numpy as np
from ppxf.ppxf_util import log_rebin
from lsf_match import lsf_match

templates_matched = lsf_match(lam_lin, templates, sigma_template, sigma_target,
                              klist_template, klist_target)

# log rebin for pPXF
templates_log, ln_lam_temp, _ = log_rebin(lam_lin, templates_matched, velscale=velscale)
```
`lam_lin` must be linearly sampled; as in `varsmooth`, the first axis of `templates` is wavelength, so it can be a single spectrum or an array of shape `(n_pixels, n_templates)`. LSFs are given as Gauss-Hermite parameters `[V, sigma, h3, h4, ...]`, and the `sigma` arrays give the wavelength dependent widths (sigma = FWHM/2.355).

Requires `numpy`, `scipy` and `ppxf`.

# Citation
If you use this code in your research, please cite [Simon (2026), The Open Journal of Astrophysics](https://scixplorer.org/abs/2026OJAp....968763S/abstract), which describes the method.

If you also use the functions in `mock_spectra.py`, please additionally cite [Cappellari (2017), MNRAS, 466, 798](https://ui.adsabs.harvard.edu/abs/2017MNRAS.466..798C), as they are built on pPXF's analytic Fourier transform of the Gauss-Hermite LOSVD from that paper.
