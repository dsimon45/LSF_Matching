# Overview
This repository provides code and example notebooks showing how to match the (non-Gaussian) LSF of a template spectrum to the LSF of a target spectrum using the algorithm described in LSF PAPER.

Very happy to receive comments or questions on the code.

# Contents
* `lsf_matching.py` - the functions, ready to import:
  * `lsf_match` - matches the LSF of one or many template spectra to a target LSF (Gauss-Hermite LSF shapes, wavelength dependent widths) and log rebins them, ready for pPXF.
  * `lsf_match_wave` - as `lsf_match`, but with the LSF shapes and widths given as functions of wavelength.
  * `varsmooth_hann` - a replacement for `ppxf.ppxf_util.varsmooth(x, y, sig_x)` using the same Hann-window method, for Gaussian smoothing with a wavelength dependent width.
  * helpers to build test spectra (`convolve_variable_lsf`, `target_spectrum`) and LSF utilities (`losvd`, `lsf_fwhm`, `fwhm_scale`).
* `LSF_Matching_Example.ipynb` - matches a MARCS template with a boxy LSF to a target with a winged LSF and checks the kinematics recovered by pPXF.
* `varsmooth_hann_vs_ppxf.ipynb` - compares `varsmooth_hann` with pPXF's `varsmooth` for constant and wavelength dependent widths.
* `MARCS_template.npz` - the MARCS template spectrum used in the example.

# Usage
```python
from lsf_matching import lsf_match, varsmooth_hann

lam_temp, templates_matched = lsf_match(lam_lin, templates, sigma_template, sigma_target,
                                        klist_template, klist_target, velscale=velscale)
```
`lam_lin` must be linearly sampled; `templates` can be a single spectrum or an array of shape `(n_templates, n_pixels)`. LSFs are given as Gauss-Hermite parameters `[V, sigma, h3, h4, ...]`, and the `sigma` arrays give the wavelength dependent widths (sigma = FWHM/2.355).

Requires `numpy`, `scipy` and `ppxf`.
