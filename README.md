# grdl-sar-filtering

Multi-channel SAR speckle filtering algorithms for the [GRDL](https://github.com/ngageoint/grdl) framework.

Provides GRDL-compatible processor wrappers for research-grade speckle
filters that operate on PolSAR / InSAR covariance fields and scalar
intensity images:

| Filter | Algorithm | Backend | Install |
|--------|-----------|---------|---------|
| `MulogFilter` | Matrix-log ADMM with BM3D denoiser (MuLoG) | Pure Python | `pip install grdl-sar-filtering[mulog]` |
| `NLSARFilter` | Non-local patch-based SAR filtering (NL-SAR) | Compiled C | Manual build — see below |

Both filters accept:
- `(M, N)` — scalar intensity image  
- `(M, N, D, D)` — D×D Hermitian covariance field (PolSAR, InSAR, …)

---

## Quick start

```python
from grdl_sar_filtering import create_speckle_filter

# MuLoG (after installing with [mulog] extra)
f = create_speckle_filter("mulog", number_looks=3.0)
filtered = f.apply(covariance_image)       # (M, N, D, D) complex array

# NL-SAR (after compiling nlsartoolbox)
f = create_speckle_filter("nlsar", number_looks=3.0)
filtered = f.apply(covariance_image)
```

Class-based usage integrates directly with grdl-runtime and grdk for
processor discovery:

```python
from grdl_sar_filtering.filters import MulogFilter

f = MulogFilter(number_looks=3.0, admm_iterations=8)
filtered = f.apply(covariance_image)

# Runtime parameter overrides
filtered = f.apply(covariance_image, number_looks=5.0)
```

---

## Installation

### Base package

```bash
pip install grdl-sar-filtering
```

The base install provides the factory API and processor class definitions,
but the optional backends (mulog, nlsar) must be installed separately.

### MuLoG extra

```bash
# Install with the mulog extra (pulls in the mulog package):
pip install grdl-sar-filtering[mulog]

# Or install the mulog upstream directly from its source tree:
pip install /path/to/mulog2022-python
```

> **License note**: MuLoG is licensed under [CeCILL](https://cecill.info),
> a French copyleft license compatible with the GPL.  It is an optional
> dependency and is not bundled with this package.

### NL-SAR (manual build — Linux)

NL-SAR requires FFTW3, BLAS/LAPACK, and optionally LibTIFF / HDF5 at
compile time.  Pre-built wheels are not available on PyPI.

**1. Install system dependencies** (Debian/Ubuntu):

```bash
sudo apt-get install libfftw3-dev liblapack-dev libblas-dev
# Optional:
sudo apt-get install libtiff-dev libhdf5-dev
```

**2. Build nlsartoolbox**:

```bash
cd /path/to/nlsar
./configure --enable-python3
make
make install          # installs nlsartoolbox.so into the active Python path
```

If you prefer not to run `make install`, add the build output to
`PYTHONPATH` manually:

```bash
export PYTHONPATH=/path/to/nlsar/interfaces/python3:$PYTHONPATH
```

**3. Verify**:

```python
import nlsartoolbox
print("NL-SAR available")
```

> **License note**: NL-SAR is also licensed under [CeCILL](https://cecill.info).
> It is not bundled with this package.

---

## Supported data shapes

| Shape | Interpretation |
|-------|---------------|
| `(M, N)` | Scalar intensity or amplitude (single polarisation) |
| `(M, N, D, D)` | D×D Hermitian positive-definite covariance matrices (PolSAR, InSAR, DualPol, …) |

3-D arrays `(bands, M, N)` are not supported directly.  Process each band
independently or reshape to `(M, N, 1, 1)` for the matrix-based algorithms.

---

## Algorithm references

**MuLoG**

- Deledalle, C. A., Denis, L., Tabti, S., & Tupin, F. (2017). MuLoG, or
  how to apply Gaussian denoisers to multi-channel SAR speckle reduction?
  *IEEE Transactions on Image Processing*, 26(9), 4389–4403.
- Deledalle, C. A., Denis, L., & Tupin, F. (2022). Speckle reduction in
  matrix-log domain for synthetic aperture radar imaging. *Journal of
  Mathematical Imaging and Vision*, 64(3), 298–320.

**NL-SAR**

- Deledalle, C. A., Denis, L., & Tupin, F. (2011). NL-SAR: A unified
  nonlocal framework for resolution-preserving (Pol)(In)SAR denoising.
  *IEEE Transactions on Geoscience and Remote Sensing*, 53(4), 2021–2038.

---

## Development

```bash
pip install -e ".[dev]"
pytest
```

The test suite runs without optional dependencies.  Tests that call mulog
or nlsartoolbox are skipped automatically when those packages are absent.

---

## License

This wrapper package is released under the **MIT License**.  
See [LICENSE](LICENSE) for full text.

The MuLoG and NL-SAR upstream packages are licensed under **CeCILL**;
they are optional dependencies and are not bundled here.
