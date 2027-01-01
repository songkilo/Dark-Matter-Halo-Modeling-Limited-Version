# Dark-matter profiles of galaxy clusters: analysis code

Python code of a study of dark matter in galaxy clusters with weak lensing, strong lensing and X-ray data. The manuscript is in preparation; data and results will be released with the paper.

| Folder | Content |
|---|---|
| `scripts/profiles.py` | projected density profiles (NFW, gNFW, Einasto, cored beta, Burkert) |
| `scripts/shapes/` | galaxy-shape measurement (KSB+) and its calibration with image simulations |
| `scripts/xray/` | Chandra and XMM-Newton reduction, gas density and temperature fits |
| `scripts/mainfit/` | hierarchical Bayesian fit (MCMC) and model comparison by cross-validation (PSIS-LOO) |
| `scripts/analysis/` | joint fits of weak lensing, strong lensing and X-ray temperatures, self-interacting dark matter, and mock tests |
| `tests/` | tests of the sampler and the X-ray source masks |

The fits need input files that are not included, so this repository shows the methods and does not run end to end.

## Engineering & Quantitative Highlights

* **Bayesian Inference & Model Selection:** Built a multi-model MCMC and nested-sampling framework (`emcee`, `dynesty`, `scipy`) with vectorized likelihood evaluation, hierarchical population modeling, and PSIS-LOO cross-validation for out-of-sample model comparison.
* **Multi-Source Data & Calibration Pipeline:** Automated end-to-end ingestion, cross-matching, and image/shear calibration across heterogeneous telescope archives (HSC, CFHT, DECam, Chandra, XMM-Newton) with reproducible caching and parallel execution (`joblib`).
* **Numerical Modeling & Simulation:** Implemented custom numerical solvers (isothermal-Jeans equilibrium, triaxial halo projection), Monte Carlo mock-data generators, and systematic-bias stress tests to validate parameter recovery under realistic noise.
* **Software Architecture & Testing:** Modularized 150+ Python analysis scripts with shared configuration, vectorized `NumPy`/`SciPy` kernels, and automated unit tests (`tests/`) covering MCMC sampling and X-ray source masking.

**Tech Stack:** `Python` · `NumPy` · `SciPy` · `pandas` · `emcee` · `dynesty` · `joblib` · `Astropy` · `Photutils` · `Colossus` · `Matplotlib`
