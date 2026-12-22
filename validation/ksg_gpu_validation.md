# Physical GPU validation of corrected KSG implementation

Date: December 21, 2026

## Environment

- Platform: NCSA Delta
- Compute node: gpub013
- GPU: NVIDIA A40
- NVIDIA driver: 595.112.13
- Python: 3.12.11
- NumPy: 2.4.6
- SciPy: 1.18.0
- scikit-learn: 1.9.0
- Numba: 0.66.0
- Tested commit: `235c13c4b31437a2b9f540e87b351c442a02ade1`
- Working tree: clean
- CUDA simulator: disabled

## Method

The CPU and physical CUDA implementations were compared across 71 configurations covering CUDA block boundaries, continuous observations, repeated observations, exact and near-constant series, extreme numerical scaling, and large signed and unsigned integer offsets.

The validation also checked consistency of KSG tie warnings and compared CPU and GPU estimates through the public `estimate_te()` interface.

## Results

- Legacy configurations passed: 71/71
- Nonconstant configurations passed: 65/65
- Constant-series shortcuts passed: 6/6
- Maximum absolute CPU/GPU difference: 0.0 nats
- Public API CPU/GPU comparison: passed
- Tie-warning consistency: passed

Numba reported performance warnings regarding low GPU occupancy and host-to-device memory transfers. These warnings did not affect numerical agreement.

The results establish exact agreement across the tested configurations on the NVIDIA A40. They do not establish statistical accuracy for data on which the KSG estimator has known methodological limitations.

## Reproduction

Run `python -m benchmarks.validate_ksg_gpu` on a CUDA-enabled compute node with `NUMBA_ENABLE_CUDASIM` unset.

The complete validation output is available in `results/ksg_physical_gpu.log`.