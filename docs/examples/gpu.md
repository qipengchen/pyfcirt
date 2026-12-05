# Use JAX on a GPU

## Prerequisites

Use an NVIDIA GPU on Linux or WSL 2. Native Windows JAX uses the CPU.
For CUDA 13, use an NVIDIA GPU with compute capability 7.5 or newer and,
on Linux, driver version 580 or newer. See the
[official JAX installation guide](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)
for platform-specific requirements.

## Installation & Docker

Install the CUDA 13 extra with the runtime version listed in the
[installation guide](../guide/getting_started.md#installation).
For Docker, configure the host for NVIDIA GPU access and start the CUDA 13
image with `--gpus all`. To install the CUDA 12 extra with pip, run

```console
python -m pip install --pre "pyfcirt[cuda12]"
```

## WSL 2 Notes

JAX GPU support under WSL 2 is experimental. Install and run PyFCIRT inside
the Linux environment. If JAX cannot initialize the GPU, rerun the
[CUDA 13 installation command](../guide/getting_started.md#installation)
in that environment to use CUDA Runtime `13.0.96`.

## Verification & Usage

Verify that JAX lists a CUDA device. For Docker, pass the command after the image name.

```console
python -c "import jax; print(jax.devices())"
```

Select the GPU before preparing data. `set_platform("gpu")` checks GPU
availability and keeps the CPU backend available. PyFCIRT uses float64
and BlackJAX by default.

```python
import pyfcirt as fc

fc.set_platform("gpu")
example = fc.load_example("tirt_study", model="TIRT")
model = fc.Model()
model.add_fc(
    example.data.design,
    example.data.responses.frame,
    format="comparison_long",
    model="TIRT",
)
model.prepare()
model.fit(chains=4, random_seed=42)
```

## Chain Vectorization

BlackJAX and NumPyro use vectorized chains on GPU by default. Vectorized BlackJAX
also defaults to `progressbar=False`, because its native progress callback cannot
run inside that vectorization. Explicit settings pass through to PyMC.
On CPU, the default chain method is parallel, with CPU concurrency detected by
PyMC. `cores` does not create additional GPU devices.

Compare convergence, effective sample sizes and elapsed time when changing
samplers. See [Choose a backend and estimation method](estimation_backends.md).
