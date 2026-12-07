# Continuum reproduction

Reproduce the experiments in *KV Cache Pinning and Queueing in Continuum: The Public Preview and an Adaptive TTL* with [`ape.ipynb`](ape.ipynb). The notebook contains all instructions and relavant driver code to run the experiments.

## Requirements

- `uv` on your `PATH` and internet access for the first run to download traces, dependencies, and model weights.
- For benchmarks: x86-64 Linux, an NVIDIA A100 with a working driver and `nvidia-smi`, Git, Bash, `curl`, `setsid`, and `timeout`. Budget at least 45 GiB of local disk. The full report matrix requires an 80 GB A100.

## Reproduce the results

1. From the repository root, launch the notebook runner of your choice, or launch JupyterLab and open `ape.ipynb`:

   ```sh
   uv run --no-project --python 3.11 --with jupyterlab --with pandas jupyter lab
   ```

2. Run the setup and input audit sections. The audit checks trace checksums and session/tool-gap counts without a GPU. 
3. On the A100, run the two-session sanity check. It verifies replay and telemetry for stock vLLM, fixed TTL, and adaptive TTL. Its results go to `outputs/smoke/`.
4. In the report batch cell, set `batches` to a selection (e.g. `["inverter", "sram"]`) or `["all"]`, then run the cell. With `batches = []`, the notebook lists available batches without running them. To resume, rerun the same selection with the same output directory; completed mode/seed runs are skipped.
5. Run the final reporting cells to display tables and figures. Under `outputs/report/`, look in `raw/` for logs, `summaries/` for JSON metrics, and `figures/` for SVGs. Set `archive_results = True` in the last cell to export a ZIP.

Batch definitions are in [`inputs/report-batches.json`](inputs/report-batches.json).

## Thank you for an amazing semester!

Happy hollidays and enjoy a well deserved break!
