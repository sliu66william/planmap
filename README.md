# PlanMap: Compiling 2D Floorplans for Open World Localization

**Authors:** Sheng Liu, Morteza Ziyadi  
**Paper PDF:** [`paper/main.pdf`](./paper/main.pdf) · **Project Page:** [`docs/index.html`](./docs/index.html)

PlanMap is a training free framework for 2D floorplan localization and `Sim(2)` visual mapping. Rather than relying on dataset specific ray networks, metric map assumptions, residential room lists, or discrete grid diffusion, PlanMap compiles any 2D floorplan offline into open portal wall barriers, frustum visibility fields, and a compact set of binary visual queries. At query time, analytical 3D surface normals (`0.15 ms` on GPU) and closed form weighted quantile scale alignment score depth rays over both metric `SE(2)` blueprints and unscaled `Sim(2)` PNG maps, while a single KV and SSM state cached VLM prefill answers all compiled queries from first token logits with zero generated tokens.

## Repository Structure

* `planmap/` — Core GPU Directional ESDF, analytical 3D surface normals, closed form weighted quantile `Sim(2)` alignment, offline floorplan and storefront compiler, single prefill KV/SSM VLM sensor, and continuous elastic trajectory optimization.
* `eval_s3d.py`, `eval_gibson.py`, `eval_palms.py`, `eval_lamar.py` — Evaluation pipelines for Structured3D, Gibson, UCSC PALMS+, and ETH Zurich LaMAR LIN.
* `results/v2/` — Saved benchmark evaluation outputs across metric `SE(2)` and unscaled `73.4x` PNG `Sim(2)` protocols.
* `paper/` — LaTeX manuscript (`main.tex`, `main.bib`, `main.pdf`) and vector figure generator (`render_figures.py`).
* `docs/` — Static editorial project webpage and interactive 2D floorplan studio.
