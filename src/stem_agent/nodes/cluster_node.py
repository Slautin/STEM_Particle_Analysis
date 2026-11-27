"""Group the EDS spectra by shape: basic k-means (analysis.clustering). No microscope calls.

Reads:   spectra (npy files; Tiled metadata for the energy axis), particles + overview (figure),
         settings.cluster (config.cluster_settings)
Writes:  spectra (each record + "cluster", 1 = the largest group), clustering
Saves:   clusters.json (cluster per particle, silhouette, mean spectrum per cluster),
         clusters.png (overview with the beam spots in cluster colours | mean spectrum per cluster)
Skips:   k or fewer spectra (nothing to group)
Energy:  real: Dispersion / OffsetEnergy in the spectrum metadata; twin: one value per element
"""
import json
from pathlib import Path

import numpy as np

from stem_agent.analysis.clustering import cluster_spectra
from stem_agent.config import cluster_settings
from stem_agent.data import tiled_io
from stem_agent.utils import plots
from stem_agent.utils.safety import safe_node


@safe_node()
async def cluster_node(state: dict) -> dict:
    cfg = cluster_settings(state["settings"])
    records = state.get("spectra") or []
    if len(records) <= cfg["k"]:
        print(f"[cluster] {len(records)} spectra, need more than k={cfg['k']}: skipped")
        return {}
    spectra = np.array([np.load(r["npy_path"]) for r in records])
    elements = records[0].get("elements")
    energy = None
    if elements is None:                                       # real: channel counts
        energy = tiled_io.read_energy_ev(records[0]["tiled_key"], spectra.shape[1])
        if energy is None:
            raise ValueError("no energy calibration (Dispersion) in the spectrum metadata")
    elif any(r.get("elements") != elements for r in records):
        raise ValueError("twin spectra list different elements")
    clusters, score, share, x = cluster_spectra(spectra, energy, **cfg)   # cfg keys = its arguments

    run_dir = Path(state["run"]["run_dir"])
    means = [share[clusters == c].mean(axis=0) for c in range(1, cfg["k"] + 1) if np.any(clusters == c)]
    axis = x.tolist() if x is not None else elements
    json_path = run_dir / "clusters.json"
    json_path.write_text(json.dumps({
        "settings": cfg, "silhouette": score, "x": axis, "mean_shares": [m.tolist() for m in means],
        "particles": [{"particle_id": r["particle_id"], "cluster": int(c)} for r, c in zip(records, clusters)],
    }, indent=2), encoding="utf-8")
    figure_path = run_dir / "clusters.png"
    where = {p["id"]: (p["row"], p["col"]) for p in state.get("particles") or []}
    image = tiled_io.read_image(state["overview"]["tiled_key"], state["settings"].get("detector", "haadf"))
    plots.plot_clusters(image, [where[r["particle_id"]] for r in records], clusters.tolist(),
                        [f"#{r['particle_id']}" for r in records], axis, means,
                        f"k-means, k={cfg['k']}, silhouette {score:.2f}", path=figure_path)

    sizes = np.bincount(clusters, minlength=cfg["k"] + 1)[1:].tolist()
    groups = {c: [r["particle_id"] for r, rc in zip(records, clusters) if rc == c] for c in range(1, cfg["k"] + 1)}
    print(f"[cluster] k={cfg['k']}, silhouette {score:.2f}: " + "; ".join(f"{c}: {ids}" for c, ids in groups.items()))
    return {"spectra": [{**r, "cluster": int(c)} for r, c in zip(records, clusters)],
            "clustering": {"k": cfg["k"], "settings": cfg, "silhouette": score, "sizes": sizes,
                           "json_path": str(json_path), "figure_path": str(figure_path)}}
