"""Summary of the melt-pool comparison with the measured tracks of Tang et al. (2024)."""
import json
import numpy as np

d = json.load(open("results/tang_compare.json"))
P = d["processes"]
meas = np.array([[p["width"], p["depth"]] for p in P], float)
out = {"n_tracks": len(P)}
for key in ("fd_dx0.01", "released", "ens_mean", "bcc_mean"):
    pred = np.array([p[key] for p in P], float)
    e = pred - meas
    out[key] = {"mae_width": float(np.mean(np.abs(e[:, 0]))), "mae_depth": float(np.mean(np.abs(e[:, 1]))),
                "maxabs_width": float(np.max(np.abs(e[:, 0]))), "maxabs_depth": float(np.max(np.abs(e[:, 1]))),
                "err_width": e[:, 0].tolist(), "err_depth": e[:, 1].tolist()}
fd = np.array([p["fd_dx0.01"] for p in P], float)
ens = np.array([p["ens_mean"] for p in P], float)
out["ens_vs_fd"] = {"mae_width": float(np.mean(np.abs(ens[:, 0] - fd[:, 0]))),
                    "mae_depth": float(np.mean(np.abs(ens[:, 1] - fd[:, 1])))}
inw = [p["bcc_band_width"][0] <= p["width"] <= p["bcc_band_width"][1] for p in P]
ind = [p["bcc_band_depth"][0] <= p["depth"] <= p["bcc_band_depth"][1] for p in P]
out["band_contains_width"], out["band_contains_depth"] = int(sum(inw)), int(sum(ind))
out["band_halfwidth_width"] = [(p["bcc_band_width"][1] - p["bcc_band_width"][0]) / 2 for p in P]
out["band_halfwidth_depth"] = [(p["bcc_band_depth"][1] - p["bcc_band_depth"][0]) / 2 for p in P]
json.dump(out, open("results/tang_compare_stats.json", "w"), indent=1)
print(json.dumps(out, indent=1))
