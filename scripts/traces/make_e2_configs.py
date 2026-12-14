"""Make the straggler cluster configs for E2: 4x RTXPRO6000, instance 3 slowed.

Writes configs/cluster/straggler_4x_rtxpro6000_sd<S>.json for each slowdown S,
copying the stock single_node_multi_instance.json instance so the only
difference between configs is the last instance's slowdown.
"""
import copy
import json

SRC = "configs/cluster/single_node_multi_instance.json"
SLOWDOWNS = [1.0, 1.5, 2.0, 3.0]

base_cfg = json.load(open(SRC))
base_inst = base_cfg["nodes"][0]["instances"][0]
for s in SLOWDOWNS:
    cfg = copy.deepcopy(base_cfg)
    node = cfg["nodes"][0]
    node["instances"] = [dict(base_inst, slowdown=x) for x in (1.0, 1.0, 1.0, s)]
    node["num_instances"] = 4
    out = f"configs/cluster/straggler_4x_rtxpro6000_sd{s}.json"
    json.dump(cfg, open(out, "w"), indent=4)
    print("wrote", out)
