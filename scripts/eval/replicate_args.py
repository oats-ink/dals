#!/usr/bin/env python3
"""Print, one per line, the dals.fed_train arguments of a finished run (its config.json) with a new seed and
output directory, so that extra seeds repeat a configuration exactly.  Optional key=value arguments override config
entries (e.g. lr=1e-3 rounds=100).  Usage: replicate_args.py <run dir> <seed> <out> [key=value ...]"""
import json
import sys

src, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cfg = json.load(open(f"{src}/config.json"))
cfg.update(seed=seed, out=out, smoke=False)
for item in sys.argv[4:]:
    key, value = item.split("=", 1)
    key = key.replace("-", "_")
    if value.lower() in ("true", "false"):
        cfg[key] = value.lower() == "true"
    elif cfg.get(key) is not None and not isinstance(cfg[key], bool):
        cfg[key] = type(cfg[key])(value)
    else:
        cfg[key] = value
for key, value in cfg.items():
    flag = "--" + key.replace("_", "-")
    if value is None or value is False:
        continue
    if value is True:
        print(flag)
    else:
        print(flag)
        print(value)
