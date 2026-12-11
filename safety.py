import json, glob, sys, collections
KEYS = ["collisions_pedestrian","collisions_vehicle","collisions_layout","red_light","outside_route_lanes","stop_infraction","route_dev","vehicle_blocked"]
for tag in sys.argv[1:]:
    cnt = collections.Counter(); km = 0; n = 0
    for d in glob.glob(f"runs/cl/{tag}_r[012]_p*_*"):
        try: rec = json.load(open(d + "/result.json"))["_checkpoint"]["records"]
        except Exception: continue
        for r in rec:
            n += 1; km += r["meta"]["route_length"] * r["scores"]["score_route"] / 100 / 1000
            for k in KEYS: cnt[k] += len(r["infractions"].get(k, []))
    print(f"== {tag}  route-runs {n}  driven {km:.2f} km")
    for k in KEYS: print(f"  {k:22s} {cnt[k]:4d}  {cnt[k]/max(km,1e-9):6.2f}/km")
