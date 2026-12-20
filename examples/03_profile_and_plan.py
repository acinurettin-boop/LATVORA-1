"""The release profile of a member and the real parameter counts of the network it builds (no training).

    python examples/03_profile_and_plan.py
"""
from rmf import latvora as L

for variant in L.VARIANTS:
    for bar in (300.0, 3600.0, 86400.0):
        prof = L.profile(variant, bar)
        built = L.plan(variant, bar)["built"]
        print(f"{variant:4s} {bar:>7g}s  preset={prof['preset']}  overrides={len(prof['overrides'])}  "
              f"params={built['total']}  blocks={sorted(built['blocks'])}")
