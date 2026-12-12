"""Copy the demo users' trajectories into data/ (plain CSV copies, so the folder is self-contained).

  data/<user>/<PW>/s1.csv .. s5.csv   user1, user2: either may enroll (s1-s3) and verify (s4-s5)
  data/manifest.json                  source file name and SHA-256 of every copy

Sources: the dual-camera RGB trajectories (x,y,t; pixel coordinates, time in microseconds)
listed in SOURCE_RECORDS (default ../event_sign_sandbox/..., override with $EVENTSIGN_RECORDS).
Files are copied unchanged. user3 and user4 are the background cohort
(tools/build_cohort.py); their trajectories are not copied.

  python tools/build_data.py [--passwords F8J2W7,M2H9,R4T5]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_RECORDS = Path(os.environ.get("EVENTSIGN_RECORDS", ROOT.parent / "event_sign_sandbox/air25_new_attack_20261114/replay/execution/records.json"))
USERS = ("user1", "user2")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--passwords", default="F8J2W7,M2H9,R4T5")
    a = p.parse_args()
    passwords = a.passwords.split(",")
    records = [r for r in json.loads(SOURCE_RECORDS.read_text()) if r["dataset"] == "real_rgb"]
    out = ROOT / "data"
    for user in USERS:
        shutil.rmtree(out / user, ignore_errors=True)
    manifest = dict(source="dual-camera RGB trajectories (x,y,t), copied unchanged", passwords=passwords, files=[])
    for r in sorted(records, key=lambda r: (r["user"], r["password"], int(r["trial"]))):
        user = r["user"].split(":")[1]
        if user not in USERS or r["password"] not in passwords:
            continue
        dest = out / user / r["password"] / f"s{int(r['trial'])}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(r["source_csv"], dest)
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        assert digest == r["source_sha256"], f"{r['source_csv']} changed since it was recorded"
        manifest["files"].append(dict(file=str(dest.relative_to(ROOT)), user=user, password=r["password"],
                                      session=int(r["trial"]), source=Path(r["source_csv"]).name, sha256=digest))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(manifest['files'])} trajectories -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
