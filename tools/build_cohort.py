"""Pre-enroll the background cohort: user3 and user4 writing the demo passwords (5 sessions each).

Their trajectories are used only as negatives of accounts with the same password (beside other
registered users and the synthesized training writers, see eventsign/account.py negative_bank);
they cannot enroll or verify. weights/cohort.npz holds, per password SHA-256, the behavior feature
sequences (96 x 9) of the cohort sessions grouped into the three enrollment slots
(session i -> slot (i-1) mod 3); the raw trajectories are not copied into the folder.

  python tools/build_cohort.py [--passwords F8J2W7,M2H9,R4T5]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eventsign import config as C                                     # noqa: E402
from eventsign.account import cohort_slot, password_digest            # noqa: E402
from eventsign.trajectory import behavior_features, load              # noqa: E402

SOURCE_RECORDS = Path(os.environ.get("EVENTSIGN_RECORDS", ROOT.parent / "event_sign_sandbox/air25_new_attack_20261114/replay/execution/records.json"))
COHORT_USERS = ("user3", "user4")


def cohort_records(passwords):
    out = []
    for r in json.loads(SOURCE_RECORDS.read_text()):
        user = r["user"].split(":")[1]
        if r["dataset"] == "real_rgb" and user in COHORT_USERS and r["password"] in passwords:
            out.append(dict(user=user, password=r["password"], session=int(r["trial"]), path=r["source_csv"], sha256=r["source_sha256"]))
    return sorted(out, key=lambda r: (r["password"], r["user"], r["session"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--passwords", default="F8J2W7,M2H9,R4T5")
    a = p.parse_args()
    passwords = a.passwords.split(",")
    arrays, sources, summary = {}, [], {}
    for pw in passwords:
        digest = password_digest(pw)
        slots = [[] for _ in range(C.N_ENROLL)]
        rows = [r for r in cohort_records([pw])]
        if not rows:
            raise SystemExit(f"no cohort trajectories for {pw}")
        for r in rows:                                   # user-major, then session order
            data = Path(r["path"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == r["sha256"], f"{r['path']} changed since it was recorded"
            slots[cohort_slot(r["session"] - 1)].append(behavior_features(load(r["path"])))
            sources.append(dict(user=r["user"], password_sha256=digest, session=r["session"], sha256=r["sha256"]))
        for k, s in enumerate(slots):
            arrays[f"{digest}_{k}"] = np.stack(s).astype(np.float32)
        summary[digest] = dict(password_length=len(pw), per_slot=[len(s) for s in slots])
    meta = dict(users=list(COHORT_USERS), sessions=[1, 2, 3, 4, 5], slot_rule="session i -> slot (i-1) mod 3",
                data="dual-camera RGB trajectories (behavior feature sequences only)", passwords=summary,
                sources=sources, created=time.strftime("%Y-%m-%dT%H:%M:%S"))
    np.savez(C.COHORT, meta=np.array(json.dumps(meta)), **arrays)
    print(f"{len(sources)} cohort trajectories ({', '.join(COHORT_USERS)}; {len(passwords)} passwords) -> {C.COHORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
