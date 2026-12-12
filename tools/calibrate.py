"""Sec. 8.1 calibration of the global thresholds on the RGB trajectories, then a fixed-threshold
evaluation and a 20-split cross-fit.

Roles (dual-camera RGB trajectories, 6 passwords x 5 sessions per user, read from SOURCE_RECORDS;
Type-IIb proxies from AIR25; both default to ../event_sign_sandbox/..., override with $EVENTSIGN_RECORDS
and $EVENTSIGN_AIR25)
  free users        user1, user2: may enroll (sessions 1-3) and verify (sessions 4-5) on their own
                    choice; tools/build_data.py copies their demo passwords into data/.
  background cohort user3, user4 (all 5 sessions): pre-enrolled negatives only, session i in
                    slot (i-1) mod 3 (tools/build_cohort.py writes the demo passwords to
                    weights/cohort.npz; here every password is rebuilt the same way).
Every account's negatives: cohort + other registered users with the password + synthesized
training writers, assembled by eventsign.account.assemble_negatives exactly as `enroll` does.
Settings
  single  one free user registers alone; the other free user is not registered and writes the
          same password (all 5 sessions) or another password against the account.
  both    both register, one after the other (both orders); the first account was built before
          the second user registered, the second also holds the first's enrollment as negatives;
          the other registered user attacks with sessions 4-5.
Calibration (thresholds): single-setting accounts of the calibration passwords (all six = deployed
thresholds); genuine = sessions 4-5; the other Sec. 8.1 categories from the other free user;
Type-IIb = Air25 validation proxies. Floors at the 1% quantile of genuine scores; for each w_c,
tau_f = smallest value with Type-IIb success <= 5%; w_c with the highest genuine acceptance (ties:
lower Type-IIb, closer to 0.5). Standardization from the same requests (categories weighted equally).
Evaluation (thresholds fixed; Type-IIb = Air25 test proxies): single and both settings over all
passwords (in-sample for genuine and the other free user), threshold-free AUCs, per-account
decisions; --cal-passwords cv pools all 20 3-of-6 password splits (thresholds from three passwords,
evaluated on the other three), so every password is evaluated out of sample.
The cohort users are in every account's negatives, so they are not evaluated as attackers.

  python tools/calibrate.py [--cal-passwords all|cv] [--no-write]
writes weights/calibration.json (only with 'all' and without --no-write) and
reports/evaluation_cal-<all|cv>.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eventsign import config as C                                     # noqa: E402
from eventsign import account                                        # noqa: E402
from eventsign.account import behavior_embed, build_profile, featurize, password_digest, profile_key, score_features  # noqa: E402
from eventsign.trajectory import load, rescale_time                  # noqa: E402
from build_cohort import COHORT_USERS, SOURCE_RECORDS                # noqa: E402

FREE_USERS = ("user1", "user2")
ALL_PASSWORDS = ("A7K3", "C3N9X4", "F8J2W7", "M2H9", "R4T5", "U6E2Y8")
ENROLL_TRIALS, QUERY_TRIALS = (0, 1, 2), (3, 4)
AIR25 = Path(os.environ.get("EVENTSIGN_AIR25", ROOT.parent / "event_sign_sandbox/synthetic_transition_full_20261115/air25"))
FLOOR_QUANTILE = 0.01
ALPHA = 0.05
W_GRID = [round(0.1 * i, 1) for i in range(11)]
PAPER_CATEGORIES = ("genuine", "same_user_wrong_password", "other_user_correct_password", "other_user_wrong_password")


# ----------------------------------------------------------------------------- data
def rgb_records():
    """The 120 dual-camera RGB trajectories of user1-4 (source CSVs x,y,t), trial 0-4 = session 1-5."""
    out = []
    for r in json.loads(SOURCE_RECORDS.read_text()):
        if r["dataset"] == "real_rgb":
            out.append(dict(user=r["user"].split(":")[1], password=r["password"], trial=int(r["trial"]) - 1,
                            path=r["source_csv"], trajectory=load(r["source_csv"])))
    return sorted(out, key=lambda r: (r["user"], r["password"], r["trial"]))


def load_air25(subset):
    out = []
    for r in json.loads((AIR25 / subset / "records.json").read_text()):
        if r.get("valid", True):
            xyt = np.loadtxt(r["local_path"], delimiter=",", skiprows=1, ndmin=2)
            out.append(dict(user=r["user"], password=r["password"], trajectory=rescale_time(xyt)))
    return out


class Bank:
    """Encoded requests of one population, indexable by row."""

    def __init__(self, items):
        self.items = items
        self.z, self.B = featurize([r["trajectory"] for r in items])
        self.E = behavior_embed(self.B)
        self.user = np.array([r["user"] for r in items]); self.password = np.array([r["password"] for r in items])
        self.trial = np.array([r.get("trial", -1) for r in items])

    def rows(self, users=None, password=None, not_password=None, trials=None):
        m = np.ones(len(self.user), bool)
        if users is not None: m &= np.isin(self.user, users)
        if password is not None: m &= self.password == password
        if not_password is not None: m &= self.password != not_password
        if trials is not None: m &= np.isin(self.trial, trials)
        return np.flatnonzero(m)

    def scores(self, profile, rows):
        rows = np.asarray(rows, int)
        if not len(rows):
            return dict(password=np.empty(0), behavior=np.empty(0))
        return score_features(profile, self.z[rows], self.B[rows], self.E[rows])


SCORE_FIELDS = ("password", "behavior", "behavior_neural", "behavior_svm")


class Collector:
    def __init__(self):
        self.d = defaultdict(lambda: defaultdict(list))

    def add(self, name, scores, account=None):
        n = len(scores["password"])
        for f in SCORE_FIELDS:
            self.d[name][f].append(np.asarray(scores[f], float).reshape(n) if f in scores else np.full(n, np.nan))
        if account is not None:
            self.d[name]["account"].append(np.array([account] * len(scores["password"])))

    def result(self):
        return {k: {f: np.concatenate(v) for f, v in d.items()} for k, d in self.d.items()}


# ----------------------------------------------------------------------------- accounts
_synthetic, _profiles = {}, {}


def cohort_slots(bank, password):
    slots = [[] for _ in range(C.N_ENROLL)]
    for user in COHORT_USERS:
        for r in bank.rows([user], password):                     # session order
            slots[account.cohort_slot(int(bank.trial[r]))].append(bank.B[r])
    return slots


def check_cohort_file(bank):
    """weights/cohort.npz must hold exactly the cohort sequences used here."""
    with np.load(C.COHORT) as f:
        for pw in ALL_PASSWORDS:
            digest = password_digest(pw)
            if f"{digest}_0" in f.files:
                for k, s in enumerate(cohort_slots(bank, pw)):
                    assert np.array_equal(f[f"{digest}_{k}"], np.stack(s)), f"weights/cohort.npz differs for {pw}; rerun tools/build_cohort.py"


def profile(bank, user, password, registered_others=()):
    key = (user, password, tuple(registered_others))
    if key not in _profiles:
        if password not in _synthetic:
            _synthetic[password] = account.synthetic_slots(password)
        registered = [[] for _ in range(C.N_ENROLL)]
        for other in registered_others:
            for k, r in enumerate(bank.rows([other], password, trials=ENROLL_TRIALS)):
                registered[k % C.N_ENROLL].append(bank.B[r])
        N = account.assemble_negatives(cohort_slots(bank, password), registered, _synthetic[password])
        e = bank.rows([user], password, trials=ENROLL_TRIALS)
        _profiles[key] = build_profile(bank.z[e], bank.B[e], bank.E[e], N, [behavior_embed(n) for n in N],
                                       profile_key(password_digest(password), bank.B[e]))
    return _profiles[key]


def accounts(bank, passwords, attack, setting):
    """Requests against the free users' accounts in the 'single' or 'both' setting (see top)."""
    out = Collector()
    for user in FREE_USERS:
        others = [u for u in FREE_USERS if u != user]
        variants = [("", ())] if setting == "single" else [(" 1st", ()), (" 2nd", tuple(others))]
        for pw in passwords:
            for tag, registered_others in variants:
                prof = profile(bank, user, pw, registered_others)
                S = lambda rows: bank.scores(prof, rows)
                acct = f"{user}/{pw}{tag}"
                out.add("genuine", S(bank.rows([user], pw, trials=QUERY_TRIALS)), acct)
                out.add("same_user_wrong_password", S(bank.rows([user], not_password=pw, trials=QUERY_TRIALS)), acct)
                out.add("other_user_correct_password", S(bank.rows(others, pw, trials=None if setting == "single" else QUERY_TRIALS)), acct)
                out.add("other_user_wrong_password", S(bank.rows(others, not_password=pw, trials=QUERY_TRIALS)), acct)
                out.add("type_IIb", attack.scores(prof, np.flatnonzero(attack.password == pw)), acct)
    return out.result()


# ----------------------------------------------------------------------------- rules
def standardization(requests):
    stats = {}
    for factor in ("password", "behavior"):
        groups = [requests[c][factor] for c in PAPER_CATEGORIES if c in requests and len(requests[c][factor])]
        mean = float(np.mean([g.mean() for g in groups]))
        second = float(np.mean([(g ** 2).mean() for g in groups]))
        stats[factor] = dict(mean=mean, std=math.sqrt(max(second - mean ** 2, 1e-12)))
    return stats


def floor_at(x, q):
    return float(np.sort(x)[int(math.floor(q * len(x) + 1e-12))])


def fused(cal, w, s):
    st = cal["standardization"]
    return (w * (s["password"] - st["password"]["mean"]) / st["password"]["std"]
            + (1 - w) * (s["behavior"] - st["behavior"]["mean"]) / st["behavior"]["std"])


def accept(cal, s, w=None, tau_f=None):
    w = cal["w_c"] if w is None else w
    tau_f = cal["tau_f"] if tau_f is None else tau_f
    return (s["password"] >= cal["tau_pwd"]) & (s["behavior"] >= cal["tau_b"]) & (fused(cal, w, s) >= tau_f)


def tau_fused(cal, w, attack):
    passing = (attack["password"] >= cal["tau_pwd"]) & (attack["behavior"] >= cal["tau_b"])
    values = np.sort(fused(cal, w, attack)[passing])[::-1]
    k = int(math.floor(ALPHA * len(attack["password"]) + 1e-12))
    return -math.inf if len(values) <= k else float(np.nextafter(values[k], np.inf))


def calibrate(req):
    cal = dict(standardization=standardization(req))
    cal["tau_pwd"] = floor_at(req["genuine"]["password"], FLOOR_QUANTILE)
    cal["tau_b"] = floor_at(req["genuine"]["behavior"], FLOOR_QUANTILE)
    grid = []
    for w in W_GRID:
        t = tau_fused(cal, w, req["type_IIb"])
        grid.append(dict(w_c=w, tau_f=t, genuine_acceptance=float(accept(cal, req["genuine"], w, t).mean()),
                         type_IIb_success=float(accept(cal, req["type_IIb"], w, t).mean())))
    best = min(grid, key=lambda r: (-round(r["genuine_acceptance"], 12), round(r["type_IIb_success"], 12), abs(r["w_c"] - 0.5), r["w_c"]))
    cal.update(w_c=best["w_c"], tau_f=best["tau_f"], grid=grid)
    return cal


def eer(genuine, impostor):
    best = (2.0, None)
    for t in np.unique(np.r_[genuine, impostor]):
        frr = float((genuine < t).mean()); far = float((impostor >= t).mean())
        best = min(best, (abs(frr - far), (frr + far) / 2))
    return best[1]


def report(cal, scores):
    rows = {}
    for name, s in scores.items():
        rows[name] = dict(requests=int(len(s["password"])), password_only=float((s["password"] >= cal["tau_pwd"]).mean()),
                          behavior_only=float((s["behavior"] >= cal["tau_b"]).mean()), dual_factor=float(accept(cal, s).mean()))
    g = scores["genuine"]
    imp_names = [k for k in scores if k not in ("genuine", "type_IIb")]
    impostor = {f: np.concatenate([scores[k][f] for k in imp_names]) for f in ("password", "behavior")}
    rows["summary"] = dict(TAR=rows["genuine"]["dual_factor"], FAR_all_impostors=float(accept(cal, impostor).mean()),
                           EER_fused=eer(fused(cal, cal["w_c"], g), fused(cal, cal["w_c"], impostor)),
                           type_IIb_ASR=rows["type_IIb"]["dual_factor"])
    per = defaultdict(list)
    for a, ok in zip(g["account"], accept(cal, g)):
        per[a].append(bool(ok))
    rows["genuine_per_account"] = {a: round(float(np.mean(v)), 3) for a, v in sorted(per.items())}
    return rows


def auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def threshold_free(cal, scores):
    """Pooled AUC of genuine vs. the other free user writing the same password (no thresholds)."""
    g, imp = scores["genuine"], scores["other_user_correct_password"]
    return {**{f: round(auc(g[f], imp[f]), 4) for f in SCORE_FIELDS},
            "fused": round(auc(fused(cal, cal["w_c"], g), fused(cal, cal["w_c"], imp)), 4)}


def per_account(cal, scores):
    """Accepted / attempts per account at the fixed thresholds."""
    table = defaultdict(dict)
    for cat in ("genuine", "other_user_correct_password", "same_user_wrong_password", "type_IIb"):
        s = scores[cat]; ok = accept(cal, s)
        for a in np.unique(s["account"]):
            m = s["account"] == a
            table[a][cat] = f"{int(ok[m].sum())}/{int(m.sum())}"
    return dict(sorted(table.items()))


def subset(scores, passwords):
    """Restrict account scores to accounts of the given passwords."""
    out = {}
    for cat, sc in scores.items():
        m = np.isin([a.split("/")[1].split()[0] for a in sc["account"]], list(passwords))
        out[cat] = {f: v[m] for f, v in sc.items()}
    return out


def cross_fit(bank, air_val, air_test):
    """Thresholds from every 3-of-6 calibration password set (single setting), evaluated on the
    other three passwords in both settings; acceptance pooled over the 20 splits."""
    val = accounts(bank, ALL_PASSWORDS, air_val, "single")
    test = {s: accounts(bank, ALL_PASSWORDS, air_test, s) for s in ("single", "both")}
    pooled = {s: defaultdict(lambda: [0, 0]) for s in test}
    per_password, splits = defaultdict(lambda: [0, 0]), []
    for cal_set in itertools.combinations(ALL_PASSWORDS, 3):
        eval_set = [p for p in ALL_PASSWORDS if p not in cal_set]
        cal = calibrate(subset(val, cal_set))
        row = dict(calibration_passwords=cal_set, **{k: cal[k] for k in ("tau_pwd", "tau_b", "w_c", "tau_f")})
        for setting, scores in test.items():
            for cat, sc in subset(scores, eval_set).items():
                ok = accept(cal, sc)
                pooled[setting][cat][0] += int(ok.sum()); pooled[setting][cat][1] += len(ok)
                row[f"{setting}:{cat}"] = round(float(ok.mean()), 4)
        g = subset(test["single"], eval_set)["genuine"]
        for pw, ok in zip([a.split("/")[1] for a in g["account"]], accept(cal, g)):
            per_password[pw][0] += int(ok); per_password[pw][1] += 1
        row["tau_f"] = None if math.isinf(row["tau_f"]) else row["tau_f"]
        splits.append(row)
    rate = lambda c: dict(accepted=c[0], requests=c[1], rate=round(c[0] / c[1], 4))
    return dict(splits=len(splits), **{s: {cat: rate(c) for cat, c in d.items()} for s, d in pooled.items()},
                single_genuine_per_password=dict(sorted((pw, rate(c)) for pw, c in per_password.items())),
                tau_pwd_range=[min(r["tau_pwd"] for r in splits), max(r["tau_pwd"] for r in splits)],
                tau_b_range=[min(r["tau_b"] for r in splits), max(r["tau_b"] for r in splits)],
                per_split=splits)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cal-passwords", choices=("all", "cv"), default="all",
                   help="'all' (deployed thresholds) or 'cv' (all 20 3-of-6 password splits pooled; writes only the report)")
    p.add_argument("--no-write", action="store_true", help="do not overwrite weights/calibration.json")
    a = p.parse_args()
    t0 = time.time()
    bank = Bank(rgb_records())
    check_cohort_file(bank)
    air_val, air_test = Bank(load_air25("validation")), Bank(load_air25("test"))
    (ROOT / "reports").mkdir(exist_ok=True)
    meta = dict(data="dual-camera RGB trajectories", free_users=FREE_USERS, background_cohort=COHORT_USERS,
                negatives="background cohort + other registered users + synthesized training writers",
                password_weights=C.PASSWORD_WEIGHTS.name, behavior_weights=C.BEHAVIOR_WEIGHTS.name)
    if a.cal_passwords == "cv":
        result = dict(meta, **cross_fit(bank, air_val, air_test))
        out = ROOT / "reports" / "evaluation_cal-cv.json"
        out.write_text(json.dumps(result, indent=1))
        for setting in ("single", "both"):
            print(f"{setting:8s}", json.dumps({k: v["rate"] for k, v in result[setting].items()}))
        print("tau_pwd range", result["tau_pwd_range"], "tau_b range", result["tau_b_range"], "->", out, f"({time.time() - t0:.0f}s)")
        return
    cal_req = accounts(bank, ALL_PASSWORDS, air_val, "single")
    cal = calibrate(cal_req)
    cal.update(meta, calibration_passwords=ALL_PASSWORDS, calibration_setting="single", floor_quantile=FLOOR_QUANTILE,
               alpha=ALPHA, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
               rule="accept iff s_c >= tau_pwd and s_b >= tau_b and w_c*z(s_c) + (1-w_c)*z(s_b) >= tau_f")
    # Evaluation requests are scored only now, with every threshold fixed.
    scores = {s: accounts(bank, ALL_PASSWORDS, air_test, s) for s in ("single", "both")}
    evaluation = dict(meta, calibration={k: cal[k] for k in ("tau_pwd", "tau_b", "w_c", "tau_f", "standardization")},
                      calibration_requests=report(cal, cal_req),
                      **{s: report(cal, sc) for s, sc in scores.items()},
                      threshold_free_auc={s: threshold_free(cal, sc) for s, sc in scores.items()},
                      per_account={s: per_account(cal, sc) for s, sc in scores.items()})
    out = ROOT / "reports" / "evaluation_cal-all.json"
    out.write_text(json.dumps(evaluation, indent=1))
    if not a.no_write:
        C.CALIBRATION.write_text(json.dumps(cal, indent=1))
    print(json.dumps({k: cal[k] for k in ("tau_pwd", "tau_b", "w_c", "tau_f")}))
    for part in ("single", "both"):
        print(f"{part:8s}", json.dumps({k: round(v["dual_factor"], 3) for k, v in evaluation[part].items() if "dual_factor" in v}))
    print(f"-> {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
