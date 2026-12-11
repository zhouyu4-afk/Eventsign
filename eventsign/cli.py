"""Command line: enroll | verify (see eventsign.sh)."""
from __future__ import annotations

import argparse
import json
import sys

from . import config as C
from .trajectory import load


def cmd_enroll(args):
    from .account import enroll
    if len(args.inputs) != C.N_ENROLL:
        raise ValueError(f"enroll needs exactly {C.N_ENROLL} trajectories, got {len(args.inputs)}")
    print(f"[enroll] user={args.user}  password length={len(args.password)}")
    trajectories = []
    for path in args.inputs:
        trajectories.append(load(path))
        print(f"  {path}: {len(trajectories[-1])} points")
    print("  password template, behavior prototype, DTW template, account SVM (Sec. 6.1-6.3)")
    profile = enroll(args.user, args.password, trajectories, args.profiles, sources=args.inputs)
    meta = profile["meta"]; neg = meta["negatives"]
    cohort = (f"background cohort {neg['cohort']} ({len(neg['cohort_users'])} users)" if neg["cohort"]
              else "background cohort 0 (none for this password)")
    registered = (f"registered users {neg['registered']} ({', '.join(neg['users'])})" if neg["users"]
                  else "registered users 0 (no other account has this password)")
    print(f"  negatives: {neg['count']} = {cohort} + {registered} + synthesized {neg['synthetic']}")
    print("  enrollment password similarity to template: " + ", ".join(f"{v:.3f}" for v in meta["enrollment_password_similarity"]))
    print(f"  profile written: {profile['path']}")
    return 0


def cmd_verify(args):
    """One or more trajectories against the claimed account; one RESULT line per trajectory."""
    from .account import load_profile, score
    from .fusion import decide, load_calibration
    cal = load_calibration()
    profile = load_profile(args.user, args.profiles)
    ok = lambda b: "pass" if b else "FAIL"
    all_accepted = True
    for path in args.inputs:
        try:
            trajectory = load(path)
        except (ValueError, OSError) as exc:
            print(f"RESULT: REJECT   ({exc})   {path}" if args.brief else f"[verify] user={args.user}\n  {path}: {exc}\nRESULT: REJECT")
            all_accepted = False
            continue
        s = score(profile, trajectory)
        d = decide(s, cal)
        all_accepted &= bool(d["accept"])
        if args.json:
            print(json.dumps(dict(user=args.user, input=path, scores=s, **d, calibration=dict(
                tau_pwd=cal["tau_pwd"], tau_b=cal["tau_b"], w_c=cal["w_c"], tau_f=cal["tau_f"])), default=bool))
        elif args.brief:
            print(f"RESULT: {'ACCEPT' if d['accept'] else 'REJECT'}   s_c={s['password']:.3f} s_b={s['behavior']:.3f} "
                  f"S_f={d['fused']:+.3f}   {path}")
        else:
            print(f"[verify] user={args.user}")
            print(f"  {path}: {len(trajectory)} points")
            print(f"  password score  s_c = {s['password']:.4f}   floor tau_pwd = {cal['tau_pwd']:.4f}   {ok(d['checks']['password_floor'])}")
            print(f"  behavior score  s_b = {s['behavior']:.4f}   floor tau_b   = {cal['tau_b']:.4f}   {ok(d['checks']['behavior_floor'])}"
                  f"   (neural {s['behavior_neural']:.3f} -> F {s['behavior_neural_cdf']:.2f}; SVM {s['behavior_svm']:.3f} -> F {s['behavior_svm_cdf']:.2f})")
            print(f"  fused score     S_f = {d['fused']:.4f}   tau_f         = {cal['tau_f']:.4f}   {ok(d['checks']['fused_threshold'])}   (w_c = {cal['w_c']:.2f})")
            print("RESULT: " + ("ACCEPT" if d["accept"] else "REJECT"))
    return 0 if all_accepted else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog="eventsign", description="EventSign enrollment / verification from trajectories")
    p.add_argument("--profiles", default=str(C.DEFAULT_PROFILES), help="account profile directory")
    sub = p.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("enroll", help="3 trajectories -> account profile")
    e.add_argument("--user", required=True); e.add_argument("--password", required=True)
    e.add_argument("inputs", nargs="+", help="trajectories (.csv x,y,t / .npy / .npz)")
    v = sub.add_parser("verify", help="trajectory(ies) vs. a user's profile -> ACCEPT / REJECT for each")
    v.add_argument("--user", required=True)
    v.add_argument("--json", action="store_true", help="one JSON line per trajectory")
    v.add_argument("--brief", action="store_true", help="one 'RESULT: ... scores ... input' line per trajectory")
    v.add_argument("inputs", nargs="+", help="one or more trajectories (.csv x,y,t / .npy / .npz)")
    args = p.parse_args(argv)
    try:
        return cmd_enroll(args) if args.mode == "enroll" else cmd_verify(args)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        if args.mode == "verify":
            print("RESULT: REJECT")
        return 2


if __name__ == "__main__":
    sys.exit(main())
