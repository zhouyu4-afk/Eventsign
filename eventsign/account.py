"""Sec. 6.1-6.3: account profile built from three enrollment attempts, and query scoring.

Profile contents
  password template     z_ref = normalize(mean_k z_k)                         (Sec. 6.2)
  behavior prototype    e_ref = normalize(mean_k e_k)                          (Sec. 6.3, neural)
  DTW template          first attempt as reference, the others DTW-aligned to it,
                        pointwise mean and per-point standard deviation        (Sec. 6.3, local)
  account SVM           linear SVM on 64-window x 9-feature mean |residual| vectors;
                        16 Gaussian copies per positive, noise = window-mean uncertainty;
                        negatives = pre-enrolled background cohort with the same password,
                        other registered users with the same password, and trajectories
                        synthesized from training writers' single characters
  score references      leave-one-attempt-out (out-of-fold) neural and SVM scores of
                        positives and negatives; their pooled empirical CDFs map query
                        scores to [0, 1]: s_b = 0.5 F_NN + 0.5 F_SVM
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC

from . import config as C
from . import encoders
from .native import dtw_align
from .negatives import CharLibrary, synthetic_negatives
from .trajectory import behavior_features, password_features, rescale_time

_models = {}


def models(device: str | None = None):
    if not _models:
        import torch
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        _models["password"] = encoders.load(C.PASSWORD_WEIGHTS, dev)
        _models["behavior"] = encoders.load(C.BEHAVIOR_WEIGHTS, dev)
    return _models["password"], _models["behavior"]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def password_digest(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def profile_key(digest: str, B: np.ndarray) -> tuple:
    """Seed key of an account's SVM augmentation: password digest + enrollment data, so the same
    enrollment gives the same profile whatever the account is called."""
    return (digest, hashlib.sha256(np.ascontiguousarray(B, np.float32).tobytes()).hexdigest()[:16])


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).digest()[:8], "little")


def cdf(reference: np.ndarray, value) -> np.ndarray:
    reference = np.sort(np.asarray(reference, np.float64))
    return np.searchsorted(reference, value, side="right") / len(reference)


# ---------------------------------------------------------------- Sec. 6.3 local branch
def aligned_template(sequences: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    first = np.ascontiguousarray(sequences[0], np.float32)
    samples = np.stack([first] + [dtw_align(first, s)[0] for s in sequences[1:]]).astype(np.float64)
    return samples.mean(axis=0).astype(np.float32), samples.std(axis=0, ddof=1)


def window_means(x: np.ndarray) -> np.ndarray:
    """(K, N, 9) -> (K, 64*9): mean over 64 fixed temporal windows."""
    edges = np.arange(C.SVM_WINDOWS + 1) * x.shape[1] // C.SVM_WINDOWS
    return np.stack([x[:, edges[i]:edges[i + 1]].mean(axis=1, dtype=np.float64) for i in range(C.SVM_WINDOWS)], axis=1).reshape(len(x), -1)


def residual_vectors(sequences: np.ndarray, template: np.ndarray) -> np.ndarray:
    residual = np.stack([np.abs(dtw_align(template, s)[0] - template) for s in sequences])
    return window_means(residual)


def fit_svm(positive: np.ndarray, negative: np.ndarray, uncertainty: np.ndarray, seed: int) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    noise_std = window_means(uncertainty[None])[0] * C.SVM_NOISE_SCALE
    augmented = np.repeat(positive, C.SVM_AUGMENT, axis=0) + rng.normal(size=(len(positive) * C.SVM_AUGMENT, positive.shape[1])) * noise_std
    x = np.concatenate([augmented, negative])
    y = np.r_[np.ones(len(augmented), np.int8), -np.ones(len(negative), np.int8)]
    clf = SVC(kernel="linear", C=C.SVM_C, class_weight="balanced", tol=1e-3, max_iter=20000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(x, y)
    return clf.coef_[0].astype(np.float64), float(clf.intercept_[0])


# ---------------------------------------------------------------- features
def featurize(trajectories) -> tuple[np.ndarray, np.ndarray]:
    """List of (M, 3) trajectories -> (password embeddings, behavior feature sequences)."""
    pwd_model, _ = models()
    z = encoders.embed(pwd_model, [password_features(t) for t in trajectories])
    b = np.stack([behavior_features(t) for t in trajectories])
    return z, b


def behavior_embed(sequences: np.ndarray) -> np.ndarray:
    _, beh_model = models()
    return encoders.embed(beh_model, list(sequences))


# ---------------------------------------------------------------- negatives
def registered_negatives(profile_dir: Path, user: str, digest: str):
    """Behavior sequences of other registered users with the same password, grouped by slot."""
    slots, owners = [[], [], []], []
    for path in sorted(Path(profile_dir).glob("*.npz")):
        with np.load(path) as f:
            meta = json.loads(str(f["meta"]))
            if meta["user"] == user or meta["password_sha256"] != digest:
                continue
            for k, seq in enumerate(f["enroll_behavior"]):
                slots[k % 3].append(seq)
        owners.append(meta["user"])
    return slots, owners


def cohort_slot(session: int) -> int:
    """Background-cohort session (0-based) -> enrollment slot, so every leave-one-out fold
    holds out part of every cohort user."""
    return session % C.N_ENROLL


def cohort_negatives(digest: str):
    """Pre-enrolled background cohort (weights/cohort.npz, built by tools/build_cohort.py):
    behavior sequences of the cohort users for this password, grouped by slot."""
    if not C.COHORT.exists():
        return [[], [], []], []
    with np.load(C.COHORT) as f:
        keys = [f"{digest}_{k}" for k in range(C.N_ENROLL)]
        if keys[0] not in f.files:
            return [[], [], []], []
        return [list(f[k]) for k in keys], json.loads(str(f["meta"]))["users"]


def synthetic_slots(password: str):
    """Sec. 6.3 synthesized negatives (training writers' single characters), grouped by slot."""
    return [[behavior_features(rescale_time(t)) for t in slot] for slot in synthetic_negatives(CharLibrary(), password)]


def assemble_negatives(cohort, registered, synthetic) -> list[np.ndarray]:
    """Per slot, in this order: background cohort, other registered users, synthesized writers.
    tools/calibrate.py uses the same function, so thresholds and enrollment see identical banks."""
    return [np.stack(list(c) + list(r) + list(s)).astype(np.float32) for c, r, s in zip(cohort, registered, synthetic)]


def negative_bank(password: str, user: str, profile_dir: Path):
    """Return (3 slots of negative behavior sequences, description) for a new account:
    background cohort with this password + other registered users with this password (Sec. 6.3)
    + trajectories synthesized from training writers (3 slots x 10)."""
    digest = password_digest(password)
    cohort, cohort_users = cohort_negatives(digest)
    registered, owners = registered_negatives(profile_dir, user, digest)
    synthetic = synthetic_slots(password)
    slots = assemble_negatives(cohort, registered, synthetic)
    count = lambda x: sum(map(len, x))
    return slots, dict(cohort=count(cohort), cohort_users=cohort_users, registered=count(registered), users=owners,
                       synthetic=count(synthetic), count=count(slots))


# ---------------------------------------------------------------- enrollment
def build_profile(z: np.ndarray, B: np.ndarray, E: np.ndarray, N: list[np.ndarray], N_embed: list[np.ndarray], key) -> dict:
    """Account model from 3 enrollment attempts (password embeddings z, behavior sequences B and
    embeddings E) and 3 slots of negative behavior sequences N (with embeddings N_embed)."""
    # Out-of-fold references: hold out attempt k and negative slot k, fit on the rest.
    nn_pos, nn_neg, svm_pos, svm_neg = [], [], [], []
    for held in range(C.N_ENROLL):
        keep = [k for k in range(C.N_ENROLL) if k != held]
        proto = _normalize(E[keep].mean(axis=0))
        nn_pos.append(float(E[held] @ proto))
        nn_neg.extend((N_embed[held] @ proto).tolist())
        template, uncertainty = aligned_template(B[keep])
        train_neg = np.concatenate([N[k] for k in keep])
        w, b = fit_svm(residual_vectors(B[keep], template), residual_vectors(train_neg, template), uncertainty,
                       _seed("svm", key, held))
        svm_pos.append(float(residual_vectors(B[held:held + 1], template)[0] @ w + b))
        svm_neg.extend((residual_vectors(N[held], template) @ w + b).tolist())
    # Final account model on all three attempts and all negatives.
    template, uncertainty = aligned_template(B)
    w, b = fit_svm(residual_vectors(B, template), residual_vectors(np.concatenate(N), template), uncertainty,
                   _seed("svm", key, "final"))
    return dict(z_ref=_normalize(z.mean(axis=0)).astype(np.float32), e_ref=_normalize(E.mean(axis=0)).astype(np.float32),
                template=template, uncertainty=uncertainty.astype(np.float32), svm_w=w, svm_b=np.float64(b),
                nn_reference=np.sort(np.r_[nn_pos, nn_neg]), svm_reference=np.sort(np.r_[svm_pos, svm_neg]),
                enroll_behavior=B, oof=dict(nn_pos=nn_pos, svm_pos=svm_pos))


def enroll(user: str, password: str, trajectories, profile_dir=C.DEFAULT_PROFILES, sources=None) -> dict:
    if len(trajectories) != C.N_ENROLL:
        raise ValueError(f"enrollment needs exactly {C.N_ENROLL} attempts, got {len(trajectories)}")
    profile_dir = Path(profile_dir)
    path = profile_dir / f"{safe_name(user)}.npz"
    digest = password_digest(password)
    z, B = featurize(trajectories)                                   # (3,128), (3,96,9)
    E = behavior_embed(B)                                            # (3,128)
    N, neg_info = negative_bank(password, user, profile_dir)
    profile = build_profile(z, B, E, N, [behavior_embed(n) for n in N], profile_key(digest, B))
    oof = profile.pop("oof")
    meta = dict(user=user, password_sha256=digest, password_length=len(password), created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                negatives=neg_info, sources=[str(s) for s in (sources or [])],
                enrollment_password_similarity=[float(v) for v in z @ profile["z_ref"]], oof=oof,
                models={p.name: sha256_file(p) for p in (C.PASSWORD_WEIGHTS, C.BEHAVIOR_WEIGHTS)})
    profile_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, **profile, meta=np.array(json.dumps(meta)))
    return dict(profile, meta=meta, path=str(path))


def safe_name(user: str) -> str:
    name = "".join(c if c.isalnum() or c in "-_." else "_" for c in user)
    if not name or name.startswith("."):
        raise ValueError(f"invalid user name {user!r}")
    return name


def load_profile(user: str, profile_dir=C.DEFAULT_PROFILES) -> dict:
    path = Path(profile_dir) / f"{safe_name(user)}.npz"
    if not path.exists():
        raise FileNotFoundError(f"no profile for user {user!r} in {profile_dir}; enroll first")
    with np.load(path) as f:
        profile = {k: f[k] for k in f.files}
    profile["meta"] = json.loads(str(profile["meta"]))
    return profile


# ---------------------------------------------------------------- query scoring
def _rowdot(M: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Row-wise dot products in float64. Unlike a float32 matrix-vector product, each row's result
    does not depend on how many rows are scored together, so a query scores the same in
    tools/calibrate.py (many at once) as in `verify` (one at a time)."""
    return (np.atleast_2d(np.asarray(M, np.float64)) * np.asarray(v, np.float64)).sum(axis=-1)


def score_features(profile: dict, z: np.ndarray, B: np.ndarray, E: np.ndarray) -> dict:
    """Scores of queries given their password embeddings, behavior sequences and embeddings."""
    s_c = _rowdot(z, profile["z_ref"])                               # Sec. 6.2, Eq. (12)
    nn = _rowdot(E, profile["e_ref"])                                # Sec. 6.3 neural branch
    svm = _rowdot(residual_vectors(B, profile["template"]), profile["svm_w"]) + float(profile["svm_b"])
    f_nn = cdf(profile["nn_reference"], nn); f_svm = cdf(profile["svm_reference"], svm)
    return dict(password=s_c.astype(np.float64), behavior=0.5 * f_nn + 0.5 * f_svm, behavior_neural=nn.astype(np.float64),
                behavior_svm=svm, behavior_neural_cdf=f_nn, behavior_svm_cdf=f_svm)   # Eq. (14)


def score(profile: dict, trajectory: np.ndarray) -> dict:
    z, B = featurize([trajectory])
    return {k: float(v[0]) for k, v in score_features(profile, z, B, behavior_embed(B)).items()}
