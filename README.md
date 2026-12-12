# EventSign – trajectory input

Enroll and verify users from air-writing trajectories. Each trajectory goes straight into the EventSign password and behavior models; no event processing or tracking is done. The fused decision is ACCEPT or REJECT.

Users decide for themselves whether to enroll: one user, several, or none per password. A background cohort (user3, user4; passwords F8J2W7, M2H9, R4T5) is pre-enrolled in `weights/cohort.npz`. It serves only as negative samples and cannot enroll or verify.

## Setup

- Python 3.11 with the packages in `requirements.txt` (torch, numpy, scikit-learn).
- `gcc`, used once to compile `eventsign/csrc/dtw.c` on first run.
- `eventsign.sh` uses `.venv/bin/python` in this folder if it exists, otherwise `python3`. Set `PYTHON=/path/to/python` to use another interpreter.
- A GPU is optional. Select one with `CUDA_VISIBLE_DEVICES`; without one, the CPU is used.

## Docker

The image contains Python, the pinned packages and the compiled DTW library. The host needs only Docker, and you must have permission to run it.

Build the image once, from this folder:

```bash
docker build -t eventsign .                                       # CPU
docker build -t eventsign:gpu --build-arg TORCH_VARIANT=cu128 .   # NVIDIA GPU
```

`docker-run.sh` takes the same arguments as `eventsign.sh`:

```bash
./docker-run.sh demo > reports/demo.log
./docker-run.sh enroll --user alice --password F8J2W7 a1.csv a2.csv a3.csv
./docker-run.sh verify --user alice q.csv
IMAGE=eventsign:gpu GPUS=all ./docker-run.sh demo                 # GPU image
```

- The current directory is mounted read-only. Input files must be inside it, given by relative paths.
- Profiles go to `profiles/` in this folder, the same directory `eventsign.sh` uses, and are owned by you. To use another directory, set `EVENTSIGN_PROFILES=DIR` instead of passing `--profiles`. The output shows profile paths as the container sees them (`/app/profiles/...`).
- The GPU image needs the NVIDIA Container Toolkit on the host.
- On CPU the demo gives the same decisions and printed scores as on GPU. It took under 2 minutes on a 384-core server; expect longer on fewer cores.
- Without the wrapper: `docker run --rm eventsign demo`; `docker run --rm eventsign help` lists the commands.

## Enroll

Enrollment takes exactly 3 trajectories of the same password and writes `profiles/<user>.npz`:

```bash
./eventsign.sh enroll --user alice --password F8J2W7  a1.csv a2.csv a3.csv
```

Each new account is trained against three sources of negatives, all with the same password:

| Source | Count |
|---|---|
| Background cohort (`weights/cohort.npz`) | 10 (2 users × 5 sessions) |
| Accounts already enrolled in the profile directory | 3 per account |
| Negatives synthesized from training writers | 30 |

The enroll output lists the counts, for example:

```
negatives: 43 = background cohort 10 (2 users) + registered users 3 (user1-pw1) + synthesized 30
```

- The thresholds assume a background cohort. Use one of its passwords (F8J2W7, M2H9, R4T5). Other passwords still enroll, but without cohort negatives.
- A profile does not update when someone enrolls the same password later. Re-enroll it to add the newcomer as negatives.
- One profile holds one password. Use a separate user name per password, such as `alice-pw1` and `alice-pw2`.

## Verify

Verification checks one or more trajectories against an enrolled user:

```bash
./eventsign.sh verify --user alice q.csv                  # full report per trajectory
./eventsign.sh verify --user alice q1.csv q2.csv q3.csv   # several at once
./eventsign.sh verify --user alice --brief q*.csv         # one line per trajectory
./eventsign.sh verify --user alice --json q.csv           # one JSON object per trajectory
```

Example output:

```
[verify] user=alice
  q.csv: 199 points
  password score  s_c = 0.9339   floor tau_pwd = 0.5810   pass
  behavior score  s_b = 0.9302   floor tau_b   = 0.7907   pass   (neural 0.865 -> F 0.86; SVM 0.224 -> F 1.00)
  fused score     S_f = 1.0401   tau_f         = -inf   pass   (w_c = 0.50)
RESULT: ACCEPT
```

A trajectory is accepted only when it passes all three checks.

**Exit codes**

| Code | Meaning |
|---|---|
| 0 | All trajectories accepted |
| 1 | At least one rejected |
| 2 | Bad input or unknown user |

## Global option

`--profiles DIR` sets the profile directory (default `./profiles`). Put it before the mode:

```bash
./eventsign.sh --profiles my_profiles enroll ...
```

## Trajectory files

| Format | Content |
|---|---|
| `.csv` | Header row containing `x,y,t`. Other columns are ignored. |
| `.npy` | Array of shape `(N, 3)`: x, y, t |
| `.npz` | Key `trajectory`, shape `(N, 3)` |

- Units are free: pixels or normalized coordinates, any time unit.
- Time is rescaled to a 10 s span internally.
- A trajectory needs at least 3 points.

## Demo

```bash
./demo.sh > reports/demo.log      # about 3 minutes on one GPU
```

The demo uses the two users in `data/` (user1, user2) and three passwords. It runs three scenarios, each with its own profile directory under `demo_profiles/`:

| Scenario | Who enrolls |
|---|---|
| A | only user1 |
| B | only user2 |
| C | both: user1 first, then user2 |

For each account:
- **Enrollment:** sessions 1–3 of that password.
- **Should be accepted:** the owner's sessions 4–5.
- **Should be rejected:**
  - the other user writing the same password (A, B: not enrolled, sessions 1–5; C: enrolled, sessions 4–5);
  - the owner writing one of the other two passwords.

It ends with a summary table. `demo_profiles/` is rebuilt on every run.

**Demo data layout**

```
data/<user>/<password>/s1.csv … s5.csv   user1, user2  (F8J2W7, M2H9, R4T5)
data/manifest.json                       source file name and SHA-256 of every file
```
