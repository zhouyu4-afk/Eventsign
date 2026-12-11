"""All fixed parameters of the trajectory-input EventSign pipeline, keyed to the paper."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
PASSWORD_WEIGHTS = WEIGHTS / "password_encoder.pth"     # fold-0 password encoder, unmodified
BEHAVIOR_WEIGHTS = WEIGHTS / "behavior_encoder.pth"     # fold-0 behavior encoder, unmodified
CHAR_LIBRARY = WEIGHTS / "char_library.npz"
CALIBRATION = WEIGHTS / "calibration.json"
COHORT = WEIGHTS / "cohort.npz"                 # pre-enrolled background cohort (negatives only)
DEFAULT_PROFILES = ROOT / "profiles"

# Sec. 5.3 trajectory representation
TIME_SPAN_S = 10.0                # encoders were trained on cadence normalized to 10 s
SEQ_LEN = 96                      # encoders were trained on 96 points
COORD_CLIP = 4.0

# Sec. 6.1 / 6.3 enrollment and account profile
N_ENROLL = 3
SVM_WINDOWS = 64                  # 64 temporal windows x 9 features = 576
SVM_AUGMENT = 16                  # Gaussian copies per positive residual vector
SVM_NOISE_SCALE = 1.0
SVM_C = 1.0
NEGATIVE_WRITERS_PER_SLOT = 10    # synthetic negatives: 3 slots x 10 training writers
