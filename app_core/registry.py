"""Model registry defining the four numbered FEEDER-24 models and their metadata."""
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ModelSpec:
    key: str
    order: int
    folder_name: str
    label: str
    short_name: str
    color: str
    tagline: str
    task_a_summary: str
    task_b_summary: str
    task_c_summary: str
    weight_size: str
    typical_runtime: str
    trip_cutoff: str
    submission_relpath: str
    model_card_relpath: str
    readme_relpath: str
    cli_example: str

    @property
    def folder(self) -> Path:
        return REPO_ROOT / self.folder_name

    @property
    def submission_dir(self) -> Path:
        return REPO_ROOT / self.submission_relpath

    @property
    def model_card_path(self) -> Path:
        return REPO_ROOT / self.model_card_relpath

    @property
    def readme_path(self) -> Path:
        return REPO_ROOT / self.readme_relpath


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="codex",
        order=1,
        folder_name="01_codex",
        label="01 · Codex",
        short_name="Codex",
        color="#1E40AF",
        tagline="Fast pure-NumPy boosted trees, pooled ridge demand, and 36-state beam search.",
        task_a_summary="85 shallow boosted trees exported to NumPy; cutoff 0.165.",
        task_b_summary="Category-pooled robust ridge regression with 7-day level and shape adjustment.",
        task_c_summary="36-state deterministic beam search with pickup and penalty accounting.",
        weight_size="0.18 MiB",
        typical_runtime="~1.8 s (15 windows)",
        trip_cutoff="0.165",
        submission_relpath="01_codex/submissions",
        model_card_relpath="01_codex/MODEL_CARD.md",
        readme_relpath="01_codex/README.md",
        cli_example="python 01_codex/feeder24.py predict --test /path/to/data/test --out outputs/codex",
    ),
    ModelSpec(
        key="agy",
        order=2,
        folder_name="02_agy",
        label="02 · AGY",
        short_name="AGY",
        color="#0F766E",
        tagline="Four-family super-ensemble (LGBM, XGB, CatBoost, NN) with Monte Carlo beam planner.",
        task_a_summary="Log-odds blend of LightGBM, XGBoost, CatBoost, and residual NN; cutoff 0.1325.",
        task_b_summary="Feeder-category and workday-weighted blend of GBDTs and residual NN.",
        task_c_summary="32-candidate beam search polished over 400 correlated demand scenarios.",
        weight_size="161.6 MiB",
        typical_runtime="~25 s (15 windows)",
        trip_cutoff="0.1325",
        submission_relpath="02_agy/submissions/sub3_final",
        model_card_relpath="02_agy/MODEL_CARD.md",
        readme_relpath="02_agy/README.md",
        cli_example=(
            "cd 02_agy && python -m src.predict --input-dir /path/to/data/test "
            "--static-dir /path/to/data --output-dir ../outputs/agy"
        ),
    ),
    ModelSpec(
        key="retro",
        order=3,
        folder_name="03_retro",
        label="03 · Retro",
        short_name="Retro",
        color="#D97706",
        tagline="Compact v4 pruned ensemble with empirical-Bayes priors and piecewise-linear HiGHS MILP.",
        task_a_summary="5-model pruned classifier blend with OOF empirical-Bayes priors; cutoff 0.214.",
        task_b_summary="3-model pruned blend (CatBoost cap-norm residual + LightGBM log-ratio + CatBoost).",
        task_c_summary="Convex piecewise-linear expected-overload MILP solved with HiGHS.",
        weight_size="6.5 MiB",
        typical_runtime="~21 s (15 windows)",
        trip_cutoff="0.214",
        submission_relpath="03_retro/submissions/sub4",
        model_card_relpath="03_retro/MODEL_CARD.md",
        readme_relpath="03_retro/README.md",
        cli_example=(
            "cd 03_retro && python src/predict_folder.py --input_dir /path/to/data/test "
            "--root_data_dir /path/to/data --output_dir ../outputs/retro"
        ),
    ),
    ModelSpec(
        key="hybrid",
        order=4,
        folder_name="04_hybrid",
        label="04 · Hybrid",
        short_name="Hybrid",
        color="#BE123C",
        tagline="Three-model meta-ensemble combining Codex, AGY, and Retro with uncertainty-aware dispatch.",
        task_a_summary="Calibrated log-odds blend (0.25 AGY, 0.10 Codex, 0.65 Retro); cutoff 0.132.",
        task_b_summary="Agreement-weighted 3-model demand blend with weather-matched historical adjustment.",
        task_c_summary="Two-pass 24-state beam search + feeder DP sized from cross-model disagreement.",
        weight_size="0.22 MiB + siblings",
        typical_runtime="~45 s cold / ~1.3 s fused",
        trip_cutoff="0.132",
        submission_relpath="04_hybrid/submissions",
        model_card_relpath="04_hybrid/MODEL_CARD.md",
        readme_relpath="04_hybrid/README.md",
        cli_example=(
            "python 04_hybrid/predict.py --test /path/to/data/test "
            "--static /path/to/data --out outputs/hybrid"
        ),
    ),
)

MODEL_BY_KEY: dict[str, ModelSpec] = {spec.key: spec for spec in MODEL_SPECS}
MODEL_KEYS: tuple[str, ...] = tuple(spec.key for spec in MODEL_SPECS)

SCENARIOS: dict[str, tuple[str, str]] = {
    "tight_supply": (
        "Tight supply",
        "Constrained station supply testing load-shedding cost, pickup, and breaker protection.",
    ),
    "meter_disruptions": (
        "Meter disruptions",
        "Gaps, duplicate readings, and mid-window kW/MW unit switches testing data cleaning.",
    ),
    "seasonal": (
        "Seasonal demand",
        "Shifted seasonal load curves testing demand generalization and trip calibration.",
    ),
}
