"""Repository paths shared by the experiments and the figure script."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "experiments" / "results"

AUDITS_PRIMARY = RESULTS / "audits/primary_audit"
AUDITS_INITIAL = RESULTS / "audits/initial_runs"
OPTIMIZERS_RAM = RESULTS / "published_optimizers/ram"
OPTIMIZERS_COM = RESULTS / "published_optimizers/com"
WITNESS_RANK = RESULTS / "witness_rank"
