"""Locations shared by the scenario generators and the FinRL experiment launchers."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_home = Path.home()
_disk = Path("/mnt/sda") / _home.name
_default = (_disk if _disk.is_dir() else _home) / "timediff_finrl"
EXPERIMENT_ROOT = Path(os.environ.get("TIMEDIFF_FINRL_ROOT") or _default).expanduser().resolve()

if __name__ == "__main__":
    print(EXPERIMENT_ROOT)
