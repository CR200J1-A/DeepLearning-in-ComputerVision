"""Run all three splits sequentially; stop immediately if a split fails."""
import subprocess
import sys
from pathlib import Path

script = Path(__file__).resolve().with_name("extract_features.py")
if __name__ == "__main__":
    for split in ("train", "val", "test"):
        print(f"Starting {split}", flush=True)
        subprocess.run([sys.executable, str(script), "--split", split, *sys.argv[1:]], check=True)
