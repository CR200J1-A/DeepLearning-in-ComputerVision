from pathlib import Path
import sys
import train_full

if __name__ == "__main__":
    sys.argv[0] = str(Path(__file__).with_name("train_full.py"))
    if "--models" not in sys.argv:
        sys.argv.extend(["--models", "basic"])
    train_full.main()
