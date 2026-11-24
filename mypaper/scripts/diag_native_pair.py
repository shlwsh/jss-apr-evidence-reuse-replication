"""兼容原生配对命令名；所有生成均委托唯一原生执行层。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.runner.native_pair import main, run_pair, validate_pair


if __name__ == "__main__":
    raise SystemExit(main())
