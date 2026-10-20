import argparse
import os
import random
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, help="a variant in config.toml")
    ap.add_argument("--config", type=Path, default=HERE / "config.toml")
    a = ap.parse_args()
    cfg = tomllib.loads(a.config.read_text())
    train = cfg["train"]
    run_name = f"{train['run_prefix']}-{a.variant}"

    # The recipe's arguments, plus the variant's MolParser source and this run's output
    args = dict(train["args"])
    if cfg["variants"][a.variant]["splits"]:
        molparser_dir = cfg["molparser"]["out_dir"].format(variant=a.variant)
        args |= {"realimg_csv": f"{molparser_dir}/train.csv", "realimg_image_root": molparser_dir}
    args |= {
        "output_dir": str(Path(os.environ["GLYPH_DATA_ROOT"]) / train["checkpoint_dir"] / run_name),
        "run_name": run_name,
        "git_commit": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=HERE,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
    }

    # torchrun over one node; boolean arguments are bare flags
    cmd = [
        Path(sys.executable).parent / "torchrun", "--standalone", f"--nproc_per_node={train['nproc_per_node']}",
        "--master_port", str(29500 + random.randrange(2000)), "-m", "glyph.ocsr.train",
    ]  # fmt: skip
    for k, v in args.items():
        cmd += [f"--{k}"] if v is True else [f"--{k}", str(v)]
    print(" ".join(map(str, cmd)), flush=True)
    os.execv(cmd[0], [str(c) for c in cmd])


if __name__ == "__main__":
    main()
