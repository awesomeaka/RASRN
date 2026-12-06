import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TRAIN_SCRIPT = SCRIPT_DIR / "train_rasrn.py"
OUTPUT_ROOT = Path(os.environ.get("RASRN_OUTPUT_ROOT", PROJECT_ROOT / "outputs")).expanduser().resolve()
OUTPUT_DIR = OUTPUT_ROOT / "rasrn_outputs"
RESULT_CSV = OUTPUT_DIR / "RASRN_redundant_results.csv"


def load_done(result_csv):
    done = set()
    if not result_csv.exists():
        return done
    with result_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rate = row["redundant_rate"]
                done.add((
                    row["dataset"],
                    int(row["bit_len"]),
                    f"{float(rate):g}",
                    int(row["seed"]),
                    int(row["epoch_count"]),
                    f"{float(row.get('classwise_gmm_residual_weight', 0.05)):g}",
                ))
            except (KeyError, ValueError):
                continue
    return done


def main():
    parser = argparse.ArgumentParser(
        description="Run RASRN experiments over datasets, redundancy ratios, and hash lengths."
    )
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--datasets", nargs="+", default=["flickr", "ms-coco", "nuswide21"])
    parser.add_argument("--bits", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--redundant_rates", type=float, nargs="+", default=[1.0, 1.5, 2.0, 2.5])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--gmm_residual_weight", type=float, default=0.05)
    parser.add_argument("--save_hash_codes", action="store_true")
    parser.add_argument("--skip_done", action="store_true")
    parser.add_argument(
        "--retries", type=int, default=1,
        help="Number of retries after a failed training job.",
    )
    parser.add_argument(
        "--continue_on_error", action="store_true",
        help="Continue with the remaining jobs after retries are exhausted.",
    )
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # Resolve relative output paths before changing the child's working directory.
    env["RASRN_OUTPUT_ROOT"] = str(OUTPUT_ROOT)
    done = load_done(RESULT_CSV) if args.skip_done else set()

    jobs = []
    for dataset in args.datasets:
        for redundant_rate in args.redundant_rates:
            for bit in args.bits:
                key = (
                    dataset, bit, f"{redundant_rate:g}", args.seed, args.epochs,
                    f"{args.gmm_residual_weight:g}",
                )
                if key in done:
                    print(
                        f"[Runner] SKIP done dataset={dataset} "
                        f"rr={redundant_rate:g} bit={bit}"
                    )
                    continue
                jobs.append((dataset, redundant_rate, bit))

    print(f"[Runner] total jobs={len(jobs)} result_csv={RESULT_CSV}")
    for job_id, (dataset, redundant_rate, bit) in enumerate(jobs, start=1):
        cmd = [
            args.python,
            str(TRAIN_SCRIPT),
            "--gpus", args.gpus,
            "--dataset", dataset,
            "--hash_dim", str(bit),
            "--redundant_rate", f"{redundant_rate:g}",
            "--seed", str(args.seed),
            "--epochs", str(args.epochs),
            "--gmm_residual_weight", f"{args.gmm_residual_weight:g}",
        ]
        if args.save_hash_codes:
            cmd.append("--save_hash_codes")
        print(
            f"[Runner] START {job_id}/{len(jobs)} dataset={dataset} "
            f"rr={redundant_rate:g} bit={bit}"
        )
        print("[Runner] CMD " + " ".join(cmd))
        if args.dry_run:
            continue
        for attempt in range(args.retries + 1):
            result = subprocess.run(cmd, cwd=str(SCRIPT_DIR), env=env, check=False)
            if result.returncode == 0:
                print(
                    f"[Runner] DONE {job_id}/{len(jobs)} dataset={dataset} "
                    f"rr={redundant_rate:g} bit={bit}"
                )
                break

            print(
                f"[Runner] FAIL dataset={dataset} rr={redundant_rate:g} "
                f"bit={bit} returncode={result.returncode} "
                f"attempt={attempt + 1}/{args.retries + 1}",
                file=sys.stderr,
            )
            if attempt < args.retries:
                print("[Runner] RETRY failed job", file=sys.stderr)
                continue
            if not args.continue_on_error:
                raise subprocess.CalledProcessError(result.returncode, cmd)


if __name__ == "__main__":
    main()
