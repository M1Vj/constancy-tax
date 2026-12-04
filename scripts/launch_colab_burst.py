#!/usr/bin/env python3
"""Stage minimal source+config bundle and launch an atomic <=40m Colab burst via external lease broker.

Zero personal accounts, emails, or secrets are stored in this repository; pass the local lease
broker script path via --lease-broker (or COLAB_LEASE_BROKER env var).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch atomic CONSTANCY-TAX Colab GPU burst.")
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--stage", choices=["stage0", "core", "deepdive"], default="stage0")
    parser.add_argument("--gpu", default="A100")
    parser.add_argument("--high-mem", action="store_true")
    parser.add_argument("--timeout", type=int, default=2700)
    parser.add_argument("--max-wall-sec", type=int, default=2400)
    parser.add_argument("--upgrade-transformers", action="store_true")
    parser.add_argument(
        "--lease-broker",
        default=os.environ.get("COLAB_LEASE_BROKER", ""),
        help="Path to external colab_lease.py broker script.",
    )
    args = parser.parse_args()

    if not args.lease_broker or not Path(args.lease_broker).is_file():
        raise FileNotFoundError(f"Valid --lease-broker script required, got: {args.lease_broker!r}")

    repo_root = Path(__file__).resolve().parents[1]
    results_local = repo_root / "results"
    results_local.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"ctax_{args.model_key}_") as tmp_str:
        tmp = Path(tmp_str)
        bundle = tmp / "bundle"
        bundle.mkdir()
        shutil.copytree(repo_root / "src", bundle / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(repo_root / "configs", bundle / "configs")
        # Copy existing checkpoints for THIS model only (enables fast idempotent --resume!)
        existing_model_res = results_local / args.model_key
        if existing_model_res.is_dir():
            shutil.copytree(existing_model_res, bundle / "results" / args.model_key)

        entrypoint = tmp / f"run_{args.model_key}_{args.stage}.py"
        upgrade_flag = "True" if args.upgrade_transformers else "False"
        entrypoint.write_text(
            f"""import os, subprocess, sys, traceback
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

remote_root = "/content/constancy-tax"
os.chdir(remote_root)
sys.path.insert(0, os.path.join(remote_root, "src"))

# Ensure required runtime dependencies (auto-upgrade transformers>=4.57 only when needed)
pkgs = ["pyyaml", "hf_transfer", "datasets", "accelerate", "scikit-learn", "scipy"]
try:
    import transformers as _tf
    from packaging.version import Version as _V
    if {upgrade_flag} or _V(_tf.__version__) < _V("4.57.0"):
        pkgs.append("transformers>=4.57.0")
except Exception:
    pkgs.append("transformers>=4.57.0")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

import torch, transformers
print(f"[colab] GPU={{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}} "
      f"VRAM={{torch.cuda.get_device_properties(0).total_memory/1e9:.1f}}GB "
      f"torch={{torch.__version__}} transformers={{transformers.__version__}}", flush=True)

from types import SimpleNamespace
from constancy_tax.runner import run_experiment

try:
    rc = run_experiment(SimpleNamespace(
        model_key={args.model_key!r},
        stage={args.stage!r},
        models_config=os.path.join(remote_root, "configs", "models.yaml"),
        results_dir=os.path.join(remote_root, "results"),
        max_wall_sec={float(args.max_wall_sec)},
        resume=True,
    ))
    print(f"[colab] Finished with rc={{rc}}", flush=True)
except Exception:
    traceback.print_exc()
    raise
""",
            encoding="utf-8",
        )

        cmd = [
            sys.executable,
            args.lease_broker,
            "run-script",
            "--project",
            "constancy-tax",
            "--session",
            f"ctax-{args.model_key[:10]}-{args.stage[:4]}",
            "--gpu",
            args.gpu,
            "--timeout",
            str(args.timeout),
            "--remote-dir",
            "/content/constancy-tax",
            "--sync-up",
            str(bundle),
            "--script",
            str(entrypoint),
            "--sync-down-remote",
            "/content/constancy-tax/results",
            "--sync-down-local",
            str(results_local),
        ]
        if args.high_mem:
            cmd.append("--high-mem")
        for attempt in range(1, 5):
            print(
                f"[launch] Running burst (attempt {attempt}/4): model={args.model_key} stage={args.stage} gpu={args.gpu}",
                flush=True,
            )
            proc = subprocess.run(cmd)
            if proc.returncode == 0:
                return 0
            # Check if any manifest or checkpoint was written before deciding to retry
            print(f"[launch] Burst attempt {attempt} exited with rc={proc.returncode}; retrying in 5s...", flush=True)
            import time as _time
            _time.sleep(5.0)
        return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
