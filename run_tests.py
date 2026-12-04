import contextlib
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

OADMET_MODELS_IMAGE = "ghcr.io/openadmet/openadmet-models:main"
CONTAINER_MOUNT_POINT = "/home/mambauser/model"

# Limit inference inputs to a small smoke-test slice in CI so CPU-heavy models
# (especially TabPFN + Monroe) finish in minutes instead of hours. Set to 0 to
# run against the full input CSV.
MAX_INFERENCE_ROWS = int(os.environ.get("OADMET_CI_MAX_ROWS", "20"))
FALLBACK_INPUT_CSVS = ("compounds_for_inference.csv", "data/X_test.csv")
INPUT_PATH_RE = re.compile(r"--input-path(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|(\S+))")

# Persisted across CI runs (see .github/workflows/CI.yaml actions/cache step) so
# foundation weights aren't re-downloaded and unchanged model repos aren't re-cloned
CACHE_ROOT = Path(os.environ.get("OADMET_CI_CACHE_DIR", Path.home() / ".oadmet_ci_cache"))
CHEMPROP_CACHE = CACHE_ROOT / "chemprop"
OPENADMET_CACHE = CACHE_ROOT / "openadmet"
TABPFN_CACHE = CACHE_ROOT / "tabpfn"
MODEL_REPOS_CACHE = CACHE_ROOT / "model_repos"
SHA_STATE_FILE = CACHE_ROOT / "model_shas.json"


def load_sha_state(path: Path) -> dict[str, str]:
    """Load the last-seen HEAD sha per model, if the cache file exists."""
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def save_sha_state(path: Path, state: dict[str, str]) -> None:
    """Persist the last-seen HEAD sha per model for the next run to read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2))


def get_remote_head_sha(url: str) -> str:
    """Return the HEAD commit sha of a remote repo without cloning it."""
    result = subprocess.run(
        ["git", "ls-remote", url, "HEAD"],
        check=True, capture_output=True, text=True,
    )
    return result.stdout.split()[0]


def ensure_model_repo(name: str, url: str, sha_state: dict[str, str]) -> Path:
    """
    Return a local checkout of a model repo, reusing the cached clone when the
    remote HEAD sha hasn't moved since the last run (HF repos carry large LFS
    weight files, so re-cloning an unchanged repo is pure wasted bandwidth).
    """
    repo_dir = MODEL_REPOS_CACHE / name
    remote_sha = get_remote_head_sha(url)

    if sha_state.get(name) == remote_sha and repo_dir.is_dir():
        print(f"    (unchanged since last run at {remote_sha[:8]}, reusing cached checkout)")
        # Wipe any output artifacts the previous inference run left behind so
        # this run starts from the same clean tree a fresh clone would give
        subprocess.run(["git", "checkout", "--", "."], cwd=repo_dir, check=True, capture_output=True)
        subprocess.run(["git", "clean", "-fdx"], cwd=repo_dir, check=True, capture_output=True)
        return repo_dir

    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", url, str(repo_dir)],
                   check=True, capture_output=True)
    sha_state[name] = remote_sha
    return repo_dir


def find_inference_csv(repo_dir: Path) -> Path | None:
    """Locate the input CSV used by run_model_inference.sh inside a model repo."""
    script = repo_dir / "run_model_inference.sh"
    if script.is_file():
        match = INPUT_PATH_RE.search(script.read_text(encoding="utf-8", errors="replace"))
        if match:
            rel_path = next(g for g in match.groups() if g is not None)
            candidate = (repo_dir / rel_path).resolve()
            if candidate.is_file() and repo_dir.resolve() in candidate.parents:
                return candidate

    for rel_path in FALLBACK_INPUT_CSVS:
        candidate = repo_dir / rel_path
        if candidate.is_file():
            return candidate
    return None


@contextlib.contextmanager
def limit_inference_csv(repo_dir: Path, max_rows: int) -> Iterator[None]:
    """
    Temporarily truncate the model's inference input CSV to `max_rows` data rows
    for smoke testing, then restore the original file so cached checkouts stay clean.
    """
    if max_rows <= 0:
        yield
        return

    csv_path = find_inference_csv(repo_dir)
    if csv_path is None:
        yield
        return

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            yield
            return
        rows = []
        has_more = False
        for row in reader:
            if len(rows) < max_rows:
                rows.append(row)
            else:
                has_more = True
                break

    if not has_more:
        yield
        return

    with TemporaryDirectory() as backup_dir:
        backup_path = Path(backup_dir) / csv_path.name
        shutil.copy2(csv_path, backup_path)
        try:
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(rows)
            print(
                f"    (smoke test: sliced {csv_path.resolve().relative_to(repo_dir.resolve())} to {len(rows)} rows)",
                flush=True,
            )
            yield
        finally:
            shutil.copy2(backup_path, csv_path)


def run_docker(local_path: Path) -> None:
    for cache_dir in (CHEMPROP_CACHE, OPENADMET_CACHE, TABPFN_CACHE):
        cache_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "docker", "run", "--rm",
        "--user", "root",
        "-v", f"{local_path.resolve()}:{CONTAINER_MOUNT_POINT}:rw",
        # Shared weight caches: chemprop's CheMeleon foundation checkpoint,
        # openadmet's Monroe checkpoint, and TabPFN's foundation weights all
        # land under these fixed paths; mounting them turns a download per
        # model run into a download once per cache lifetime
        "-v", f"{CHEMPROP_CACHE}:/root/.chemprop:rw",
        "-v", f"{OPENADMET_CACHE}:/root/.openadmet:rw",
        "-v", f"{TABPFN_CACHE}:/root/.cache/tabpfn:rw",
    ]
    # TabPFN-backed models download foundation weights at load time, gated behind
    # Prior Labs' own license acceptance; forward the token so that succeeds
    tabpfn_token = os.environ.get("TABPFN_TOKEN")
    if tabpfn_token:
        cmd += ["-e", f"TABPFN_TOKEN={tabpfn_token}"]
    cmd += [
        "-e", "TABPFN_MODEL_CACHE_DIR=/root/.cache/tabpfn",
        # "--runtime", "nvidia",
        # "--gpus", "all", # not used but included to mimic execution configuration
    ]

    cmd += [
        OADMET_MODELS_IMAGE,
        "/bin/bash", "-c", f"cd {CONTAINER_MOUNT_POINT} && ./run_model_inference.sh && rm -rf {CONTAINER_MOUNT_POINT}/lightning_logs"
    ]
    subprocess.run(cmd, check=True)

# def run_anvil(local_path):
#     # Runs anvil in the context of the cloned directory
#     subprocess.run(["openadmet", "anvil", "run", "."], cwd=local_path, check=True)

def test_runner(models: list[dict[str, str]], test_type: str) -> tuple[bool, dict[str, str]]:
    """
    Generic runner to handle cloning and testing.
    Returns True if all models pass, False otherwise.
    """
    all_passed = True
    results = {}
    sha_state = load_sha_state(SHA_STATE_FILE)

    print(f"\n{'='*20} STARTING {test_type.upper()} TESTS {'='*20}")

    for model in models:
        name = model["name"]
        url = model["url"]
        print(f"\n[!] Testing {name}...")

        try:
            # Note: ensure git-lfs is installed on host for HF models
            repo_dir = ensure_model_repo(name, url, sha_state)

            if test_type == "docker":
                with limit_inference_csv(repo_dir, MAX_INFERENCE_ROWS):
                    run_docker(repo_dir)
            else:
                raise ValueError("Unsupported test type")

            results[name] = "PASSED"
            print(f"--- {name}: OK")
        except Exception as e:
            results[name] = "FAILED"
            all_passed = False
            print(f"--- {name}: FAILED\n    Error: {e}")
        finally:
            save_sha_state(SHA_STATE_FILE, sha_state)

    return all_passed, results

def main():
    if not os.path.exists("models.yaml"):
        print("Error: models.yaml not found.")
        sys.exit(1)

    with open("models.yaml", "r") as f:
        data = yaml.safe_load(f)

    models = data.get("models", [])
    if not models:
        print("No models found in YAML.")
        sys.exit(0)

    # LOOP 1: Docker
    docker_ok, docker_results = test_runner(models, "docker")

    # # LOOP 2: Anvil
    # anvil_ok, anvil_results = test_runner(models, "anvil")

    # FINAL SUMMARY TABLE
    print(f"\n\n{'='*15} FINAL TEST SUMMARY {'='*15}")
    print(f"{'Model Name':<60} | {'Docker':<10} |")
    print("-" * 85)
    for model in models:
        name = model["name"]
        d_res = docker_results.get(name, "N/A")
        # a_res = anvil_results.get(name, "N/A")
        print(f"{name:<60} | {d_res:<10} |") #{a_res:<10}")

    # EXIT LOGIC
    if not docker_ok: #or not anvil_ok:
        print("\n[RESULT] One or more tests failed.")
        sys.exit(1)
    else:
        print("\n[RESULT] All tests passed successfully.")
        sys.exit(0)

if __name__ == "__main__":
    main()
