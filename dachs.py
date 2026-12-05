"""Run the studies of this repository as Slurm array jobs on a bwHPC cluster such as DACHS, from a laptop.

The login needs a one-time code, so the person opens one ssh master connection to the cluster by hand (an ssh
`Host` entry with `ControlMaster auto` and `ControlPersist`), and every command here reuses it. Nothing here
stores a password or a code.

Steps, each a subcommand:

1. `stage` allocates a workspace and sends the repository at its current commit as a git bundle, so each run
   records its commit. It also sends the frozen mirror, the input run folders a study reads and optionally the
   TabPFN weights, and it checks every file by sha256.
2. `environment` builds the Python environment there from `uv.lock` with the cluster's Python module.
3. `submit` writes and submits an array job with one task per line of a units file, one GPU per task and
   at most `--parallel` tasks at once. A task whose exit file reads 0 is skipped, so a resubmission runs only
   what is missing. Each earlier attempt's log and folder are kept under a time stamp. A task is retried only
   when a library file of the environment could not be read, which a shared filesystem can report for a file
   that exists.
4. `pull` copies the results back and compares every file by sha256 with the cluster's copy.
5. `teardown` shreds the data and the inputs, then removes and releases the workspace. It also removes the
   caches the libraries wrote into the home directory.

A secret such as `TABPFN_TOKEN` is passed to `submit` on ssh's standard input from the local environment and
never written into a file on the cluster.

Usage:
    python dachs.py stage --mirror <mirror folder> [--inputs <folder> ...] [--tabpfn-cache <folder>]
    python dachs.py environment
    python dachs.py submit <job name> <units.tsv> "<command with {unit} {fields}>" [--parallel 10] [--hours 4]
    python dachs.py pull <local folder>
    python dachs.py teardown
"""

import argparse
import hashlib
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent
PYTHON_MODULE = "devel/python/3.11.7-gnu-14.2"
PARTITION = "gpu1"
HOME_CACHES = ("~/.cache", "~/.config", "~/.nv", "~/.triton", "~/skrub_data")


def remote(host: str, command: str, stdin: bytes | None = None, check: bool = True) -> str:
    """I am running one command on the cluster through the open master connection and returning its output."""
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, command], input=stdin, capture_output=True, check=False
    )
    if check and result.returncode != 0:
        raise SystemExit(f"remote command failed ({result.returncode}): {result.stderr.decode()[-400:]}")
    return result.stdout.decode()


def workspace(host: str, name: str) -> str:
    """I am finding the hidden folder inside the named workspace, or stopping when there is none."""
    found = remote(host, f"ws_find {shlex.quote(name)}", check=False).strip()
    if not found:
        raise SystemExit(f"no workspace named {name}; run stage first")
    return f"{found}/.work"


def hashes_of(folder: Path) -> str:
    """I am listing every file below a folder with its sha256, in the format sha256sum -c reads."""
    lines = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        lines.append(f"{digest}  ./{path.relative_to(folder)}")
    return "\n".join(lines) + "\n"


def send(host: str, local: Path, target: str) -> None:
    """I am sending a folder by a tar stream and checking every file by sha256 on the cluster."""
    remote(host, f"mkdir -p {shlex.quote(target)}")
    tar = subprocess.Popen(["tar", "-C", str(local), "-cf", "-", "."], stdout=subprocess.PIPE)
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"tar -C {shlex.quote(target)} -xf -"],
        stdin=tar.stdout,
        check=True,
    )
    tar.wait()
    remote(host, f"cd {shlex.quote(target)} && sha256sum -c --quiet -", stdin=hashes_of(local).encode())


def stage(arguments: argparse.Namespace) -> None:
    """I am allocating the workspace and sending the code, the mirror, the inputs and the weights."""
    host = arguments.host
    remote(host, f"ws_allocate {shlex.quote(arguments.workspace)} {arguments.days}", check=False)
    work = workspace(host, arguments.workspace)
    remote(host, f"mkdir -p {work} && chmod 700 {work} $(dirname {work})")
    with tempfile.TemporaryDirectory() as folder:
        bundle = Path(folder) / "repo.bundle"
        subprocess.run(
            ["git", "-C", str(REPOSITORY), "bundle", "create", "-q", str(bundle), "HEAD"], check=True
        )
        commit = subprocess.run(
            ["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        send(host, Path(folder), f"{work}/bundle")
    remote(
        host,
        f"cd {work} && rm -rf repo && git clone -q bundle/repo.bundle repo"
        f" && git -C repo checkout -q {commit}",
    )
    send(host, arguments.mirror, f"{work}/data/mirror")
    for folder in arguments.inputs:
        send(host, folder, f"{work}/inputs/{folder.name}")
    if arguments.tabpfn_cache:
        weights = [p for p in arguments.tabpfn_cache.iterdir() if p.suffix in (".ckpt", ".safetensors")]
        with tempfile.TemporaryDirectory() as folder:
            for path in weights:
                os.link(path, Path(folder) / path.name)
            send(host, Path(folder), f"{work}/cache/tabpfn")
    print(f"staged commit {commit[:7]} in {work}")


def environment(arguments: argparse.Namespace) -> None:
    """I am building the environment from the lock file with the cluster's Python."""
    work = workspace(arguments.host, arguments.workspace)
    remote(
        arguments.host,
        f"module load {PYTHON_MODULE} && cd {work} && python3 -m venv uvboot && uvboot/bin/pip -q install uv"
        f" && cd repo && UV_PROJECT_ENVIRONMENT={work}/venv UV_CACHE_DIR={work}/tmp/uv"
        f" ../uvboot/bin/uv sync -q --frozen"
        f" --no-dev --python $(which python3) && rm -rf {work}/tmp/uv",
    )
    print(
        remote(
            arguments.host,
            f"module load {PYTHON_MODULE} && {work}/venv/bin/python"
            " -c 'import torch; print(torch.__version__)'",
        )
    )


JOB = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --partition={partition}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time={hours:02d}:00:00
#SBATCH --output=/dev/null
W={work}
module load {module} 2>/dev/null
IFS=$'\\t' read -r -a FIELDS < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$W/{units}")
UNIT="${{FIELDS[0]}}"; OUT="$W/units/$UNIT"; STAMP=$(date +%Y%m%dT%H%M%S)
mkdir -p "$W/units" "$W/tmp/$UNIT"
[ -f "$OUT.exit" ] && [ "$(cat "$OUT.exit")" = 0 ] && exit 0
for END in .log .exit ""; do [ -e "$OUT$END" ] && mv "$OUT$END" "$OUT.attempt-$STAMP$END"; done
cd "$W/repo" || exit 1
export OMP_NUM_THREADS=4 EMD_MIRROR_DIR="$W/data/mirror" XDG_CACHE_HOME="$W/cache" HF_HUB_OFFLINE=1
export TMPDIR="$W/tmp/$UNIT" MPLCONFIGDIR="$W/tmp/$UNIT" PYTHONDONTWRITEBYTECODE=1 PATH="$W/venv/bin:$PATH"
for TRY in 1 2 3; do
  echo "start $(date '+%F %T') $(hostname) $UNIT" > "$OUT.log"
  {command} >> "$OUT.log" 2>&1
  CODE=$?
  grep -q "No such file or directory: '$W/venv/lib" "$OUT.log" && [ "$CODE" != 0 ] && [ "$TRY" != 3 ] || break
  mv "$OUT.log" "$OUT.attempt-$STAMP-try$TRY.log"; sleep 30
done
echo "end $(date '+%F %T') exit $CODE" >> "$OUT.log"
rm -rf "$W/tmp/$UNIT"
echo $CODE > "$OUT.exit"
"""


def submit(arguments: argparse.Namespace) -> None:
    """I am sending the units file and an array job that runs the command once per line, and submitting it."""
    host = arguments.host
    work = workspace(host, arguments.workspace)
    units = arguments.units.read_text().splitlines()
    remote(host, f"cat > {work}/{arguments.units.name}", stdin=("\n".join(units) + "\n").encode())
    # The command reads the unit's name as {unit}, its output folder as {out} and the line's other fields as
    # {1}, {2} and so on.
    template = arguments.command.replace("{unit}", "$UNIT").replace("{out}", "$OUT").replace("{work}", "$W")
    for index in range(1, 10):
        template = template.replace(f"{{{index}}}", f"${{FIELDS[{index}]}}")
    script = JOB.format(
        name=arguments.name,
        partition=PARTITION,
        hours=arguments.hours,
        work=work,
        module=PYTHON_MODULE,
        units=arguments.units.name,
        command=template,
    )
    remote(host, f"cat > {work}/{arguments.name}.sbatch", stdin=script.encode())
    secrets = "".join(
        f"export {name}={shlex.quote(os.environ[name])}\n" for name in arguments.secret if name in os.environ
    )
    missing = [name for name in arguments.secret if name not in os.environ]
    if missing:
        raise SystemExit(f"not set locally: {', '.join(missing)}")
    job = remote(
        host,
        f"source /dev/stdin; cd {work} && sbatch --parsable --array=0-{len(units) - 1}%{arguments.parallel}"
        f" {arguments.name}.sbatch",
        stdin=secrets.encode(),
    ).strip()
    print(f"submitted job {job}: {len(units)} units, at most {arguments.parallel} at once")


def pull(arguments: argparse.Namespace) -> None:
    """I am copying the results back and refusing to finish unless every file matches the cluster's copy."""
    work = workspace(arguments.host, arguments.workspace)
    arguments.target.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", f"{arguments.host}:{work}/units/", f"{arguments.target}/"], check=True)
    listing = remote(
        arguments.host, f"cd {work}/units && find . -type f -print0 | sort -z | xargs -0 -r sha256sum"
    )
    result = subprocess.run(
        ["sha256sum", "-c", "--quiet", "-"], cwd=arguments.target, input=listing.encode(), check=False
    )
    if result.returncode != 0:
        raise SystemExit("some files differ from the cluster's copy; nothing may be torn down")
    print(f"pulled and verified {len(listing.splitlines())} files into {arguments.target}")


def teardown(arguments: argparse.Namespace) -> None:
    """I am shredding the data and inputs, then removing and releasing the workspace and the caches."""
    host = arguments.host
    work = workspace(host, arguments.workspace)
    if remote(host, "squeue --me -h | wc -l").strip() != "0":
        raise SystemExit("jobs are still queued or running")
    remote(
        host,
        f"cd {work} && find data inputs units -type f -print0 2>/dev/null | xargs -0 -r -n 50 shred -u",
        check=False,
    )
    remote(
        host,
        f"rm -rf {work}; ws_release {shlex.quote(arguments.workspace)}; rm -rf {' '.join(HOME_CACHES)}",
        check=False,
    )
    left = remote(host, f"ws_find {shlex.quote(arguments.workspace)}", check=False).strip()
    print("workspace released" if not left else f"workspace still listed: {left}")


def read_the_command_line(arguments: list[str]) -> argparse.Namespace:
    """I am reading the step and its options."""
    parser = argparse.ArgumentParser(prog="dachs.py")
    parser.add_argument("--host", default="dachs", help="the ssh Host entry with an open master connection")
    parser.add_argument("--workspace", default="emd", help="the workspace name")
    steps = parser.add_subparsers(dest="step", required=True)
    staging = steps.add_parser("stage")
    staging.add_argument("--mirror", type=Path, required=True)
    staging.add_argument("--inputs", type=Path, nargs="*", default=[])
    staging.add_argument("--tabpfn-cache", type=Path)
    staging.add_argument("--days", type=int, default=7)
    steps.add_parser("environment")
    submitting = steps.add_parser("submit")
    submitting.add_argument("name")
    submitting.add_argument("units", type=Path)
    submitting.add_argument("command")
    submitting.add_argument("--parallel", type=int, default=10)
    submitting.add_argument("--hours", type=int, default=4)
    submitting.add_argument("--secret", nargs="*", default=["TABPFN_TOKEN"])
    pulling = steps.add_parser("pull")
    pulling.add_argument("target", type=Path)
    steps.add_parser("teardown")
    return parser.parse_args(arguments)


if __name__ == "__main__":
    command = read_the_command_line(sys.argv[1:])
    {"stage": stage, "environment": environment, "submit": submit, "pull": pull, "teardown": teardown}[
        command.step
    ](command)
