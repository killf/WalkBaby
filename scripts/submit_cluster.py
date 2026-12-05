"""Submit the WalkBaby training Job.

k8s.example.yaml is committed; k8s.yaml is the local copy that git does not
track, where namespace, image, claimName and the scheduling blocks are edited.
WALKBABY_K8S_CFG names the kubeconfig of the target cluster.

    uv run scripts/submit_cluster.py --dry-run    # kubectl apply --dry-run=client
    uv run scripts/submit_cluster.py              # kubectl apply
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "k8s.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="kubectl apply --dry-run=client"
    )
    args = parser.parse_args()

    if not MANIFEST.is_file():
        print(
            f"{MANIFEST} is not a file; copy k8s.example.yaml to k8s.yaml and edit it",
            file=sys.stderr,
        )
        return 1
    print(f"manifest: {MANIFEST}")

    if shutil.which("kubectl") is None:
        print("kubectl is not on PATH", file=sys.stderr)
        return 1

    kubeconfig = os.environ.get("WALKBABY_K8S_CFG")
    command = ["kubectl"]
    if kubeconfig:
        command += ["--kubeconfig", kubeconfig]
    command.append("apply")
    if args.dry_run:
        command.append("--dry-run=client")
    command += ["-f", str(MANIFEST)]
    result = subprocess.run(command)
    if result.returncode == 0 and not args.dry_run:
        print(
            "\nfollow the run with:\n"
            f"  kubectl{' --kubeconfig ' + kubeconfig if kubeconfig else ''}"
            " get jobs -A -l app.kubernetes.io/name=walkbaby"
        )
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
