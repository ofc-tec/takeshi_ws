#!/usr/bin/env bash
# Restore the Toyota sources alongside the Takeshi packages on Ubuntu 24.04.
set -eo pipefail
cd -- "$(dirname -- "$0")"

if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
    echo "Install ROS 2 Jazzy before running this script." >&2
    exit 1
fi
source /opt/ros/jazzy/setup.bash
if ! command -v vcs >/dev/null || ! command -v rosdep >/dev/null ||
   ! command -v colcon >/dev/null; then
    sudo apt-get update
    sudo apt-get install -y python3-vcstool python3-rosdep python3-colcon-common-extensions
fi

# Skip existing directories, then verify every checkout before changing anything in it.
export GIT_TERMINAL_PROMPT=0
paths=$(python3 - <<'PY'
from pathlib import Path
import subprocess
import sys
import yaml

repos = yaml.safe_load(Path('toyota.repos').read_text())['repositories']
missing = {name: spec for name, spec in repos.items() if not Path(name).exists()}
if missing:
    subprocess.run(['vcs', 'import', '.'], check=True, stdout=sys.stderr,
                   input=yaml.safe_dump({'repositories': missing}), text=True)
for name, repo in repos.items():
    path = Path(name)
    if not (path / '.git').exists():
        raise SystemExit(f'{name}: expected a Git checkout')
    head = subprocess.check_output(['git', '-C', name, 'rev-parse', 'HEAD'], text=True).strip()
    if head != repo['version']:
        raise SystemExit(f"{name}: found {head}, expected {repo['version']}. "
                         "Preserve local work and resolve this mismatch before retrying.")
    print(name)
PY
)
mapfile -t repos <<< "$paths"

# These hardware packages are absent from the working simulator installation.
for package in hsrb_launch/hsrb_robot_launch tmc_drivers/tmc_pgr_camera; do
    if [[ -d "$package" && ! -e "$package/COLCON_IGNORE" ]]; then
        touch "$package/COLCON_IGNORE"
    fi
done

if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then
    sudo rosdep init
fi
rosdep update --rosdistro jazzy
rosdep install --from-paths "${repos[@]}" --ignore-src --rosdistro jazzy -y "$@"
