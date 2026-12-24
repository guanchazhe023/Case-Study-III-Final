#!/bin/bash
set -eu
root=$(cd "$(dirname "$0")" && pwd)
here=$PWD
# env.sh resolves the project directory from dirname "$0".
BASH_ARGV0="$here/../env.sh"
. ./local.env
cd "$here"
export ORBITServe_VLLM030_SOURCE
exec "$python" -B -u "$root/control.py" "$@"
