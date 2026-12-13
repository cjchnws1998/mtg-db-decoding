#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
destination="$root/third_party/DB"
revision=65ca77a0bcfbd7114b916cf8a1e9ca85114286ce
if [ ! -d "$destination/.git" ]; then
    git clone https://github.com/MhLiao/DB "$destination"
fi
git -C "$destination" checkout "$revision"
patch="$root/scripts/upstream_numpy.patch"
if git -C "$destination" apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
    printf '%s\n' 'NumPy compatibility patch already applied.'
else
    git -C "$destination" apply --unidiff-zero --check "$patch"
    git -C "$destination" apply --unidiff-zero "$patch"
fi
printf '%s\n' 'External DB dependency ready. Install requirements.txt next.' 'See third_party/README.md for torchvision DCN and optional native DCN build instructions.'
