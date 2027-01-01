#!/usr/bin/env bash
# Check out the pinned upstream code without running it or changing the parent repo.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
dest="$root/third_party/lm-evaluation-harness"
commit=65a25f43a712bceced763bcb2a1e31e16936253f
url=https://github.com/EleutherAI/lm-evaluation-harness.git

if [[ ! -e "$dest" && ! -L "$dest" ]]; then
    mkdir -p "$root/third_party"
    git clone "$url" "$dest"
elif [[ ! -d "$dest/.git" || -L "$dest" ]]; then
    echo "Refusing to overwrite $dest" >&2
    exit 1
fi

cd "$dest"
origin=$(git config --get remote.origin.url)
if [[ "$origin" != "$url" ]]; then
    echo "Unexpected origin in $dest" >&2
    exit 1
fi
changes=$(git status --porcelain --untracked-files=normal)
if [[ -n "$changes" ]]; then
    echo "Local changes in $dest. Preserve them before switching revisions." >&2
    exit 1
fi
if ! git cat-file -e "$commit^{commit}" 2>/dev/null; then
    git fetch "$url" "$commit"
fi
git checkout --no-overwrite-ignore --detach "$commit"
actual=$(git rev-parse --verify HEAD)
[[ "$actual" == "$commit" ]]
printf '%s\n' "$actual"
