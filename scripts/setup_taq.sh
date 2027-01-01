#!/usr/bin/env bash
# Check out the pinned upstream code without running it or changing the parent repo.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
dest="$root/third_party/taq"
commit=a05904001cab378f9de3f1dc46e65f75d4c989a2
ssh_url=git@github.com:amit1221levi/TAQ_You_Had_One_Job.git
https_url=https://github.com/amit1221levi/TAQ_You_Had_One_Job.git

if (( $# > 1 )); then
    echo "Usage: $0 [--https]" >&2
    exit 2
fi
case "${1:-}" in
    "") url=$ssh_url ;;
    --https) url=$https_url ;;
    *) echo "Usage: $0 [--https]" >&2; exit 2 ;;
esac

if [[ ! -e "$dest" && ! -L "$dest" ]]; then
    mkdir -p "$root/third_party"
    git clone "$url" "$dest"
elif [[ ! -d "$dest/.git" || -L "$dest" ]]; then
    echo "Refusing to overwrite $dest" >&2
    exit 1
fi

cd "$dest"
origin=$(git config --get remote.origin.url)
if [[ "$origin" != "$ssh_url" && "$origin" != "$https_url" ]]; then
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
