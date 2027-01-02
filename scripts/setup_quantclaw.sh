#!/usr/bin/env bash
# Run from a separate Python 3.11 environment. Only setup needs network access.
set -euo pipefail
cd "$(dirname "$0")/.."
read -r commit revision < <(PYTHONPATH=src python -c 'from taqclaw.quantclaw import VERSION; print(VERSION["commit"], VERSION["revision"])')
dest=third_party/QuantClaw-plugin
url=https://github.com/SparkEngineAI/QuantClaw-plugin.git
if [[ ! -e $dest && ! -L $dest ]]; then
    git clone "$url" "$dest"
fi
(
    cd "$dest"
    [[ -d .git && $(git remote get-url origin) == "$url" ]] || { echo "Unexpected checkout" >&2; exit 1; }
    git diff --quiet HEAD || { echo "Preserve local changes before checkout" >&2; exit 1; }
    git cat-file -e "$commit^{commit}" 2>/dev/null || git fetch origin "$commit"
    git checkout --no-overwrite-ignore --detach "$commit"
    [[ $(git rev-parse HEAD) == "$commit" ]]
    echo "ae1f0004f66771809b6b9e4e380f2385f135b06ec16dba631168bae58db04a29  LICENSE" | sha256sum -c -
    head -n 3 LICENSE
)
mkdir -p local/bge/1_Pooling
while read -r hash file; do
    path="local/bge/$file"
    if [[ ! -e $path ]]; then
        curl -fSL --retry 3 "https://huggingface.co/BAAI/bge-m3/resolve/$revision/$file" -o "$path.part"
        echo "$hash  $path.part" | sha256sum -c -
        mv "$path.part" "$path"
    fi
done < configs/bge-m3.sha256
PYTHONPATH=src python -c 'from taqclaw.quantclaw import verify_install; verify_install()'
echo "Verified BAAI/bge-m3 $revision"
