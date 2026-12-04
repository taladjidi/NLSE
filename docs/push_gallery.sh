#!/usr/bin/env bash
# Build the site here and push the executed gallery to the `gallery` branch.
# CI unpacks that branch before its own build (docs job of
# .github/workflows/ci.yml), so it runs only the examples changed since.
# The branch is one commit with no parent, replaced on every push.
set -euo pipefail

BRANCH=gallery
GALLERY=docs/auto_examples

cd "$(git rev-parse --show-toplevel)"
uv run --no-sync python -m sphinx -b html docs docs/_build/html -W --keep-going

source_commit=$(git rev-parse --short HEAD)
git_dir=$(git rev-parse --absolute-git-dir)
# An index of its own: the gallery is ignored here, and nothing is staged.
index=$(mktemp -u)
trap 'rm -f "$index"' EXIT
commit=$(
    cd "$GALLERY" &&
        export GIT_DIR="$git_dir" GIT_WORK_TREE="$PWD" GIT_INDEX_FILE="$index" &&
        git add --all --force . &&
        git commit-tree "$(git write-tree)" -m "gallery built from $source_commit"
)
git push --force origin "$commit:refs/heads/$BRANCH"
