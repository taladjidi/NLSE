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

# A warning an example printed names its file by absolute path, a tuning message its
# cache: keep the part inside the repository, or ~. Finder's .DS_Store is not a page.
ROOT=$PWD perl -pi -e 's{\Q$ENV{ROOT}\E/}{}g; s{\Q$ENV{HOME}\E/}{~/}g' "$GALLERY"/*.rst
find "$GALLERY" -name .DS_Store -delete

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
# --no-verify: the pre-push hook tests the code, and this push carries none.
git push --no-verify --force origin "$commit:refs/heads/$BRANCH"
