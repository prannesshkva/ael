#!/usr/bin/env bash
# Packages charts/ael and publishes a Helm repo (index.yaml + .tgz + artifacthub-repo.yml)
# to the gh-pages branch so https://<owner>.github.io/<repo> works for CNCF Artifact Hub.
# Idempotent: re-running with the same chart version leaves gh-pages unchanged.
set -euo pipefail

WORKSPACE="$(pwd)"
OWNER="$(echo "${GITHUB_REPOSITORY_OWNER:-prannesshkva}" | tr '[:upper:]' '[:lower:]')"
REPO_NAME="${GITHUB_REPOSITORY#*/}"
REPO_NAME="${REPO_NAME:-ael}"
PAGES_URL="https://${OWNER}.github.io/${REPO_NAME}"
CHART_DIR="${CHART_DIR:-charts/ael}"
REMOTE="${REMOTE:-origin}"

PKG_DIR="$(mktemp -d)"
GH_DIR="$(mktemp -d)"
LOCAL_BRANCH="gh-pages-publish"

cleanup() {
  cd "$WORKSPACE" 2>/dev/null || true
  git worktree remove --force "$GH_DIR" >/dev/null 2>&1 || true
  git branch -D "$LOCAL_BRANCH" >/dev/null 2>&1 || true
}
trap cleanup EXIT

helm package "$CHART_DIR" --destination "$PKG_DIR"

git config user.name "${GITHUB_ACTOR:-ael-release-bot}"
git config user.email "${GITHUB_ACTOR:-ael-release-bot}@users.noreply.github.com"

if git ls-remote --exit-code --heads "$REMOTE" gh-pages >/dev/null 2>&1; then
  git fetch "$REMOTE" "+gh-pages:refs/remotes/$REMOTE/gh-pages"
  git worktree add -B "$LOCAL_BRANCH" "$GH_DIR" "$REMOTE/gh-pages"
else
  git worktree add --detach "$GH_DIR"
  git -C "$GH_DIR" checkout --orphan "$LOCAL_BRANCH"
  git -C "$GH_DIR" rm -rf . >/dev/null 2>&1 || true
fi

NEW_CHART=0
for pkg in "$PKG_DIR"/*.tgz; do
  if [ ! -f "$GH_DIR/$(basename "$pkg")" ]; then
    cp "$pkg" "$GH_DIR"/
    NEW_CHART=1
  fi
done
cp "$WORKSPACE/artifacthub-repo.yml" "$GH_DIR"/artifacthub-repo.yml
touch "$GH_DIR/.nojekyll"

cd "$GH_DIR"
if [ "$NEW_CHART" = "1" ] || [ ! -f index.yaml ]; then
  if [ -f index.yaml ]; then
    helm repo index . --url "$PAGES_URL" --merge index.yaml
  else
    helm repo index . --url "$PAGES_URL"
  fi
fi

git add -A
if git diff --cached --quiet; then
  echo "gh-pages already up to date."
else
  git commit -m "chore: publish Helm chart $(ls -1 *.tgz | tail -n1) to gh-pages"
  git push "$REMOTE" "$LOCAL_BRANCH:gh-pages"
fi
echo "Helm repo live at: ${PAGES_URL}/index.yaml"
