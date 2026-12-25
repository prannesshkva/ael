#!/usr/bin/env bash
# Packages charts/ael (with optional PGP provenance signing for Artifact Hub's "Signed" badge)
# and publishes index.yaml + .tgz (+ .tgz.prov) + artifacthub-repo.yml to gh-pages.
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
GPG_TMP="$(mktemp -d)"
LOCAL_BRANCH="gh-pages-publish"

cleanup() {
  cd "$WORKSPACE" 2>/dev/null || true
  git worktree remove --force "$GH_DIR" >/dev/null 2>&1 || true
  git branch -D "$LOCAL_BRANCH" >/dev/null 2>&1 || true
  rm -rf "$PKG_DIR" "$GPG_TMP" >/dev/null 2>&1 || true
}
trap cleanup EXIT

if [ -n "${HELM_GPG_PRIVATE_KEY_B64:-}" ]; then
  echo "PGP signing key detected ??? packaging signed Helm chart (.tgz.prov)..."
  echo "$HELM_GPG_PRIVATE_KEY_B64" | base64 -d > "$GPG_TMP/secring.gpg"
  chmod 600 "$GPG_TMP/secring.gpg"
  SIGN_KEY="${HELM_GPG_KEY_NAME:-Prannessh K. V. A.}"
  if [ -n "${HELM_GPG_PASSPHRASE:-}" ]; then
    PASS_FILE="$GPG_TMP/pass.txt"
    printf '%s\n' "$HELM_GPG_PASSPHRASE" > "$PASS_FILE"
    chmod 600 "$PASS_FILE"
    helm package "$CHART_DIR" \
      --destination "$PKG_DIR" \
      --sign \
      --key "$SIGN_KEY" \
      --keyring "$GPG_TMP/secring.gpg" \
      --passphrase-file "$PASS_FILE"
  else
    helm package "$CHART_DIR" \
      --destination "$PKG_DIR" \
      --sign \
      --key "$SIGN_KEY" \
      --keyring "$GPG_TMP/secring.gpg"
  fi
else
  echo "HELM_GPG_PRIVATE_KEY_B64 not set ??? packaging unsigned Helm chart."
  helm package "$CHART_DIR" --destination "$PKG_DIR"
fi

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
  base="$(basename "$pkg")"
  if [ ! -f "$GH_DIR/$base" ]; then
    cp "$pkg" "$GH_DIR/$base"
    NEW_CHART=1
  fi
  if [ -f "${pkg}.prov" ] && [ ! -f "$GH_DIR/${base}.prov" ]; then
    cp "$pkg" "$GH_DIR/$base"
    cp "${pkg}.prov" "$GH_DIR/${base}.prov"
    NEW_CHART=1
  fi
done

cp "$WORKSPACE/artifacthub-repo.yml" "$GH_DIR"/artifacthub-repo.yml
if [ -f "$WORKSPACE/charts/ael/pubkey.asc" ]; then
  cp "$WORKSPACE/charts/ael/pubkey.asc" "$GH_DIR"/pubkey.asc
fi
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
