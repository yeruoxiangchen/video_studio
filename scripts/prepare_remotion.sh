#!/usr/bin/env bash
# Prepare a read-only runtime once, outside of the checkout. Do not overwrite an existing install.
set -euo pipefail
root=${VIDEOSTUDIO_REMOTION_DIR:?Set VIDEOSTUDIO_REMOTION_DIR to a new absolute directory}
if [[ "$root" != /* || -e "$root" || -L "$root" ]]; then
  echo "Choose a new absolute path for the Remotion runtime" >&2
  exit 2
fi
command -v npm >/dev/null
node -e 'const [m,n] = process.versions.node.split(".").map(Number)
  if (!(m >= 24 || m === 22 && n >= 13 || m === 20 && n >= 19)) process.exit(1)'
work=$(dirname "$root")
mkdir -p "$work"
scratch=$(mktemp -d "$work/.setup-XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch/tmp" HOME="$scratch/home" CI=1
export npm_config_cache="${NPM_CONFIG_CACHE:-$work/npm-cache}"
mkdir -p "$TMPDIR" "$HOME" "$scratch/runtime"
cd "$scratch/runtime"
cp "$(command -v node)" ./node
version=4.0.551
npx --yes "create-video@$version" --yes --blank remotion
cd remotion
npm install --no-audit --no-fund --save-exact "remotion@$version" \
  "@remotion/cli@$version" "@remotion/media@$version"
if [[ -n "${VIDEOSTUDIO_HEADLESS_SHELL:-}" ]]; then
  shell=$VIDEOSTUDIO_HEADLESS_SHELL
else
  ../node node_modules/@remotion/cli/remotion-cli.js browser ensure
  shell=$(find node_modules/.remotion -name chrome-headless-shell -type f -print -quit)
fi
[[ -x "$shell" && "$(basename "$shell")" == chrome-headless-shell ]]
cp -a "$(dirname "$shell")" ../browser
../browser/chrome-headless-shell --version
rm -rf -- .git node_modules/.remotion node_modules/.cache
cd "$work"
mv -T "$scratch/runtime" "$root"
printf 'Remotion %s ready in %s\n' "$version" "$root"
