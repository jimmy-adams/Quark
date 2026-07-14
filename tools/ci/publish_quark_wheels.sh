#!/usr/bin/env bash
#
# publish_quark_wheels.sh
#
# Generate PEP 503 "simple" index pages and publish wheels + indexes to the
# S3-backed quark PyPI channels, so that:
#
#   pip install <pkg> --index-url https://pypi.amd.com/quark/<channel>/simple
#
# resolves the right platform wheel.
#
# Each run targets exactly one channel (a required positional arg). Wheels come
# from either a single file (-f/--file) or a directory (-d/--dir), and are still
# gated by the channel's local-version build tag (e.g. +cu128, +rocm71, +rocm72,
# +cpu): only wheels carrying that tag are published, so a mis-tagged wheel never
# leaks into the wrong channel. A -d directory silently skips non-matching wheels
# (pure-Python py3-none-any wheels, other channels' wheels, sdists, etc.); a -f
# file that doesn't match the channel tag is a hard error.
#
# Usage:
#   ./publish_quark_wheels.sh <channel> -f <wheel>
#   ./publish_quark_wheels.sh <channel> -d <wheel_dir>
#
# Dry run (print every aws command instead of running it):
#   DRY_RUN=1 ./publish_quark_wheels.sh <channel> -d <wheel_dir>
#
# Overridable env vars:
#   BUCKET       (default: aioss-pypi-prod)
#   ROOT_PREFIX  (default: quark)            -> s3://$BUCKET/$ROOT_PREFIX/<channel>/...
#   PROFILE      (default: quark)            -> aws --profile
#   DRY_RUN      (default: 0)

set -euo pipefail

BUCKET="${BUCKET:-aioss-pypi-prod}"
ROOT_PREFIX="${ROOT_PREFIX:-quark}"
PROFILE="${PROFILE:-quark}"
DRY_RUN="${DRY_RUN:-0}"

usage() {
  echo "Usage: $0 <channel> (-f|--file <wheel> | -d|--dir <wheel_dir>)" >&2
  echo "  <channel>   target channel name, e.g. cu128, rocm71, rocm72, cpu." >&2
  echo "              A wheel is published to <channel> iff its filename carries" >&2
  echo "              the matching local-version tag '+<channel>'. New channels" >&2
  echo "              are created on first publish." >&2
  exit 2
}

# Parse args: a single positional channel plus exactly one of -f/-d.
channel=""
FILE_ARG=""
DIR_ARG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -f|--file)
      [[ $# -ge 2 ]] || { echo "ERROR: $1 requires an argument." >&2; usage; }
      FILE_ARG="$2"; shift 2 ;;
    -d|--dir)
      [[ $# -ge 2 ]] || { echo "ERROR: $1 requires an argument." >&2; usage; }
      DIR_ARG="$2"; shift 2 ;;
    -h|--help)
      usage ;;
    -*)
      echo "ERROR: unknown option '$1'." >&2; usage ;;
    *)
      if [[ -n "$channel" ]]; then
        echo "ERROR: unexpected extra argument '$1'." >&2; usage
      fi
      channel="$1"; shift ;;
  esac
done

if [[ -z "$channel" ]]; then
  echo "ERROR: <channel> is required." >&2; usage
fi

# Exactly one of -f/-d.
if [[ -n "$FILE_ARG" && -n "$DIR_ARG" ]]; then
  echo "ERROR: pass only one of -f/--file or -d/--dir, not both." >&2; usage
fi
if [[ -z "$FILE_ARG" && -z "$DIR_ARG" ]]; then
  echo "ERROR: one of -f/--file or -d/--dir is required." >&2; usage
fi

# Normalize the source into a directory (WHEEL_DIR) plus the list of wheel
# basenames to consider (src_wheels), so the publish logic below is identical
# for the -f and -d cases.
if [[ -n "$FILE_ARG" ]]; then
  if [[ ! -f "$FILE_ARG" ]]; then
    echo "ERROR: file '$FILE_ARG' does not exist." >&2; exit 2
  fi
  WHEEL_DIR="$(cd "$(dirname "$FILE_ARG")" && pwd)"
  src_wheels=("$(basename "$FILE_ARG")")
else
  if [[ ! -d "$DIR_ARG" ]]; then
    echo "ERROR: directory '$DIR_ARG' does not exist." >&2; exit 2
  fi
  WHEEL_DIR="${DIR_ARG%/}"
  mapfile -t src_wheels < <(cd "$WHEEL_DIR" && ls -1 -- *.whl 2>/dev/null || true)
fi

# PEP 503 name normalization: lowercase, collapse runs of [-_.] to a single '-'.
normalize() { echo "$1" | tr '[:upper:]' '[:lower:]' | sed -E 's/[-_.]+/-/g'; }

# Distribution name is the portion of the wheel filename before the first '-'.
dist_name() { local f="$1"; echo "${f%%-*}"; }

# List .whl basenames already published under an S3 packages/<pkg>/ prefix.
# The index is regenerated from scratch each run, so without folding in the
# wheels that are already in S3 a re-run would drop links to earlier uploads.
# Reads run even under DRY_RUN; a missing prefix just yields nothing.
#
# An absent/empty prefix (aws exits non-zero with no stderr) is fine and yields
# nothing. A real failure (creds/network/permissions -> message on stderr) must
# NOT be masked as "empty": returning an empty list here would rebuild the index
# from only the current batch and drop links to wheels still in S3. Signal it
# via a non-zero return so the caller can abort instead.
list_existing_wheels() {
  local err out rc
  err="$(mktemp)"
  if out="$(aws s3 ls "$1/" --profile "$PROFILE" 2>"$err")"; then
    rc=0
  else
    rc=$?
  fi
  if [[ "$rc" -ne 0 && -s "$err" ]]; then
    echo "ERROR: 'aws s3 ls $1/' failed (rc=$rc):" >&2
    cat "$err" >&2
    rm -f "$err"
    return 1
  fi
  rm -f "$err"
  printf '%s\n' "$out" | awk '{print $NF}' | grep -E '\.whl$' || true
}

# Run (or, in DRY_RUN, print) a command.
run() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'DRYRUN:'; printf ' %q' "$@"; printf '\n'
  else
    "$@"
  fi
}

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

total_uploads=0

pattern="+$channel"

# Keep only the provided wheels carrying this channel's tag (literal substring
# match; *.whl already excludes sdists/non-wheels). A -d directory silently
# skips other channels' / untagged wheels; a -f file that doesn't match is a
# hard error below, since the caller named that file explicitly.
wheels=()
for w in "${src_wheels[@]}"; do
  if [[ "$w" == *"$pattern"* ]]; then
    wheels+=("$w")
  fi
done

if [[ ${#wheels[@]} -eq 0 ]]; then
  if [[ -n "$FILE_ARG" ]]; then
    echo "ERROR: '$FILE_ARG' does not carry the '$channel' channel tag ('$pattern'); nothing to publish." >&2
    exit 1
  fi
  # -d with wheels present but none matching is a mis-tag we should fail on;
  # an empty directory is a benign no-op.
  if [[ ${#src_wheels[@]} -gt 0 ]]; then
    echo "ERROR: ${#src_wheels[@]} wheel(s) in ${WHEEL_DIR} but none carried the '$channel' tag ('$pattern'); nothing published." >&2
    exit 1
  fi
  echo "[$channel] no wheels to publish."
else
  echo "[$channel] ${#wheels[@]} wheel(s) matched '$pattern'"

  # Group this channel's wheels by normalized package name so multiple
  # distributions in the same folder each get their own index page.
  unset pkg_wheels; declare -A pkg_wheels=()
  for w in "${wheels[@]}"; do
    np="$(normalize "$(dist_name "$w")")"
    pkg_wheels["$np"]+="${w}"$'\n'
  done

  for pkg in "${!pkg_wheels[@]}"; do
    mapfile -t pw < <(printf '%s' "${pkg_wheels[$pkg]}" | sed '/^$/d')

    pkg_dest="s3://${BUCKET}/${ROOT_PREFIX}/${channel}/packages/${pkg}"
    idx_dest="s3://${BUCKET}/${ROOT_PREFIX}/${channel}/simple/${pkg}/index.html"

    # Union the wheels already in S3 with this run's, dedupe, sort. Building the
    # index from this merged set means a re-run can't drop references to files
    # from earlier publishes.
    unset seen; declare -A seen=()
    idx_wheels=()
    # Capture (rather than stream via process substitution) so a real S3 listing
    # failure can abort the run: a `< <(...)` subshell can't stop the parent, and
    # rebuilding the index from a partial listing would drop already-published wheels.
    existing="$(list_existing_wheels "$pkg_dest")" || {
      echo "ERROR: aborting before rebuilding ${channel}/${pkg} index from an incomplete S3 listing." >&2
      exit 1
    }
    while IFS= read -r b; do
      [[ -z "$b" || -n "${seen[$b]:-}" ]] && continue
      seen["$b"]=1; idx_wheels+=("$b")
    done <<< "$existing"
    for w in "${pw[@]}"; do
      [[ -n "${seen[$w]:-}" ]] && continue
      seen["$w"]=1; idx_wheels+=("$w")
    done
    mapfile -t idx_wheels < <(printf '%s\n' "${idx_wheels[@]}" | sort)

    # Build the PEP 503 index page locally.
    idx_dir="${STAGE}/${channel}/simple/${pkg}"
    mkdir -p "$idx_dir"
    idx="${idx_dir}/index.html"
    {
      echo '<!DOCTYPE html>'
      echo '<html>'
      echo '  <head>'
      echo '    <meta name="pypi:repository-version" content="1.0">'
      echo "    <title>Links for ${pkg}</title>"
      echo '  </head>'
      echo '  <body>'
      echo "    <h1>Links for ${pkg}</h1>"
      for w in "${idx_wheels[@]}"; do
        echo "    <a href=\"../../packages/${pkg}/${w}\">${w}</a><br>"
      done
      echo '  </body>'
      echo '</html>'
    } > "$idx"

    echo "  [$channel/$pkg] uploading ${#pw[@]} new wheel(s); index lists ${#idx_wheels[@]}"

    # Upload wheels.
    for w in "${pw[@]}"; do
      run aws s3 cp "${WHEEL_DIR}/${w}" "${pkg_dest}/${w}" --profile "$PROFILE"
      total_uploads=$((total_uploads + 1))
    done

    # Upload the index page (served as HTML).
    run aws s3 cp "$idx" "$idx_dest" --content-type text/html --profile "$PROFILE"
    total_uploads=$((total_uploads + 1))
  done
fi

echo "Done. ${total_uploads} object(s) $( [[ "$DRY_RUN" == "1" ]] && echo 'would be uploaded (dry run)' || echo 'uploaded' )."
