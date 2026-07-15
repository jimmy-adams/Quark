#!/usr/bin/env bash
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Build and verify a filtered release branch for github.com from internal
# AMDNeuralOpt/Quark. Only writes to a local public clone; push stays with the
# caller so the write token never enters this script.
#
# Appends any not-yet-published rc tags, then advances the branch tip to the
# current internal HEAD (moving v<version> onto it once the release is cut). rc
# tags are immutable; a no-op when already current. When release/<version> does
# not yet exist on github.com it is built fresh from --base-branch (the public
# repo's default branch when --base-branch is unset):
#
#     <public default branch>
#       -> Sync release/<version>rc1   (tag v<version>rc1)
#          -> ...  -> Sync release/<version>   (tag v<version>)
#
# Each built point is verified against source + an independent filter rerun.
# Docs are layered on separately by the caller's downstream publish_docs job; this
# script only builds and verifies source.
#
# Usage:
#   tools/ci/build_public_release.sh --version 0.12 \
#     --source-dir DIR --public-dir DIR [--dest-branch NAME] [--base-branch NAME]
#
# --source-dir is a checkout of the internal release line (with all rc tags);
# --public-dir is a clone of the public repo to build into. Both are required;
# this script never clones. To publish, push the built release/<version> branch
# and its v<version>[rc*] tag(s) from the public clone.
#
# --base-branch overrides the base the release is built on top of (default: the
# public repo's default branch); must name an existing origin/<branch> in the clone.

set -euo pipefail

# --- options ----------------------------------------------------------------
VERSION=""
SOURCE_DIR=""         # checkout of the internal release line (with rc tags).
PUBLIC_DIR=""         # clone of the public repo to build into.
DEST_BRANCH=""        # optional; default release/${VERSION}.
BASE_BRANCH=""        # optional; base to build on top of, default public_base() (public repo default).

# Print the header block above as --help text.
usage() { awk 'NR>1 && /^#/{sub(/^# ?/,""); print; next} NR>1{exit}' "$0"; }

# Emit a GitHub Actions error annotation, then exit 1.
die() { echo "::error::$*" >&2; exit 1; }

# --- arg parsing ------------------------------------------------------------
while [ $# -gt 0 ]; do
  case "$1" in
    --version)     VERSION="${2:?--version needs a value}"; shift 2 ;;
    --source-dir)  SOURCE_DIR="${2:?--source-dir needs a value}"; shift 2 ;;
    --public-dir)  PUBLIC_DIR="${2:?--public-dir needs a value}"; shift 2 ;;
    --dest-branch) DEST_BRANCH="${2:?--dest-branch needs a value}"; shift 2 ;;
    --base-branch) BASE_BRANCH="${2:?--base-branch needs a value}"; shift 2 ;;
    -h|--help)     usage; exit 0 ;;
    *)             die "unknown argument: $1" ;;
  esac
done

# --- validate operator input before it becomes refs/tags -------------------
[ -n "${VERSION}" ] || die "--version is required (e.g. --version 0.12)."
echo "${VERSION}" | grep -Eq '^[0-9]+\.[0-9]+(\.[0-9]+)?$' \
  || die "invalid version '${VERSION}' (expected e.g. 0.12 or 0.12.1)."
[ -n "${SOURCE_DIR}" ] || die "--source-dir is required (a checkout of the internal release line)."
[ -n "${PUBLIC_DIR}" ] || die "--public-dir is required (a clone of the public repo to build into)."
[ -d "${SOURCE_DIR}" ] || die "--source-dir '${SOURCE_DIR}' does not exist."
[ -d "${PUBLIC_DIR}" ] || die "--public-dir '${PUBLIC_DIR}' does not exist."

# --- shared helpers ---------------------------------------------------------
# Absolutize the input dirs and derive the dest branch + sync-script path into
# the caller's named locals (kept function-scoped, not global).
resolve_paths() {
  local -n _src="$1" _pub="$2" _dest="$3" _sync="$4"
  _src="$(cd "${SOURCE_DIR}" && pwd)"
  _pub="$(cd "${PUBLIC_DIR}" && pwd)"
  _dest="${DEST_BRANCH:-release/${VERSION}}"
  _sync="${_src}/tools/ci/sync_repo_with_filter.py"
}

need_sync() { [ -f "$1" ] || die "sync script not found at $1."; }

# The public clone may arrive as a full `git clone` or an actions/checkout with a
# narrowed refspec that omits some remote-tracking refs or tags. The build relies
# on origin/<dest_branch>, origin/<default> and refs/tags/*, so fetch all heads +
# tags up front -- self-sufficient however the clone was made, and identical
# whether the run targets a real release branch or a test dest branch.
fetch_public_refs() {
  local pub="$1"
  git -C "${pub}" fetch --prune --tags origin "+refs/heads/*:refs/remotes/origin/*"
}

# --- ephemeral source worktrees --------------------------------------------
# Read each ref from a throwaway `git worktree` rather than checking out
# --source-dir in place: the caller's repo is never touched and every release
# point gets a clean tree, so stale/untracked files can't leak between refs.
# Trade-off: the filter (script + config) comes from ${src} HEAD, not each ref.
# Worktrees are left behind -- --source-dir/--public-dir are throwaway per run.
#
# Check out <ref> into a fresh detached worktree; return its path via <out_var>.
# Locals are underscored so they can't shadow the caller's nameref target.
materialize() {
  local src="$1" ref="$2"; local -n _out="$3"
  local _mk_path; _mk_path="$(mktemp -d)/tree"   # non-existent child: worktree add creates it
  git -C "${src}" worktree add --detach --quiet "${_mk_path}" "${ref}"
  _out="${_mk_path}"
}

# Ordered "ref|tag" plan of the immutable rc points, each built from its own ref.
# The moving branch tip and the v<version> tag are handled separately by sync_tip.
release_points_plan() {
  local src="$1" rc_tags t
  mapfile -t rc_tags < <(git -C "${src}" tag -l "v${VERSION}rc*" | sort -V)
  for t in "${rc_tags[@]}"; do echo "${t}|${t}"; done
}

# Fill the caller-named array with the plan.
read_plan() {
  local src="$1"; local -n _snaps="$2"; local out
  out="$(release_points_plan "${src}")" || die "could not derive the release-point plan from ${src}."
  _snaps=()
  # Empty plan: a here-string of "" yields one blank element, and a trailing
  # "&&" test returns non-zero -- which would trip `set -e` here and exit before
  # main can report the empty plan. Use `if` so read_plan always returns 0.
  if [ -n "${out}" ]; then mapfile -t _snaps <<< "${out}"; fi
}

# Split a `git ls-tree` line ("<mode> <type> <object>\t<path>"): parse_blob ->
# object SHA, parse_path -> path. Default format is portable and NUL-safe.
parse_blob() { local e="$1"; local m="${e%%$'\t'*}"; echo "${m##* }"; }
parse_path() { local e="$1"; echo "${e#*$'\t'}"; }

# Echo the public repo's default branch, used as the base ("latest") to build
# the new release on. Tracking origin HEAD (rather than sorting release/* names)
# lets the operator control the base by setting the default branch on
# github.com, and guarantees we never self-base on the version being rebuilt.
public_base() {
  local pub="$1" base
  base="$(git -C "${pub}" ls-remote --symref origin HEAD \
    | awk '/^ref:/ { sub("refs/heads/", "", $2); print $2; exit }')"
  [ -n "${base}" ] || die "could not resolve the public default branch (origin HEAD)."
  echo "${base}"
}

# --- shared filter / commit / tag primitives --------------------------------
# Filter <wt> into <dest> and stage. --force add keeps allowlisted .gitignore'd
# files. Does not wipe <dest> (callers wipe first when needed).
run_filter() {
  local wt="$1" dest="$2" sync_script="$3"
  python "${sync_script}" \
    --overwrite-destination --source-dir "${wt}" --destination-dir "${dest}"
  git -C "${dest}" add --force --all
}

# Independent filter rerun into a throwaway repo (for tree verification).
filtered_snapshot() {
  local wt="$1" sync_script="$2"
  local -n _dir="$3" _tree="$4"
  _dir="$(mktemp -d)"
  git -C "${_dir}" init --quiet
  run_filter "${wt}" "${_dir}" "${sync_script}"
  _tree="$(git -C "${_dir}" write-tree)"
}

# Wipe <dest> (keep .git) then refill — upstream deletions only take effect after wipe.
wipe_and_refill() {
  local wt="$1" dest="$2" sync_script="$3"
  find "${dest}" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
  run_filter "${wt}" "${dest}" "${sync_script}"
}

# "Quark-Filtered-Source: full" marks the commit as a filtered internal snapshot.
commit_sync() {
  local pub="$1" label="$2" noop_msg="$3"
  if git -C "${pub}" diff --cached --quiet; then
    echo "${noop_msg}"
  else
    git -C "${pub}" commit -m "Sync release/${label}" -m "Quark-Filtered-Source: full"
  fi
}

# -f overwrites a tag already fetched into the clone; harmless on a fresh tag.
retag() {
  local pub="$1" tag="$2"
  git -C "${pub}" tag -f -a "${tag}" -m "AMD Quark Release ${tag#v}"
}

# Build one filtered release point into the public clone. Every git/file op is
# anchored to ${pub}/${src} explicitly, so the wipe can only ever target ${pub}.
sync_one() {
  local ref="$1" tagname="$2" src="$3" pub="$4" sync_script="$5"
  local label="${tagname#v}"   # 0.12rc1 / 0.12
  local wt=""
  echo "=== release point ${tagname} (from ${ref}) ==="
  materialize "${src}" "${ref}" wt
  wipe_and_refill "${wt}" "${pub}" "${sync_script}"

  commit_sync "${pub}" "${label}" "No filtered changes for ${tagname}; tagging current tip."
  retag "${pub}" "${tagname}"
}

# Gate A -- authenticity (does NOT trust the filter): every published blob is
# byte-identical (same git blob SHA) to the same path in the raw internal source
# at that ref. Catches content silently altered in the pipeline (re-encoding,
# line-ending rewrites, truncation) that the tree check can't see. Does NOT
# police the file set or modes -- that's Gate B's job.
content_fidelity_one() {
  local ref="$1" tag="$2" src="$3" pub="$4" rc=0
  # Capture to files, not process substitution, so a git failure aborts under
  # set -e instead of being read as an empty (falsely-passing) tree.
  local src_tree pub_tree
  src_tree="$(mktemp)"; pub_tree="$(mktemp)"
  git -C "${src}" ls-tree -r -z "${ref}" > "${src_tree}"
  git -C "${pub}" ls-tree -r -z "${tag}" > "${pub_tree}"
  declare -A src_blob=()
  local entry path blob n=0 bad=0 missing=0
  while IFS= read -r -d '' entry; do
    src_blob["$(parse_path "${entry}")"]="$(parse_blob "${entry}")"
  done < "${src_tree}"
  while IFS= read -r -d '' entry; do
    path="$(parse_path "${entry}")"; blob="$(parse_blob "${entry}")"
    n=$((n + 1))
    if [ -z "${src_blob[${path}]+x}" ]; then missing=$((missing + 1));
    elif [ "${src_blob[${path}]}" != "${blob}" ]; then bad=$((bad + 1)); fi
  done < "${pub_tree}"
  rm -f "${src_tree}" "${pub_tree}"; unset src_blob
  if [ "${n}" -eq 0 ]; then
    echo "::error::[${tag}] published tree is empty; aborting."; rc=1
  elif [ "${bad}" -ne 0 ] || [ "${missing}" -ne 0 ]; then
    echo "::error::[${tag}] content fidelity FAILED: ${bad} mismatch, ${missing} not in source (of ${n})."; rc=1
  else
    echo "[${tag}] OK: ${n} files byte-identical to source ${ref}."
  fi
  return "${rc}"
}

# Gate B -- build mechanics (trusts the filter): re-run the filter from scratch
# and confirm the published tree SHA matches exactly (paths + blobs + modes).
# Catches a stray leftover file, a dropped file, a wrong mode, or a deletion that
# didn't propagate through wipe->refill->add->commit. Can't catch a bug in the
# filter itself (both sides use it) -- that's Gate A's job.
tree_match_one() {
  local ref="$1" tag="$2" src="$3" pub="$4" sync_script="$5" rc=0
  local wt=""; materialize "${src}" "${ref}" wt
  local exp exp_tree pub_tree
  filtered_snapshot "${wt}" "${sync_script}" exp exp_tree
  pub_tree="$(git -C "${pub}" rev-parse "${tag}^{tree}")"
  if [ "${exp_tree}" != "${pub_tree}" ]; then
    echo "::error::[${tag}] tree mismatch vs filter rerun (expected ${exp_tree}, published ${pub_tree})."; rc=1
  else
    echo "[${tag}] OK: committed tree matches an independent filter rerun."
  fi
  return "${rc}"
}

# --- steps ------------------------------------------------------------------
# Print the ordered publish plan for the log / early sanity check.
print_plan() {
  local -n _snaps="$1"
  echo "Planned release points (ref|tag):"
  printf '%s\n' "${_snaps[@]}"
}

# Build the release branch: for each release point, mirror the filtered source into
# the public clone and add one commit plus an annotated tag.
build_branch() {
  local src="$1" pub="$2" dest_branch="$3" base="$4" sync_script="$5"
  local -n _snaps="$6"
  local s
  for s in "${_snaps[@]}"; do sync_one "${s%%|*}" "${s##*|}" "${src}" "${pub}" "${sync_script}"; done
  echo "=== built ${dest_branch} ==="
  git -C "${pub}" log --oneline "origin/${base}..HEAD"
}

# Gate: the public repo must carry exactly this version's tag set -- every
# v<version>rc* AND the final v<version> (once cut), no more, no less. Catches a
# missing rc, a stray leftover tag, and (via the v<version> check) a stale final
# tag published before the internal release was cut.
verify_tags() {
  local src="$1" pub="$2" src_t pub_t diffs
  src_t="$(mktemp)"; pub_t="$(mktemp)"
  git -C "${src}" tag -l "v${VERSION}" "v${VERSION}rc*" | sort -V > "${src_t}"
  git -C "${pub}" tag -l "v${VERSION}" "v${VERSION}rc*" | sort -V > "${pub_t}"
  diffs="$(diff "${src_t}" "${pub_t}" || true)"
  rm -f "${src_t}" "${pub_t}"
  if [ -n "${diffs}" ]; then
    echo "::error::release tag set mismatch between source and public tree (< source only, > public only):"
    echo "${diffs}"
    die "tag verification failed; refusing to publish."
  fi
  echo "Public release tags match the internal source exactly:"
  git -C "${pub}" tag -l "v${VERSION}" "v${VERSION}rc*" | sort -V
}

# Gate A over every release point: published blobs byte-identical to the raw source.
verify_content() {
  local src="$1" pub="$2"; local -n _snaps="$3"
  local s vrc=0
  for s in "${_snaps[@]}"; do content_fidelity_one "${s%%|*}" "${s##*|}" "${src}" "${pub}" || vrc=1; done
  [ "${vrc}" -eq 0 ] || die "content fidelity check failed; refusing to publish."
}

# Gate B over every release point: published tree matches a fresh, independent filter rerun.
verify_tree() {
  local src="$1" pub="$2" sync_script="$3"; local -n _snaps="$4"
  local s vrc=0
  for s in "${_snaps[@]}"; do tree_match_one "${s%%|*}" "${s##*|}" "${src}" "${pub}" "${sync_script}" || vrc=1; done
  [ "${vrc}" -eq 0 ] || die "tree match check failed; refusing to publish."
}

# Content + tree checks for points built this run (tag set checked separately).
verify_points() {
  local src="$1" pub="$2" sync_script="$3"; local -n _plan="$4"
  verify_content "${src}" "${pub}" _plan
  verify_tree "${src}" "${pub}" "${sync_script}" _plan
}

# --- build path -------------------------------------------------------------

# Skip tag commits already on the branch (ancestor of HEAD); a freshly created branch has none.
points_to_build() {
  local pub="$1"; local -n _in="$2" _out="$3"
  local s tag
  _out=()
  for s in "${_in[@]}"; do
    tag="${s##*|}"
    if git -C "${pub}" rev-parse -q --verify "refs/tags/${tag}^{commit}" >/dev/null 2>&1 \
       && git -C "${pub}" merge-base --is-ancestor "refs/tags/${tag}^{commit}" HEAD 2>/dev/null; then
      continue
    fi
    _out+=("${s}")
  done
}

# Expose build facts to the workflow (GITHUB_OUTPUT): the tags to push and the
# resolved dest branch the caller pushes to. No-op outside Actions.
emit_build_outputs() {
  local dest_branch="$1"; local -n _tags="$2"
  if [ -n "${GITHUB_OUTPUT:-}" ]; then
    {
      echo "public_release_tags=${_tags[*]}"
      echo "dest_branch=${dest_branch}"
    } >> "${GITHUB_OUTPUT}"
  fi
}

ensure_clean_tree() {
  local repo="$1" label="$2" untracked
  git -C "${repo}" diff --quiet || die "${label} has unstaged changes; refusing to publish."
  git -C "${repo}" diff --cached --quiet || die "${label} has staged changes; refusing to publish."
  # -z so paths with newlines are detected; tr only for the error message.
  untracked="$(git -C "${repo}" ls-files --others -z | tr '\0' '\n')"
  [ -z "${untracked}" ] || die "${label} has untracked files; refusing to publish:"$'\n'"${untracked}"
}

# Fast-forward existing release/<version>, or create from public default.
checkout_publish_branch() {
  local pub="$1" dest_branch="$2" base="$3"
  if git -C "${pub}" ls-remote --exit-code --heads origin "${dest_branch}" >/dev/null 2>&1; then
    git -C "${pub}" checkout -q -B "${dest_branch}" "origin/${dest_branch}"
    ensure_clean_tree "${pub}" "public clone ${pub}"
    echo "mode=publish (existing ${dest_branch})"
  else
    git -C "${pub}" checkout -q -B "${dest_branch}" "origin/${base}"
    echo "mode=publish (new ${dest_branch} off ${base})"
  fi
}

# Build plan points not yet on the branch; fills built tags for verify + push.
append_points() {
  local src="$1" pub="$2" dest_branch="$3" base="$4" sync_script="$5"
  local -n _plan="$6" _built="$7" _tags="$8"
  points_to_build "${pub}" _plan _built
  _tags=()
  if [ "${#_built[@]}" -eq 0 ]; then
    echo "=== no new rc points to append ==="
    return
  fi
  build_branch "${src}" "${pub}" "${dest_branch}" "${base}" "${sync_script}" _built
  local s; for s in "${_built[@]}"; do _tags+=("${s##*|}"); done
  echo "=== appended ${#_built[@]} rc point(s): ${_tags[*]} ==="
}

# Advance the public branch to the current internal HEAD content (one "Sync"
# commit; a no-op when the tip already matches), and once the release is cut move
# v<version> onto that tip. rc tags never move. Appends the tip's verify point
# (and, when cut, the moved v<version> tag) to the caller's arrays.
sync_tip() {
  local src="$1" pub="$2" dest_branch="$3" sync_script="$4" cut="$5"
  local -n _points="$6" _tags="$7"
  local wt=""
  echo "=== advancing ${dest_branch} tip to internal HEAD ==="
  materialize "${src}" "HEAD" wt
  wipe_and_refill "${wt}" "${pub}" "${sync_script}"
  if [ "${cut}" = true ]; then
    commit_sync "${pub}" "${VERSION}" "No new content; v${VERSION} already at the ${dest_branch} tip."
    retag "${pub}" "v${VERSION}"
    _points+=("HEAD|v${VERSION}")
    _tags+=("v${VERSION}")
  else
    # Not cut: advance the branch only; verify the tip against the branch ref.
    commit_sync "${pub}" "${VERSION}" "No new content; ${dest_branch} already current."
    _points+=("HEAD|${dest_branch}")
  fi
}

# --- main -------------------------------------------------------------------
# Build and verify the release branch in the caller-provided public clone,
# leaving it push-ready. Never clones and never writes to the public repo.
main() {
  local src pub dest_branch sync_script
  resolve_paths src pub dest_branch sync_script
  need_sync "${sync_script}"
  fetch_public_refs "${pub}"

  echo "version=${VERSION}"
  echo "source=${src}"; echo "public=${pub}"

  # --base-branch overrides the base (default: public repo default via
  # public_base); it must name a ref already fetched into the clone by
  # fetch_public_refs.
  local base
  if [ -n "${BASE_BRANCH}" ]; then
    git -C "${pub}" show-ref --verify --quiet "refs/remotes/origin/${BASE_BRANCH}" \
      || die "--base-branch '${BASE_BRANCH}' not found as origin/${BASE_BRANCH} in the public clone."
    base="${BASE_BRANCH}"
  else
    base="$(public_base "${pub}")"
  fi
  local plan=() built_points=() built_tags=()
  echo "base=${base}"
  read_plan "${src}" plan
  local cut=false
  if git -C "${src}" rev-parse -q --verify "refs/tags/v${VERSION}" >/dev/null 2>&1; then cut=true; fi
  [ "${#plan[@]}" -gt 0 ] || [ "${cut}" = true ] \
    || die "no v${VERSION} or v${VERSION}rc* tag found in the internal source."
  print_plan plan

  checkout_publish_branch "${pub}" "${dest_branch}" "${base}"

  # Append any not-yet-published rc tags (immutable), then advance the branch tip
  # to the current internal HEAD (moving v<version> onto it once the release is cut).
  append_points "${src}" "${pub}" "${dest_branch}" "${base}" "${sync_script}" plan built_points built_tags
  sync_tip "${src}" "${pub}" "${dest_branch}" "${sync_script}" "${cut}" built_points built_tags

  echo "=== verifying ${#built_points[@]} release point(s) ==="
  verify_tags "${src}" "${pub}"
  verify_points "${src}" "${pub}" "${sync_script}" built_points
  echo "=== all release points verified ==="

  # Outputs only after verification. The push lives in the workflow (see
  # push_to_public_git.yml); here we just expose the facts it needs. Docs are
  # published by a separate downstream job.
  emit_build_outputs "${dest_branch}" built_tags
}

main
