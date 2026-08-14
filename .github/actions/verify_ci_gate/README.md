<!-- Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved. -->
<!-- SPDX-License-Identifier: MIT -->

# `verify_ci_gate`

Aggregates the results of several upstream jobs into a **single** pass/fail so a
branch-protection rule can require **one** check instead of many.

## The problem it solves

Our PR workflows run their test legs conditionally. Each leg self-gates on
[`actions-ext/dorny-paths-filter`](https://github.com/dorny/paths-filter): if a
PR doesn't touch the paths a leg cares about, that leg is **skipped** so we don't
burn a runner on irrelevant work (e.g. a docs-only PR shouldn't run the ROCm
torch suite).

That optimization collides with GitHub branch protection, which can only require
a check **by name**:

| Leg is marked… | PR that skips the leg | PR where the leg runs and fails |
|----------------|-----------------------|---------------------------------|
| **required**   | ❌ check never reports → PR stuck "pending" forever | ✅ blocked (correct) |
| **optional**   | ✅ merges (correct)    | ❌ **merges anyway** — failing CI reaches `main` |

There's no per-job setting for "required only when it runs." Both columns are
broken in one direction.

## How it works

Add **one** gate job that:

1. `needs:` every leg you want to enforce.
2. Runs with `if: ${{ always() && github.event_name == 'pull_request' }}` — so
   it runs (and reports a status) even when some of its `needs:` were skipped or
   failed. Without `always()`, a skipped/failed upstream would skip the gate too,
   reintroducing the exact problem.
3. Calls this action with `results: ${{ join(needs.*.result, ' ') }}`.

The action inspects each result token:

- `failure` or `cancelled` → **gate fails** (blocks the merge).
- `success` or `skipped` → **counts as a pass**. A `skipped` leg means the path
  filter legitimately excluded it, which must not block unrelated PRs.

Then, in branch protection, you require **only the gate job** and drop the
per-leg required entries. Result:

- PR doesn't touch relevant paths → legs skip → gate passes → merge allowed.
- Any leg runs and fails → gate fails → merge blocked.

### Why `needs.*.result` and not the action

`needs.*.result` is only available in the **caller's** job context, so the
`needs:` list and the `if:` condition stay in each workflow — they can't be moved
into the action. This action owns just the pass/fail decision, so "what result
counts as merge-blocking" lives in exactly one place across all workflows.

## Inputs

| Input | Required | Default | Description |
|-------|----------|---------|-------------|
| `results` | yes | — | Space-separated job results. Normally `${{ join(needs.*.result, ' ') }}`. |
| `gate-name` | no | `ci-gate` | Label used in log output to identify which gate ran. |

## Outputs

None. The gate signals via the step's exit code (pass/fail).

## Usage

### Minimal

```yaml
  ci-gate:
    needs: [test-torch, test-onnx, test-ci, test-cli, test-contrib]
    if: ${{ always() && github.event_name == 'pull_request' }}
    runs-on: [Ubuntu]
    steps:
      - uses: actions/checkout@v4   # required: action is referenced by local path
      - uses: ./.github/actions/verify_ci_gate
        with:
          results: ${{ join(needs.*.result, ' ') }}
          gate-name: ci-gate
```

> Because the action is referenced as a local path (`./.github/actions/...`), the
> job must `actions/checkout` the repo first, otherwise the action files aren't
> on disk.

### Real examples in this repo

- `pr_prebuilt_wheel_testing.yml` → the `ci-gate` job (all test/doc legs).
- `ci_build_with_kernels.yml` → the `kernels-gate` job (all `compile-kernels-*` legs).

## Branch-protection setup (manual, one-time)

After a workflow using this action is on the default branch:

1. In branch-protection rules for `main` / `release/**`, add the gate job as a
   **required** status check (e.g. `PR check pipelines - Build, Test, Lint & Docs / ci-gate`).
2. **Remove** the individual leg checks from the required list — they're the ones
   that go stale-pending on a skip.

## Gotchas

- **Keep the `needs:` list current.** A new leg is only enforced once it's added
  to the gate's `needs:`. Forgetting silently makes that leg non-blocking again.
- **Don't require a leg *and* the gate.** Requiring a leg directly reintroduces
  the stuck-pending problem for PRs that skip it. Require the gate only.
- **Not for informational jobs.** A scan that's meant to notify-and-move-on
  (e.g. a Coverity → Teams job) should stay *optional*, not be folded into a gate.
