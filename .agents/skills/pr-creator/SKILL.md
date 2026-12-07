---
name: pr-creator
description: Write and open GitHub pull requests for Sector AI, or finish preparing a PR by checking its release-note label. Use when asked to open, create, or draft a PR, write its title or description, or categorize a PR for the changelog.
---

# PR creator

Open a reviewable PR and make sure GitHub can put it in the right release-note section. GitHub uses PR **labels**, not titles like `feat:` or `fix:`.

## Inspect the change

1. Confirm the destination repository, base branch (normally `master`), source repository, and head branch. For local work, check `git status --short --branch`, fetch the destination base, record the local head SHA with `git rev-parse --verify <head-ref>`, and inspect `git diff <base-ref>...<reviewed-sha>`. Use the whole diff, not just the latest commit. Account for any intended uncommitted changes before opening the PR; don't stage unrelated work. Ask if the scope is unclear.
2. Check for an existing open PR with `gh pr list --repo OWNER/REPO --state open --base <base> --head <head> --json number,baseRefName,headRefName,headRefOid,headRepository,headRepositoryOwner,isDraft,url`. Use the bare head branch name for `list`, which does not accept `OWNER:BRANCH`. Match the source repository using `headRepositoryOwner.login` and `headRepository.name` as well as the branch names. Reuse that PR rather than opening a duplicate, and edit only what the user asked to change. If its `headRefOid` differs from the reviewed local SHA, report both SHAs and update the existing PR branch only if authorized. For work on a specific existing PR without local changes, inspect its diff and metadata directly and use its `headRefOid` as the reviewed SHA.
3. Write a title that states the main outcome. In the body, summarize what changed and why, then list the checks actually run and their results. Call out config changes, upgrade steps, or compatibility impact when relevant. Do not claim unrun checks passed.

Treat “draft a PR,” wording requests, and preview requests as requests for the proposed title, body, and label in chat unless the user explicitly asks to create a PR on GitHub. For a preview, don't push or edit anything on GitHub; `gh pr create --dry-run` can still push. If the user asks to open a draft on GitHub, use `gh pr create --draft`. If an exact matching PR already exists in a different draft state, report that state without changing it unless asked.

## Choose a release-note label

Read `.github/release.yml` from the destination repository's base branch and check the labels that exist there (`gh label list --repo OWNER/REPO --limit 100 --json name`). Choose one existing, non-excluded label that matches the primary user-facing effect:

- `breaking` for an incompatible change, even if it also adds a feature.
- `enhancement` (or `feature` if configured and present) for new functionality.
- `bug` (or `fix` if configured and present) for a correction to existing behavior.
- `dependencies` for a dependency-only change.
- `documentation` for documentation-only changes.

Classify the behavior, not the type of files touched. New functionality with docs is still a feature; restoring documented behavior is a fix. Explain that a PR will appear under **Other changes** only if the wildcard category applies and no configured category or exclusion takes precedence. If a category fits but its label is missing, report the missing label instead of creating one without authorization.

Reserve `release` for the version-bump workflow; use the release skill for those PRs. Don't add `skip-changelog` unless the user explicitly wants the PR excluded. Both labels exclude a PR from generated notes.

## Open and verify

Before pushing to open or update a PR, use `git remote get-url --push --all <source-remote>` to verify exactly one push destination and confirm it points to the intended source repository. Git pushes to every configured push URL, so use a single-destination remote. Verify the pushed branch is distinct from the PR base and that the committed PR diff is nonempty. In the same repository, head and base branch names must differ. If the current branch is the base, put the intended changes on a separate head branch first; never push the base to prepare a PR. If `git diff --quiet <base-ref>...<reviewed-sha> --` exits `0`, stop because there is no PR diff; exit `1` means differences, and any other result is an error to resolve.

Choose the `create --head` value before pushing. A bare branch name targets the destination repository; for a user-owned fork, use `USER:BRANCH`. GitHub CLI does not support an organization as the owner in this syntax. If the verified source cannot be expressed, report the limitation instead of pushing or falling back to a bare branch name.

Push the reviewed commit to the verified head branch with an explicit refspec and disable tag following (`git push --no-follow-tags <source-remote> <reviewed-sha>:refs/heads/<head>`). If opening a new PR, create it with explicit destination, base, and head, a reviewed title and body, and `--label` for the selected label when one is available:

```sh
gh pr create --repo roryeckel/sector-ai --base master --head my-branch --title "Describe the outcome" --body-file pr-body.md --label enhancement
```

For an existing PR, inspect its labels first. If the user authorized a category correction, use `gh pr edit <number> --repo OWNER/REPO --add-label <new-label> --remove-label <superseded-labels>`, omitting flags for changes that aren't needed. Remove only superseded release-category labels and preserve unrelated labels. If a `release` or `skip-changelog` exclusion is present, report that the PR is excluded and leave the exclusion in place unless the user explicitly authorizes removing it.

Read the PR back with `gh pr view <number> --repo OWNER/REPO --json url,baseRefName,headRefName,headRefOid,headRepository,headRepositoryOwner,isDraft,labels` to verify the source repository, branches, draft state, and resulting category or exclusion. Compare `headRefOid` with the reviewed SHA; if they differ, report the mismatch and don't claim that the PR includes the reviewed work. If creation reports an error, look up the exact PR before retrying. If a label change failed, report the verified state. Link the PR to the active session if the harness supports it.

Run `gh pr checks <number> --repo OWNER/REPO` before reporting CI status. Confirm the PR head still matches the reviewed SHA after reading the checks; don't attribute checks from a different commit to the reviewed work. Report pending or failed checks from the output; if no checks are reported or status is unavailable, say so. Return the PR URL, its verified category or exclusion, and the check status. Stop at the PR; do not merge it or publish a release as part of this workflow.
