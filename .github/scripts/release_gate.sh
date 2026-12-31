#!/usr/bin/env bash
# An eligible SHA is on main and passed ci.yml itself, not a pull request's synthetic merge commit.
set -euo pipefail
dry=false
if [[ ${1:-} == --dry-run ]]; then dry=true; shift; fi
sha=$(git rev-parse --verify "$1^{commit}")
main=$2
repo=$3

refuse() {
  if [[ $dry == true ]]; then
    echo "::warning::Dry run: $1; a release tag on this commit would be refused."
  else
    echo "::error::$1"
    exit 1
  fi
}

git merge-base --is-ancestor "$sha" "$main" || refuse "$sha is not on $main"
runs=$(gh api "repos/$repo/actions/workflows/ci.yml/runs?head_sha=$sha&status=success&per_page=100" \
  --jq '[.workflow_runs[] | select(.event == "push" or .event == "workflow_dispatch") | .html_url] | join(" ")')
if [[ -n $runs ]]; then
  echo "Successful ci for $sha: $runs"
else
  refuse "No successful ci run for $sha; wait for ci on main to pass before publishing"
fi
