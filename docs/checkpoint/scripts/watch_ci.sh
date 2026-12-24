# waits (at most 12 minutes) until the checks for one commit finish, then prints each job
sha=$1; for i in $(seq 1 36); do
  row=$(gh api "repos/Rahul2-5/SpectraCheck/actions/runs?head_sha=$sha&per_page=1" --jq '.workflow_runs[0] | "\(.id) \(.status) \(.conclusion)"' 2>/dev/null)
  set -- $row; if [ "$2" = completed ]; then echo "run $1: $3"; gh api "repos/Rahul2-5/SpectraCheck/actions/runs/$1/jobs" --jq '.jobs[] | "  \(.name): \(.conclusion)  (\(.steps | map(select(.conclusion=="failure") | .name) | join(", ")))"'; exit 0; fi; sleep 20; done; echo "still not finished: $row"
