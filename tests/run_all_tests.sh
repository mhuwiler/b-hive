#!/usr/bin/env bash
#
# run_all_tests.sh
# Runs a suite of test scripts and prints a short summary at the end.
# Exits 0 when everything passes, 1 otherwise.

set -euo pipefail

sep="------------------------"
tests=(
  "test_iterations.sh"
  "test_offline.sh"
  "test_hlt.sh"
  "test_LT.sh"
  "test_modjet.sh"
  "test_numpy.sh"
  "test_paired.sh"
  "test_parquet.sh"
)

printf "\nStarting test run at %s\n\n" "$(date)"
failures=()                      

for t in "${tests[@]}"; do
  printf '%s\n%s\n%s\n%s\n%s\n\n' \
       "$sep" "$sep" "$t" "$sep" "$sep"

  if bash "tests/$t"; then
    printf "PASSED\n\n\n"
  else
    printf "FAILED\n\n\n"
    failures+=("$t")
  fi
done

printf "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
if ((${#failures[@]} == 0)); then
  echo "All ${#tests[@]} tests passed!"
  exit 0
else
  echo "${#failures[@]} of ${#tests[@]} tests failed:"
  for f in "${failures[@]}"; do
    echo "    • $f"
  done
  exit 1
fi
