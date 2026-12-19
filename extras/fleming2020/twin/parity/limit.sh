# Sourced by the job scripts here, from extras/fleming2020.
# limit DURATION CMD ARGS...: CMD under a time limit. Where our job queue's own timeout is installed
# (`scruff timeout`, whose clock stops while the queue pauses the job for other work) it is used;
# elsewhere, coreutils timeout.
limit() {
  if command -v scruff >/dev/null 2>&1; then scruff timeout "$@"; else timeout "$@"; fi
}
