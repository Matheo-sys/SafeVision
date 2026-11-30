#!/usr/bin/env bash
# SafeVision — Pre-commit Git verification script
# Validates staged files against Privacy-by-Design, OWASP secret rules,
# file-size limits, and (optionally) Conventional Commits formatting.
#
# Usage:
#   ./.agents/skills/safevision-git/scripts/pre_commit_check.sh ["<commit message>"]

set -euo pipefail

COMMIT_MSG="${1:-}"
MAX_SIZE_BYTES=$((5 * 1024 * 1024)) # 5 MB
ERRORS=0

red()    { printf '\033[0;31m[ERROR]\033[0m %s\n' "$1"; }
yellow() { printf '\033[0;33m[WARN]\033[0m  %s\n' "$1"; }
green()  { printf '\033[0;32m[OK]\033[0m    %s\n' "$1"; }
blue()   { printf '\033[0;34m[INFO]\033[0m  %s\n' "$1"; }

file_size_bytes() {
  local target="$1"
  if stat -f%z "$target" >/dev/null 2>&1; then
    stat -f%z "$target"
  else
    stat -c%s "$target"
  fi
}

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  red "Not inside a Git repository."
  exit 1
fi

STAGED_FILES="$(git diff --cached --name-only --diff-filter=ACMR)"

if [ -z "$STAGED_FILES" ]; then
  red "No staged files found. Stage files with 'git add <paths>' before running this check."
  exit 1
fi

blue "Checking staged files..."

HAS_CODE_CHANGES=0
HAS_PROGRESS_UPDATE=0

while IFS= read -r file; do
  [ -z "$file" ] && continue

  lower_file="$(printf '%s' "$file" | tr '[:upper:]' '[:lower:]')"
  base_name="$(basename "$lower_file")"

  # Track code vs progress.md updates
  case "$lower_file" in
    apps/*|infra/*) HAS_CODE_CHANGES=1 ;;
    docs/progress.md) HAS_PROGRESS_UPDATE=1 ;;
  esac

  # 1. Block secret / environment files
  case "$base_name" in
    .env|.env.*)
      if [ "$base_name" != ".env.example" ]; then
        red "Forbidden secret/env file staged: $file"
        ERRORS=$((ERRORS + 1))
      fi
      ;;
    *.pem|*.key|*.p12|*.pfx)
      red "Forbidden private key/certificate file staged: $file"
      ERRORS=$((ERRORS + 1))
      ;;
  esac

  # 2. Block heavy local AI models (must be downloaded via OTA, not tracked in Git)
  case "$lower_file" in
    *.onnx|*.tflite|*.pt|*.pth)
      red "Heavy AI model file must not be committed to Git: $file"
      ERRORS=$((ERRORS + 1))
      ;;
  esac

  # 3. Privacy by Design: block video dumps and raw screenshots/captures
  case "$lower_file" in
    *.mp4|*.mov|*.avi|*.mkv|*.raw)
      red "Privacy/media guard: raw video or capture file staged: $file"
      ERRORS=$((ERRORS + 1))
      ;;
    *screenshot*|*capture*)
      case "$lower_file" in
        *.png|*.jpg|*.jpeg|*.webp|*.bmp)
          red "Privacy guard: suspected screenshot/capture image staged: $file"
          ERRORS=$((ERRORS + 1))
          ;;
      esac
      ;;
  esac

  # 4. Block local database files
  case "$lower_file" in
    *.sqlite|*.sqlite3|*.db)
      red "Local database file must not be committed: $file"
      ERRORS=$((ERRORS + 1))
      ;;
  esac

  # 5. Block files larger than 5 MB
  if [ -f "$file" ]; then
    size="$(file_size_bytes "$file")"
    if [ "$size" -gt "$MAX_SIZE_BYTES" ]; then
      red "File exceeds 5 MB limit ($size bytes): $file"
      ERRORS=$((ERRORS + 1))
    fi
  fi
done <<< "$STAGED_FILES"

# 6. Scan staged diff added lines for common secret patterns
# Exclude this script itself from secret-pattern scanning
STAGED_DIFF="$(git diff --cached --unified=0 -- . ':(exclude).agents/skills/safevision-git/scripts/pre_commit_check.sh' ':(exclude).agents/skills/safevision-git/SKILL.md')"

SECRET_REGEX='(sk_live_[0-9a-zA-Z]{16,}|sk_test_[0-9a-zA-Z]{16,}|rk_live_[0-9a-zA-Z]{16,}|whsec_[0-9a-zA-Z]{16,}|AKIA[0-9A-Z]{16}|-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----)'
if printf '%s\n' "$STAGED_DIFF" | grep -E '^\+' | grep -vE '^\+\+\+' | grep -qE "$SECRET_REGEX"; then
  red "Potential hardcoded secret or private key detected in staged diff!"
  ERRORS=$((ERRORS + 1))
fi

# 7. Validate Conventional Commit message if provided
if [ -n "$COMMIT_MSG" ]; then
  HEADER="$(printf '%s\n' "$COMMIT_MSG" | head -n 1)"
  HEADER_LEN="${#HEADER}"
  CC_REGEX='^(feat|fix|docs|refactor|test|chore|ci|perf|style|build)(\((agent|api|web|infra|docs|ci|git|deps)\))?!?: [a-z0-9].+$'

  if [ "$HEADER_LEN" -gt 72 ]; then
    red "Commit header exceeds 72 characters ($HEADER_LEN chars): $HEADER"
    ERRORS=$((ERRORS + 1))
  elif ! printf '%s\n' "$HEADER" | grep -qE "$CC_REGEX"; then
    red "Commit message does not match SafeVision Conventional Commits format:"
    red "  Expected: <type>(<scope>): <lowercase imperative summary>"
    red "  Types:    feat|fix|docs|refactor|test|chore|ci|perf|style|build"
    red "  Scopes:   agent|api|web|infra|docs|ci|git|deps"
    red "  Got:      $HEADER"
    ERRORS=$((ERRORS + 1))
  elif printf '%s\n' "$HEADER" | grep -qE '\.$'; then
    red "Commit header must not end with a trailing period: $HEADER"
    ERRORS=$((ERRORS + 1))
  else
    green "Commit message format valid: $HEADER"
  fi
fi

# 8. Non-blocking reminder for docs/progress.md when code changes are staged
if [ "$HAS_CODE_CHANGES" -eq 1 ] && [ "$HAS_PROGRESS_UPDATE" -eq 0 ]; then
  yellow "Code changes detected without docs/progress.md update. Remember to update docs/progress.md once the task/US is validated."
fi

if [ "$ERRORS" -gt 0 ]; then
  red "Pre-commit check failed with $ERRORS error(s)."
  exit 1
fi

green "All SafeVision pre-commit checks passed."
