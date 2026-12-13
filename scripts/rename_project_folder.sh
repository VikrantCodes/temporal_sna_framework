#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PARENT="$(dirname "$ROOT")"
CURRENT="$(basename "$ROOT")"
TARGET_NAME="comparative_social_observatory"
TARGET="$PARENT/$TARGET_NAME"

if [[ "$CURRENT" == "$TARGET_NAME" ]]; then
  echo "Project folder is already named $TARGET_NAME"
  exit 0
fi
if [[ "$CURRENT" != "temporal_sna_framework" ]]; then
  echo "Refusing to rename unexpected folder '$CURRENT'. Expected 'temporal_sna_framework' or '$TARGET_NAME'." >&2
  exit 2
fi
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  case "$VIRTUAL_ENV" in
    "$ROOT"/*) echo "Deactivate the virtual environment first: deactivate" >&2; exit 2 ;;
  esac
fi
if [[ -e "$TARGET" ]]; then
  echo "Refusing to overwrite existing target: $TARGET" >&2
  exit 2
fi
cd "$PARENT"
mv "$CURRENT" "$TARGET_NAME"
printf '\nRenamed project folder:\n%s\n' "$TARGET"
printf '\nNext, recreate the virtual environment safely (the old venv is preserved in the renamed directory):\n'
printf 'cd "%s"\n' "$TARGET"
printf 'mv venv venv_before_project_rename_backup\n'
printf 'python3 -m venv venv\nsource venv/bin/activate\npython -m pip install --upgrade pip\npython -m pip install -r requirements.txt\npython -m pytest -q\n'
printf '\nKeep venv_before_project_rename_backup until the new environment and tests pass.\n'
