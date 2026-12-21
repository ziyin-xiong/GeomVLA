#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ROBOTWIN_ROOT="${1:-${ROBOTWIN_ROOT:-${REPO_ROOT}/third_party/RoboTwin}}"
ROBOTWIN_COMMIT=0aeea2d669c0f8516f4d5785f0aa33ba812c14b4
PATCH="${SCRIPT_DIR}/robotwin2_eval.patch"

if [[ ! -d "${ROBOTWIN_ROOT}/.git" ]]; then
  git clone https://github.com/RoboTwin-Platform/RoboTwin.git "${ROBOTWIN_ROOT}"
  git -C "${ROBOTWIN_ROOT}" -c advice.detachedHead=false checkout "${ROBOTWIN_COMMIT}"
fi

head="$(git -C "${ROBOTWIN_ROOT}" rev-parse HEAD)"
if [[ "${head}" != "${ROBOTWIN_COMMIT}" ]]; then
  echo "RoboTwin at ${ROBOTWIN_ROOT} is at ${head}; GeomVLA expects ${ROBOTWIN_COMMIT}." >&2
  echo "Run: git -C ${ROBOTWIN_ROOT} checkout ${ROBOTWIN_COMMIT}" >&2
  exit 1
fi

if git -C "${ROBOTWIN_ROOT}" apply --reverse --check "${PATCH}" 2>/dev/null; then
  echo "GeomVLA evaluation patch already applied to ${ROBOTWIN_ROOT}."
else
  git -C "${ROBOTWIN_ROOT}" apply "${PATCH}"
  echo "Applied GeomVLA evaluation patch to ${ROBOTWIN_ROOT}."
fi
