#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "${script_dir}/.." && pwd)"
audit_dir="$(mktemp -d)"
trap 'rm -rf -- "${audit_dir}"' EXIT

cd "${project_dir}"
# Audit the entire deployed environment, including transitive dependencies.
# A second pip resolution would not use uv's lockfile or its Chroma override.
uv lock --check
export UV_PROJECT_ENVIRONMENT="${audit_dir}/runtime"
uv sync --frozen --no-dev --no-install-project
runtime_python="${UV_PROJECT_ENVIRONMENT}/bin/python"
site_packages="$("${runtime_python}" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
"${runtime_python}" -c 'from src.infrastructure.vector_db import ChromaVectorStore'

# Chroma has no fixed release for these server-mode advisories. The application
# uses only embedded PersistentClient; see SECURITY.md for the deployment rule.
uvx pip-audit --strict --path "${site_packages}" \
  --ignore-vuln PYSEC-2026-311 \
  --ignore-vuln PYSEC-2026-3813 \
  --ignore-vuln PYSEC-2026-3814 \
  --ignore-vuln PYSEC-2026-3815
