#!/usr/bin/env python3
"""Deterministic PR policy enforcement for opengfx1030/radiance CONTRIBUTING.md."""

from __future__ import annotations

import dataclasses
import os
import re
import subprocess
import sys

REQUIRED_SECTIONS = (
    "Summary",
    "Scope",
    "Upstream / Fork Diff Impact",
    "Local & CI Verification",
    "GPU Hardware Verification",
)

TITLE_RE = re.compile(r"^[a-z0-9][a-z0-9_./-]*:\s+\S")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.M)
CHECKED_BOX_RE = re.compile(r"^\s*(?:-\s+)*-\s*\[[xX]\]", re.M)
PLACEHOLDER_RE = re.compile(r"^(n/?a|none|tbd|todo|-+|—)$", re.I)

ALLOWED_WITHOUT_DIFF_NOTE = ("libgfx1030/", "docs/", ".github/")
ALLOWED_EXACT_WITHOUT_DIFF_NOTE = {"CONTRIBUTING.md", "README.md"}


@dataclasses.dataclass
class CheckResult:
    name: str
    passed: bool
    details: str


def strip_html_comments(text: str) -> str:
    return HTML_COMMENT_RE.sub("", text or "")


def parse_sections(body: str) -> dict[str, str]:
    clean = strip_html_comments(body)
    matches = list(HEADING_RE.finditer(clean))
    sections: dict[str, str] = {}
    for i, m in enumerate(matches):
        name = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(clean)
        sections[name] = clean[start:end].strip()
    return sections


def is_placeholder(value: str) -> bool:
    s = value.strip().strip("`").strip()
    return not s or bool(PLACEHOLDER_RE.match(s))


def extract_bullet_value(section_body: str, label: str) -> str:
    pattern = re.compile(
        rf"^\s*(?:-\s*)?(?:\*\*)?`?{re.escape(label)}`?(?:\*\*)?\s*:\s*(?:\*\*)?\s*(.*)$",
        re.M | re.I,
    )
    m = pattern.search(section_body)
    return m.group(1).strip() if m else ""


def get_changed_files(base_sha: str, changed_files_env: str | None = None) -> list[str]:
    if changed_files_env is not None:
        return [line.strip() for line in changed_files_env.splitlines() if line.strip()]
    if not base_sha:
        return []
    out = subprocess.check_output(
        ["git", "diff", "--name-only", base_sha, "HEAD"],
        text=True,
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def evaluate_pr(
    base: str,
    title: str,
    body: str,
    labels: set[str],
    changed_files: list[str],
) -> list[CheckResult]:
    results: list[CheckResult] = []
    sections = parse_sections(body)

    # 1. Base branch policy
    if base == "upstream":
        results.append(
            CheckResult(
                "base_branch",
                False,
                "PR targets 'upstream', which mirrors Codeberg StillDeadcode/radiance. Target 'gfx1030' instead.",
            )
        )
    elif base != "gfx1030" and "stacked-pr" not in labels:
        results.append(
            CheckResult(
                "base_branch",
                False,
                f"PR targets '{base}'; CONTRIBUTING.md requires targeting 'gfx1030' (or add the 'stacked-pr' label for intentional stacked PRs).",
            )
        )
    else:
        note = f"base='{base}'" + (" (stacked-pr)" if base != "gfx1030" else "")
        results.append(CheckResult("base_branch", True, note))

    # 2. Title format
    if TITLE_RE.match(title.strip()):
        results.append(CheckResult("title_format", True, "Matches '<area>: <summary>'"))
    else:
        results.append(
            CheckResult(
                "title_format",
                False,
                f"PR title '{title}' must follow '<area>: <summary>' per CONTRIBUTING.md (e.g., 'libgfx1030: ...', 'ci: ...').",
            )
        )

    # 3. Required PR template sections
    missing = [h for h in REQUIRED_SECTIONS if h not in sections]
    section_errors: list[str] = []
    if missing:
        section_errors.append("missing section(s): " + ", ".join(f"`## {h}`" for h in missing))
    if "Summary" in sections and is_placeholder(sections["Summary"]):
        section_errors.append("`## Summary` is empty")
    if "Scope" in sections and not CHECKED_BOX_RE.search(sections["Scope"]):
        section_errors.append("`## Scope` has no checked box")

    if section_errors:
        results.append(CheckResult("template_sections", False, "; ".join(section_errors)))
    else:
        results.append(CheckResult("template_sections", True, "All required template sections present"))

    # 4. Upstream / Fork Diff Impact
    outside_files = [
        f
        for f in changed_files
        if not f.startswith(ALLOWED_WITHOUT_DIFF_NOTE) and f not in ALLOWED_EXACT_WITHOUT_DIFF_NOTE
    ]
    if not outside_files:
        results.append(CheckResult("upstream_diff_impact", True, "All changes confined to libgfx1030/docs/CI"))
    elif "Upstream / Fork Diff Impact" not in sections:
        results.append(
            CheckResult(
                "upstream_diff_impact",
                False,
                "Files outside libgfx1030/ changed and `## Upstream / Fork Diff Impact` is missing.",
            )
        )
    else:
        raw_impact = sections["Upstream / Fork Diff Impact"]
        sample = ", ".join(f"`{f}`" for f in outside_files[:5])
        extra = f" (+{len(outside_files) - 5} more)" if len(outside_files) > 5 else ""
        if not CHECKED_BOX_RE.search(raw_impact):
            results.append(
                CheckResult(
                    "upstream_diff_impact",
                    False,
                    f"PR modifies {len(outside_files)} file(s) outside libgfx1030/ ({sample}{extra}); "
                    "check the acknowledgment box under `## Upstream / Fork Diff Impact`.",
                )
            )
        else:
            results.append(
                CheckResult(
                    "upstream_diff_impact",
                    True,
                    f"Acknowledged for {len(outside_files)} non-libgfx1030 file(s)",
                )
            )

    # 5. GPU Hardware Verification
    gpu_files = [f for f in changed_files if f.startswith("libgfx1030/") or f.endswith(".hip")]
    if not gpu_files:
        results.append(CheckResult("gpu_verification", True, "No libgfx1030/ or .hip files modified"))
    elif "GPU Hardware Verification" not in sections:
        results.append(
            CheckResult(
                "gpu_verification",
                False,
                "libgfx1030/ or .hip files changed and `## GPU Hardware Verification` is missing.",
            )
        )
    else:
        gpu_body = sections["GPU Hardware Verification"]
        hw = extract_bullet_value(gpu_body, "Hardware & Topology")
        selftest = extract_bullet_value(gpu_body, "r2d_selftest")
        missing_gpu: list[str] = []
        if is_placeholder(hw):
            missing_gpu.append("Hardware & Topology")
        if is_placeholder(selftest):
            missing_gpu.append("r2d_selftest")
        if missing_gpu:
            results.append(
                CheckResult(
                    "gpu_verification",
                    False,
                    "libgfx1030/ or .hip files changed; `## GPU Hardware Verification` requires concrete non-N/A results for: "
                    + ", ".join(missing_gpu),
                )
            )
        else:
            results.append(CheckResult("gpu_verification", True, "Hardware & r2d_selftest reported"))

    return results


def write_step_summary(summary_path: str, results: list[CheckResult]) -> None:
    lines = [
        "### PR Policy Check",
        "",
        "| Check | Status | Details |",
        "|---|---|---|",
    ]
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        details = r.details.replace("|", "\\|")
        lines.append(f"| `{r.name}` | {status} | {details} |")
    lines.append("")
    with open(summary_path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main() -> int:
    base = os.environ.get("PR_BASE", "").strip()
    title = os.environ.get("PR_TITLE", "")
    body = os.environ.get("PR_BODY", "")
    labels = {l.strip() for l in os.environ.get("PR_LABELS", "").split(",") if l.strip()}
    base_sha = os.environ.get("BASE_SHA", "").strip()
    changed_env = os.environ.get("CHANGED_FILES")

    changed_files = get_changed_files(base_sha, changed_env)
    results = evaluate_pr(base, title, body, labels, changed_files)

    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"[{tag}] {r.name}: {r.details}")
        if not r.passed:
            print(f"::error::{r.name}: {r.details}")

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_path:
        write_step_summary(summary_path, results)

    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
