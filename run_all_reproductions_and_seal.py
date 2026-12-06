#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Master Cross-Lab Verification & Cryptographic Sealing Runner (`RSI-Quant-Lab`).

Executes `unittest` discovery across all 7 Paper Reproduction Modules inside isolated
subprocesses, verifies `0` failures and `0` errors across all unit tests, audits
cliche-free cleanliness of every `DEEP_DIVE_MASTERY.md`, and writes
`SEALED_REPRODUCTION_MANIFEST.json` relative to `Path(__file__).resolve().parent`.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

LAB_ROOT = Path(__file__).resolve().parent
DEFAULT_WINDOWS_GCC_BIN = Path(r"C:\msys64\ucrt64\bin")

MODULES: List[str] = [
    "mod1_pace_addis_accept_gate",
    "mod2_ksearch_baco_hebo_panko",
    "mod3_subtb_gflownet_dpp_diversity",
    "mod4_abmcts_qomax_sage_memory",
    "mod5_mirage_eggmind_boca_superopt",
    "mod6_rlvr_kevin_atrl_azr_spc",
    "mod7_bilevel_dgm_rdagent_closed_loop",
]

RAN_RE = re.compile(r"Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+)s")
CLICHE_RE = re.compile(r"(?:不是|并非)[^，。；\n]{1,40}而是")
EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", "test_cpp_tmp", ".venv", "venv"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".dll", ".so", ".dylib", ".exe", ".o", ".obj"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_cxx_bin_dir() -> str | None:
    env_dir = os.environ.get("MINGW_BIN_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    which_gpp = shutil.which("g++")
    if which_gpp:
        return str(Path(which_gpp).resolve().parent)
    if DEFAULT_WINDOWS_GCC_BIN.is_dir():
        return str(DEFAULT_WINDOWS_GCC_BIN)
    return None


def _cleanup_transient_build_artifacts() -> None:
    """Remove transient compiled binaries and temporary C++ test directories."""
    for mod_name in MODULES:
        mod_dir = LAB_ROOT / mod_name
        tmp_dir = mod_dir / "artifacts" / "test_cpp_tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        for p in mod_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".dll", ".so", ".dylib", ".o", ".obj"}:
                p.unlink(missing_ok=True)


def run_module_tests(mod_name: str) -> Dict[str, Any]:
    mod_dir = LAB_ROOT / mod_name
    env = dict(os.environ)
    cxx_bin = _resolve_cxx_bin_dir()
    if cxx_bin and cxx_bin.lower() not in env.get("PATH", "").lower():
        env["PATH"] = f"{cxx_bin}{os.pathsep}{env.get('PATH', '')}"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=str(mod_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    wall_s = round(time.perf_counter() - t0, 3)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = RAN_RE.search(combined)
    tests_ran = int(m.group(1)) if m else 0
    passed = (proc.returncode == 0) and (tests_ran > 0) and ("OK" in combined)

    report_path = mod_dir / "artifacts" / "report.json"
    md_path = mod_dir / "DEEP_DIVE_MASTERY.md"
    cliches = len(CLICHE_RE.findall(md_path.read_text(encoding="utf-8"))) if md_path.exists() else -1

    print(
        f"  [{mod_name}] rc={proc.returncode} | tests={tests_ran} | passed={passed} | "
        f"report={report_path.exists()} | md_cliches={cliches} | wall={wall_s}s",
        flush=True,
    )
    if not passed:
        print(combined[-3000:], flush=True)

    return {
        "module": mod_name,
        "returncode": proc.returncode,
        "tests_ran": tests_ran,
        "passed": passed,
        "wall_seconds": wall_s,
        "report_exists": report_path.exists(),
        "mastery_md_exists": md_path.exists(),
        "mastery_md_cliche_count": cliches,
    }


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 84)
    print("RSI-Quant-Lab: Frontier Recursive Self-Improvement Reproduction — Full Verification")
    print("=" * 84)

    mod_results: List[Dict[str, Any]] = []
    total_tests = 0
    all_passed = True

    for m in MODULES:
        res = run_module_tests(m)
        mod_results.append(res)
        total_tests += int(res["tests_ran"])
        if not res["passed"] or not res["report_exists"] or not res["mastery_md_exists"]:
            all_passed = False

    _cleanup_transient_build_artifacts()

    # Compute deterministic Merkle root across all lab source & report artifacts
    tracked_files: List[Dict[str, Any]] = []
    for p in sorted(LAB_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(LAB_ROOT).parts
        if any(part in EXCLUDED_DIRS for part in rel_parts):
            continue
        if p.suffix.lower() in EXCLUDED_SUFFIXES:
            continue
        rel = p.relative_to(LAB_ROOT).as_posix()
        if rel == "SEALED_REPRODUCTION_MANIFEST.json":
            continue
        tracked_files.append({
            "path": rel,
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })

    merkle_hasher = hashlib.sha256()
    for entry in tracked_files:
        merkle_hasher.update(f"{entry['path']}:{entry['sha256']}\n".encode("utf-8"))
    merkle_root = merkle_hasher.hexdigest()

    wall_total = round(time.perf_counter() - t0, 3)

    manifest = {
        "lab": "RSI-Quant-Lab",
        "sealed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "total_modules": len(MODULES),
        "total_unit_tests_executed": total_tests,
        "all_modules_passed": all_passed,
        "total_verification_wall_seconds": wall_total,
        "lab_merkle_root_sha256": merkle_root,
        "module_results": mod_results,
        "tracked_file_count": len(tracked_files),
        "tracked_files": tracked_files,
    }

    out_path = LAB_ROOT / "SEALED_REPRODUCTION_MANIFEST.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("-" * 84)
    print(
        f"SUMMARY: modules={len(MODULES)} | total_tests={total_tests} | "
        f"all_passed={all_passed} | merkle={merkle_root[:16]}... | wall={wall_total}s"
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
