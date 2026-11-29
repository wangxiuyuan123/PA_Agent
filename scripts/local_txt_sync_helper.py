#!/usr/bin/env python3
"""PA_Agent Local Inbox Sync, Auto-Snapshot & Test Helper (macOS & Windows, Zero Dependencies).

Safe, human-in-the-loop local workflow tool (does NOT interact with or automate any web UI):
  1. Auto-Snapshot (PyCharm -> Web): Watches your local repo for any code saves and
     automatically updates ~/Desktop/pa_outbox/<repo_name>_latest_code.txt (skipping
     large data/CSVs, .git, caches, and binaries) so you can drag it into Web Gemini
     or any .txt-only model at any time.
  2. Inbox Sync (Web -> PyCharm): Watches ~/Desktop/pa_inbox/ for new .txt code bundles,
     parses `---- FILE: <rel_path> ----` blocks, asks for explicit [y/N] confirmation,
     backs up old files, applies edits strictly inside the repo, runs syntax + headless
     MTF checks (and optional backtest), writes `test_report_<timestamp>.txt` to
     ~/Desktop/pa_outbox/, and refreshes the latest code snapshot.

Usage:
  python3 scripts/local_txt_sync_helper.py
  python3 scripts/local_txt_sync_helper.py --run-backtest
  python3 scripts/local_txt_sync_helper.py --snapshot-once
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import py_compile
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = Path.home() / "Desktop"
DEFAULT_INBOX = DESKTOP / "pa_inbox"
DEFAULT_OUTBOX = DESKTOP / "pa_outbox"
BACKUP_ROOT = ROOT / ".local_sync_backups"

# Primary delimiter format used in PA_Agent txt bundles
BLOCK_RE = re.compile(
    r"-{10,}\s*FILE:\s*([^\n]+?)\s*-{10,}\r?\n(.*?)\r?\n-{10,}\s*END FILE:\s*\1\s*-{10,}",
    re.S,
)

IGNORED_DIRS = {
    ".git",
    ".idea",
    ".vscode",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".local_sync_backups",
    "node_modules",
    "dist",
    "build",
    "data",
    "logs",
    "cache",
    "tmp",
}

ALLOWED_EXTS = {
    ".py",
    ".txt",
    ".md",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".sh",
    ".command",
}


def parse_file_blocks(text: str) -> list[tuple[str, str]]:
    """Extract (relative_path, content) pairs from a .txt bundle."""
    matches = BLOCK_RE.findall(text)
    cleaned: list[tuple[str, str]] = []
    for rel, body in matches:
        rel_clean = rel.strip().replace("\\", "/").lstrip("/")
        if rel_clean:
            cleaned.append((rel_clean, body.rstrip("\r\n") + "\n"))
    return cleaned


def resolve_safe_target(repo_root: Path, rel_path: str) -> Path:
    """Ensure target path stays strictly inside repo_root (blocks path traversal)."""
    target = (repo_root / rel_path).resolve()
    root_resolved = repo_root.resolve()
    if root_resolved not in target.parents:
        raise ValueError(f"Refusing to write outside repo root: {rel_path!r}")
    return target


def collect_repo_snapshot_files(repo_root: Path, max_file_bytes: int) -> list[tuple[str, Path, int, int]]:
    """Return sorted list of (rel_posix_path, abs_path, mtime_ns, size) for tracked text/code files."""
    items: list[tuple[str, Path, int, int]] = []
    root_resolved = repo_root.resolve()
    for dirpath, dirnames, filenames in os.walk(root_resolved):
        dirnames[:] = sorted(
            d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".git")
        )
        for fname in sorted(filenames):
            if fname.startswith(".") or fname.endswith((".pyc", ".pyo", ".zip", ".csv", ".parquet")):
                continue
            p = Path(dirpath) / fname
            if p.suffix.lower() not in ALLOWED_EXTS:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size > max_file_bytes:
                continue
            rel = p.relative_to(root_resolved).as_posix()
            items.append((rel, p, st.st_mtime_ns, st.st_size))
    items.sort(key=lambda x: x[0])
    return items


def build_code_snapshot(
    repo_root: Path,
    outbox: Path,
    max_file_bytes: int,
    files: list[tuple[str, Path, int, int]] | None = None,
) -> tuple[Path, int, int]:
    """Write an atomic single-.txt code snapshot into outbox and return (path, file_count, total_bytes)."""
    if files is None:
        files = collect_repo_snapshot_files(repo_root, max_file_bytes)

    outbox.mkdir(parents=True, exist_ok=True)
    snap_name = f"{repo_root.name}_latest_code.txt"
    snap_path = outbox / snap_name
    tmp_path = outbox / f".{snap_name}.tmp"

    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = [
        f"# {repo_root.name} 最新代码快照",
        f"# 生成时间: {now_str}",
        f"# 仓库路径: {repo_root.resolve()}",
        f"# 收录文件数: {len(files)} (已自动跳过 .git / data / 缓存 / 大于 {max_file_bytes // 1024}KB 的文件)",
        "#",
        "# 文件目录索引:",
    ]
    for rel, _, _, sz in files:
        lines.append(f"#   - {rel} ({sz} bytes)")
    lines.append("")

    for rel, abs_path, _, _ in files:
        try:
            content = abs_path.read_text(encoding="utf-8", errors="replace").rstrip("\r\n")
        except OSError as exc:
            content = f"[读取失败: {exc}]"
        lines.append(f"-------------------- FILE: {rel} --------------------")
        lines.append(content)
        lines.append(f"-------------------- END FILE: {rel} --------------------")
        lines.append("")

    payload = "\n".join(lines)
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, snap_path)
    return snap_path, len(files), snap_path.stat().st_size


def snapshot_fingerprint(files: list[tuple[str, Path, int, int]]) -> tuple[tuple[str, int, int], ...]:
    return tuple((rel, mtime_ns, size) for rel, _, mtime_ns, size in files)


def run_cmd(cmd: list[str], cwd: Path, timeout_s: int = 180) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            encoding="utf-8",
            errors="replace",
        )
        out = (proc.stdout or "") + ("\n[STDERR]\n" + proc.stderr if proc.stderr else "")
        return proc.returncode, out.strip()
    except Exception as exc:
        return 1, f"Command failed: {exc}"


def process_txt_file(txt_path: Path, repo_root: Path, outbox: Path, run_backtest: bool) -> bool:
    """Process one .txt bundle from inbox. Returns True if files were written."""
    print(f"\n{'='*72}")
    print(f"[发现新方案文件] {txt_path.name}")
    raw = txt_path.read_text(encoding="utf-8", errors="replace")
    blocks = parse_file_blocks(raw)
    if not blocks:
        print("  未解析到标准 `---- FILE: ... ----` 代码块，跳过处理。")
        return False

    planned: list[tuple[str, Path, str]] = []
    for rel, body in blocks:
        try:
            target = resolve_safe_target(repo_root, rel)
        except ValueError as err:
            print(f"  [安全拦截] {err}")
            return False
        status = "覆盖" if target.exists() else "新增"
        print(f"  - [{status}] {rel} ({len(body.splitlines())} 行)")
        planned.append((rel, target, body))

    ans = input("\n确认写入以上文件并自动运行验证测试？[y/N]: ").strip().lower()
    if ans not in ("y", "yes"):
        print("  已取消写入。")
        return False

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = repo_root / ".local_sync_backups" / ts
    report_lines = [
        f"{repo_root.name} 本地同步与自动验收报告 ({ts})",
        f"来源文件: {txt_path.name}",
        f"仓库路径: {repo_root}",
        "=" * 72,
        "\n[1] 文件写入与语法检查",
    ]

    syntax_ok = True
    for rel, target, body in planned:
        if target.exists():
            bk = backup_dir / rel
            bk.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, bk)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
        if target.suffix == ".py":
            try:
                py_compile.compile(str(target), doraise=True)
                report_lines.append(f"  [OK] {rel} (语法检查通过)")
            except py_compile.PyCompileError as exc:
                syntax_ok = False
                report_lines.append(f"  [FAIL] {rel} 语法错误: {exc}")
        else:
            report_lines.append(f"  [OK] {rel}")

    if syntax_ok:
        runner = repo_root / "scripts" / "headless_mtf_runner.py"
        if runner.exists():
            rc, out = run_cmd([sys.executable, str(runner), "--exec-tf", "5m", "--htf", "1h", "4h", "1d"], repo_root)
            report_lines.append(f"\n[2] Headless MTF 冒烟测试 (exit={rc})\n{out}")

        if run_backtest:
            bt = repo_root / "scripts" / "backtest_3yr_5m_stop_only.py"
            if bt.exists():
                print("  正在运行三年 5m 回测，请稍候...")
                rc, out = run_cmd([sys.executable, str(bt)], repo_root, timeout_s=240)
                report_lines.append(f"\n[3] 2024-2026 三年 5m 回测输出 (exit={rc})\n{out}")

    outbox.mkdir(parents=True, exist_ok=True)
    report_path = outbox / f"test_report_{ts}.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\n[完成] 测试报告已生成：{report_path}")
    print(f"[备份] 原文件已备份至：{backup_dir}")

    # Archive processed txt
    done_dir = txt_path.parent / "done"
    done_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(txt_path), str(done_dir / f"{ts}_{txt_path.name}"))

    # Optional git commit & push confirmation
    if syntax_ok:
        g_ans = input("是否将本次改动自动 git commit 并 push 到 GitHub？[y/N]: ").strip().lower()
        if g_ans in ("y", "yes"):
            run_cmd(["git", "add", "-A"], repo_root)
            rc1, out1 = run_cmd(["git", "commit", "-m", f"sync: apply {txt_path.name}"], repo_root)
            rc2, out2 = run_cmd(["git", "push"], repo_root)
            print(f"  git commit (exit={rc1}): {out1[:120]}")
            print(f"  git push   (exit={rc2}): {out2[:120]}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="PA_Agent Local .txt Inbox Sync & Auto-Snapshot Helper")
    parser.add_argument("--repo", type=Path, default=ROOT, help="Path to local repository")
    parser.add_argument("--inbox", type=Path, default=DEFAULT_INBOX, help="Folder to watch for .txt bundles")
    parser.add_argument("--outbox", type=Path, default=DEFAULT_OUTBOX, help="Folder for reports & latest code snapshot")
    parser.add_argument("--run-backtest", action="store_true", help="Also run 3-year 5m backtest after applying")
    parser.add_argument("--interval", type=float, default=2.0, help="Polling interval in seconds")
    parser.add_argument("--max-file-kb", type=int, default=300, help="Max single file size (KB) included in snapshot")
    parser.add_argument("--no-snapshot", action="store_true", help="Disable automatic latest-code .txt snapshot")
    parser.add_argument("--snapshot-once", action="store_true", help="Generate latest-code .txt snapshot once and exit")
    parser.add_argument("--dry-parse", type=Path, default=None, help="Dry-run parse a single .txt file and exit")
    args = parser.parse_args()

    repo_root = args.repo.resolve()
    max_bytes = max(16, args.max_file_kb) * 1024

    if args.dry_parse:
        blocks = parse_file_blocks(args.dry_parse.read_text(encoding="utf-8", errors="replace"))
        print(f"[Dry-Parse] Found {len(blocks)} file blocks:")
        for rel, body in blocks:
            print(f"  - {rel} ({len(body.splitlines())} lines)")
        return

    if args.snapshot_once:
        snap_path, count, total_bytes = build_code_snapshot(repo_root, args.outbox, max_bytes)
        print(f"[快照已生成] {snap_path} ({count} 个文件, {total_bytes / 1024:.1f} KB)")
        return

    args.inbox.mkdir(parents=True, exist_ok=True)
    args.outbox.mkdir(parents=True, exist_ok=True)
    print("PA_Agent 本地双向同步助手已启动（Ctrl+C 退出）")
    print(f"  仓库目录: {repo_root}")
    print(f"  收件箱  : {args.inbox}  （把网页端下载的 .txt 方案拖进这里）")
    print(f"  报告/快照箱: {args.outbox} （测试报告与最新代码快照自动生成到这里）")

    last_fp: tuple[tuple[str, int, int], ...] | None = None
    if not args.no_snapshot:
        files = collect_repo_snapshot_files(repo_root, max_bytes)
        snap_path, count, total_bytes = build_code_snapshot(repo_root, args.outbox, max_bytes, files)
        last_fp = snapshot_fingerprint(files)
        print(f"  [初始快照] {snap_path.name} ({count} 个文件, {total_bytes / 1024:.1f} KB)")

    try:
        while True:
            # 1) Check inbox for incoming .txt bundles
            txts = sorted(p for p in args.inbox.glob("*.txt") if p.is_file())
            for p in txts:
                process_txt_file(p, repo_root, args.outbox, args.run_backtest)

            # 2) Auto-refresh latest code snapshot whenever PyCharm saves any file
            if not args.no_snapshot:
                files = collect_repo_snapshot_files(repo_root, max_bytes)
                fp = snapshot_fingerprint(files)
                if fp != last_fp:
                    snap_path, count, total_bytes = build_code_snapshot(repo_root, args.outbox, max_bytes, files)
                    last_fp = fp
                    now_t = dt.datetime.now().strftime("%H:%M:%S")
                    print(f"[{now_t}] [快照已更新] {snap_path.name} ({count} 个文件, {total_bytes / 1024:.1f} KB)")

            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n已停止监听。")


if __name__ == "__main__":
    main()
