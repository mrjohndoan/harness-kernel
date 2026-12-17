"""Shared Microkernel (HarnessKernel) for Heterogeneous Coding Agent Loops."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

# Reuse pure SWE-bench repo mirrors, venv, and official grader from workspace root
P2_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = P2_ROOT.parent
sys.path.insert(0, str(WORKSPACE_ROOT / "scripts"))
from swe_env import REPO_LOCAL, VENV_PY, grade_diff  # noqa: E402

EMPTY_CWD = Path(tempfile.gettempdir()) / "agy_kernel_empty_cwd"


@dataclass
class LedgerEntry:
    step: int
    loop_name: str
    model: str
    capability: str
    thought: str
    action: str
    args: dict
    observation: str
    target: str
    ok: bool
    summary_line: str
    syscall_ms: float
    payload_chars: int = 0
    raw_in_tokens: int = 0
    out_tokens: int = 0
    think_tokens: int = 0
    llm_s: float = 0.0
    agy_num_turns: int = 1
    checkpoint_id: str | None = None


class HarnessKernel:
    """Loop-agnostic, model-agnostic transactional kernel for agentic software factories."""

    def __init__(self, task: dict, max_steps: int = 15, mask_k: int = 3) -> None:
        self.task = task
        self.repo = task["repo"]
        self.max_steps = max_steps
        self.mask_k = mask_k
        self.capability = "read_write"

        self._tmp_dir: Path | None = None
        self.wt_dir: Path | None = None
        self._cp_index: Path | None = None

        self.ledger: list[LedgerEntry] = []
        self.artifacts: dict[str, str] = {}
        self.negative_memory: list[dict] = []
        self.checkpoints: dict[str, dict] = {}
        self._cp_seq = 0
        self.capability_denials = 0
        self.path_escape_denials = 0
        self.rollbacks_executed = 0
        self.forced_rollbacks = 0
        self.parse_errors = 0
        self.protocol_violations = 0

    def __enter__(self) -> "HarnessKernel":
        repo_dir = REPO_LOCAL[self.repo]
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="hk_"))
        self.wt_dir = self._tmp_dir / "repo"
        self._cp_index = self._tmp_dir / "cp.index"
        subprocess.run(
            ["git", "-C", str(repo_dir), "worktree", "add", "--detach", str(self.wt_dir), self.task["base_commit"]],
            check=True,
            capture_output=True,
            text=True,
        )
        self.checkpoint("base")
        return self

    def __exit__(self, *exc) -> None:
        if self.wt_dir is not None:
            repo_dir = REPO_LOCAL[self.repo]
            subprocess.run(
                ["git", "-C", str(repo_dir), "worktree", "remove", "--force", str(self.wt_dir)],
                capture_output=True,
                text=True,
            )
        if self._tmp_dir is not None:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    @property
    def steps_used(self) -> int:
        return len(self.ledger)

    @property
    def steps_remaining(self) -> int:
        return max(0, self.max_steps - len(self.ledger))

    def set_capability(self, cap: str) -> None:
        assert cap in {"read_only", "read_write"}, f"invalid capability: {cap}"
        self.capability = cap

    def put_artifact(self, key: str, value: str) -> None:
        self.artifacts[key] = value.strip()

    def record_dead_end(self, cp_id: str, failed_diff: str, error_sig: str) -> None:
        """Persist a failed edit + error signature into Kernel Negative Memory (M-)."""
        self.negative_memory.append({
            "attempt": len(self.negative_memory) + 1,
            "reverted_to": cp_id,
            "diff_excerpt": failed_diff.strip()[:550],
            "error_sig": error_sig.strip()[:220],
        })

    def format_negative_memory(self) -> str:
        if not self.negative_memory:
            return ""
        lines = ["=== KERNEL NEGATIVE MEMORY (M-): REVERTED DEAD-END HYPOTHESES ==="]
        for m in self.negative_memory[-4:]:
            lines.append(
                f"Attempt #{m['attempt']} (reverted to {m['reverted_to']}) FAILED with: {m['error_sig']}\n"
                f"Reverted diff excerpt:\n{m['diff_excerpt']}"
            )
        lines.append("CONSTRAINT: Do NOT repeat a reverted hypothesis; propose a distinct root-cause fix.")
        return "\n".join(lines) + "\n"

    def _truncate(self, text: str, head: int = 3000, tail: int = 4000) -> str:
        if len(text) <= head + tail + 100:
            return text
        return f"{text[:head]}\n... [{len(text) - head - tail} chars truncated] ...\n{text[-tail:]}"

    def _safe_path(self, rel: str) -> Path | None:
        assert self.wt_dir is not None
        if not rel or rel.startswith("/") or "\x00" in rel:
            self.path_escape_denials += 1
            return None
        p = (self.wt_dir / rel).resolve()
        try:
            p.relative_to(self.wt_dir.resolve())
        except ValueError:
            self.path_escape_denials += 1
            return None
        return p

    # --- Transactional Workspace Primitives (Git Tree Snapshots) ---

    def checkpoint(self, label: str = "auto") -> tuple[str, float]:
        """Atomically snapshot the entire worktree into a Git tree object (~3-8 ms)."""
        assert self.wt_dir is not None and self._cp_index is not None
        t0 = time.perf_counter()
        env = os.environ.copy()
        env["GIT_INDEX_FILE"] = str(self._cp_index)
        subprocess.run(["git", "-C", str(self.wt_dir), "read-tree", "HEAD"], env=env, check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.wt_dir), "add", "-A"], env=env, check=True, capture_output=True)
        tree = subprocess.run(
            ["git", "-C", str(self.wt_dir), "write-tree"], env=env, check=True, capture_output=True, text=True
        ).stdout.strip()
        ms = (time.perf_counter() - t0) * 1000.0
        cp_id = f"cp_{self._cp_seq}"
        self._cp_seq += 1
        self.checkpoints[cp_id] = {"tree": tree, "label": label, "step": self.steps_used, "ms": round(ms, 2)}
        return cp_id, ms

    def rollback(self, cp_id: str) -> tuple[bool, str, float]:
        """Atomically restore the worktree to a prior checkpoint while keeping HEAD clean."""
        assert self.wt_dir is not None
        t0 = time.perf_counter()
        if self.capability != "read_write":
            self.capability_denials += 1
            return False, "PERMISSION_DENIED: rollback requires read_write capability.", (time.perf_counter() - t0) * 1000.0
        meta = self.checkpoints.get(cp_id)
        if meta is None:
            return False, f"ERROR: unknown checkpoint_id {cp_id!r}. Available: {list(self.checkpoints)}", (time.perf_counter() - t0) * 1000.0
        subprocess.run(["git", "-C", str(self.wt_dir), "read-tree", "--reset", "-u", meta["tree"]], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.wt_dir), "clean", "-fd"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.wt_dir), "reset", "HEAD"], check=True, capture_output=True)
        self.rollbacks_executed += 1
        ms = (time.perf_counter() - t0) * 1000.0
        return True, f"OK: rolled back workspace to {cp_id} ({meta['label']}, step {meta['step']}).", ms

    # --- Canonical Typed Syscall ABI ---

    def syscall(self, act: dict) -> tuple[str, str, bool, str, float, str | None]:
        """Execute a typed kernel syscall under capability & path-jail enforcement."""
        assert self.wt_dir is not None
        t0 = time.perf_counter()
        action = str(act.get("action") or "").strip()

        if action == "search":
            query = str(act.get("query") or "").strip()
            subpath = str(act.get("path") or "").strip()
            if not query:
                return "ERROR: missing 'query'.", "", False, "search('') -> err", (time.perf_counter() - t0) * 1000.0, None
            cmd = ["git", "-C", str(self.wt_dir), "grep", "-n", "-I", "-F", "--", query]
            if subpath:
                if self._safe_path(subpath) is None:
                    return "PERMISSION_DENIED: path escapes workspace root.", subpath, False, f"search({query!r}) -> denied", (time.perf_counter() - t0) * 1000.0, None
                cmd.append(subpath)
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            ms = (time.perf_counter() - t0) * 1000.0
            lines = p.stdout.splitlines()
            if not lines:
                return f"No matches for {query!r}.", query, True, f"search({query!r}) -> 0 matches", ms, None
            shown = "\n".join(lines[:70]) + (f"\n... [{len(lines)-70} more omitted]" if len(lines) > 70 else "")
            return self._truncate(shown, 3500, 2500), query, True, f"search({query!r}) -> {len(lines)} matches", ms, None

        if action == "read_file":
            rel = str(act.get("path") or "").strip()
            p = self._safe_path(rel)
            if p is None:
                return "PERMISSION_DENIED: path escapes workspace root.", rel, False, f"read_file({rel}) -> denied", (time.perf_counter() - t0) * 1000.0, None
            if not p.is_file():
                return f"ERROR: file not found: {rel}", rel, False, f"read_file({rel}) -> missing", (time.perf_counter() - t0) * 1000.0, None
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            total = len(lines)
            start = max(1, int(act.get("start_line") or 1))
            end = min(total, max(start, min(int(act.get("end_line") or min(total, start + 179)), start + 249)))
            body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
            ms = (time.perf_counter() - t0) * 1000.0
            return f"File: {rel} (lines {start}-{end} of {total})\n{self._truncate(body, 6000, 4000)}", rel, True, f"read_file({rel}:{start}-{end}/{total})", ms, None

        if action == "edit_file":
            rel = str(act.get("path") or "").strip()
            if self.capability != "read_write":
                self.capability_denials += 1
                return "PERMISSION_DENIED: edit_file blocked in read_only phase.", rel, False, f"edit_file({rel}) -> denied", (time.perf_counter() - t0) * 1000.0, None
            p = self._safe_path(rel)
            if p is None:
                return "PERMISSION_DENIED: path escapes workspace root.", rel, False, f"edit_file({rel}) -> path_denied", (time.perf_counter() - t0) * 1000.0, None
            if not p.is_file():
                return f"ERROR: file not found: {rel}", rel, False, f"edit_file({rel}) -> missing", (time.perf_counter() - t0) * 1000.0, None
            old_text = act.get("old_text") or ""
            new_text = act.get("new_text") if act.get("new_text") is not None else ""
            if not old_text:
                return "ERROR: 'old_text' must be non-empty.", rel, False, f"edit_file({rel}) -> empty", (time.perf_counter() - t0) * 1000.0, None
            content = p.read_text(encoding="utf-8")
            cnt = content.count(old_text)
            if cnt != 1:
                msg = f"ERROR: 'old_text' matched {cnt} places in {rel}."
                return msg, rel, False, f"edit_file({rel}) -> match={cnt}", (time.perf_counter() - t0) * 1000.0, None
            cp_id, _ = self.checkpoint(f"pre_edit:{rel}")
            p.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
            ms = (time.perf_counter() - t0) * 1000.0
            return f"OK: updated {rel} (pre-edit snapshot={cp_id}).", rel, True, f"edit_file({rel}) -> ok ({cp_id})", ms, cp_id

        if action == "run_cmd":
            cmd = str(act.get("command") or "").strip()
            if not cmd:
                return "ERROR: empty command.", "", False, "run_cmd('') -> err", (time.perf_counter() - t0) * 1000.0, None
            env = os.environ.copy()
            env["PATH"] = f"{VENV_PY.parent}:{env.get('PATH', '')}"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONPATH"] = str(self.wt_dir / "src") if self.repo == "pytest-dev/pytest" else str(self.wt_dir)
            try:
                proc = subprocess.run(cmd, shell=True, cwd=str(self.wt_dir), env=env, capture_output=True, text=True, timeout=45)
                ms = (time.perf_counter() - t0) * 1000.0
                out = (proc.stdout + "\n" + proc.stderr).strip()
                last = next((ln.strip() for ln in reversed(out.splitlines()) if ln.strip()), "")[:100]
                return f"exit_code={proc.returncode}\n{self._truncate(out, 2500, 4500)}", cmd[:70], proc.returncode == 0, f"run_cmd -> exit={proc.returncode}; {last}", ms, None
            except subprocess.TimeoutExpired:
                return "ERROR: command timed out after 45s.", cmd[:70], False, "run_cmd -> timeout", (time.perf_counter() - t0) * 1000.0, None

        if action == "rollback":
            cp_id = str(act.get("checkpoint_id") or "cp_0").strip()
            ok, msg, ms = self.rollback(cp_id)
            return msg, cp_id, ok, f"rollback({cp_id}) -> {'ok' if ok else 'err'}", ms, cp_id if ok else None

        return f"ERROR: unknown syscall {action!r}.", "", False, f"unknown({action!r})", (time.perf_counter() - t0) * 1000.0, None

    # --- Shared Context Projection & Stateless Policy Dispatch ---

    def project_history(self, start_idx: int = 0, strip_thoughts_before: int = 0) -> str:
        """Render shared ledger from start_idx with Fixed-ObsMask(k) + optional upstream thought stripping."""
        view = self.ledger[start_idx:]
        if not view:
            return "(Fresh working memory; consult [EPISTEMIC_PACKET] or shared artifacts above.)" if start_idx > 0 else "(No prior turns yet.)"
        n = len(view)
        cutoff = n - self.mask_k
        # Hybrid handoff: keep up to 3 verbatim Stage A code/test observations while Stage B warms up (< mask_k steps)
        ev_idxs: set[int] = set()
        if start_idx == 0 and strip_thoughts_before > 0:
            stage_b_steps = sum(1 for e in view if e.step > strip_thoughts_before)
            if stage_b_steps < self.mask_k:
                cands = [i for i, e in enumerate(view) if e.step <= strip_thoughts_before and (e.action == "run_cmd" or (e.action == "read_file" and e.ok))]
                ev_idxs = set(cands[-3:])
        blocks = []
        for idx, e in enumerate(view):
            if start_idx == 0 and e.step <= strip_thoughts_before:
                obs = e.observation if idx in ev_idxs else f"[Masked: {e.summary_line}]"
                blocks.append(f"[Step {e.step} | {e.loop_name}] Action: {e.action}({e.target})\nObservation:\n{obs}")
            else:
                obs = f"[Masked: {e.summary_line}]" if idx < cutoff else e.observation
                blocks.append(f"[Step {e.step} | {e.loop_name}]\nThought: {e.thought}\nAction: {e.action}({e.target})\nObservation:\n{obs}")
        return "\n\n".join(blocks)

    def invoke_policy(self, prompt: str, model: str, timeout: int = 180) -> tuple[dict | None, dict]:
        """Stateless single-turn model call enforcing num_turns == 1."""
        EMPTY_CWD.mkdir(parents=True, exist_ok=True)
        cmd = ["agy", "-p", prompt, "--model", model, "--output-format", "json", "--disable-slash-commands"]
        t0 = time.perf_counter()
        p = subprocess.run(cmd, cwd=str(EMPTY_CWD), capture_output=True, text=True, timeout=timeout)
        wall = time.perf_counter() - t0
        if p.returncode != 0:
            raise RuntimeError(f"agy exited {p.returncode}: {(p.stderr or p.stdout)[-300:]}")
        raw = p.stdout.strip()
        data = None
        for line in reversed(raw.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    data = json.loads(line)
                    break
                except json.JSONDecodeError:
                    pass
        if data is None:
            data = json.loads(raw)
        num_turns = int(data.get("num_turns") or 1)
        if num_turns != 1:
            self.protocol_violations += 1
        usage = data.get("usage") or {}
        meta = {
            "payload_chars": len(prompt),
            "raw_in_tokens": int(usage.get("input_tokens") or 0),
            "out_tokens": int(usage.get("output_tokens") or 0),
            "think_tokens": int(usage.get("thinking_tokens") or 0),
            "llm_s": float(data.get("duration_seconds") or wall),
            "agy_num_turns": num_turns,
        }
        act = self._parse_json(data.get("response") or "")
        if act is None:
            self.parse_errors += 1
        return act, meta

    @staticmethod
    def _parse_json(text: str) -> dict | None:
        s = text.strip()
        if s.startswith("```"):
            s = re.sub(r"^```[a-zA-Z]*\n?", "", s)
            s = re.sub(r"\n?```$", "", s).strip()
        try:
            obj = json.loads(s)
            return obj if isinstance(obj, dict) and "action" in obj else None
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", s, re.S)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    return obj if isinstance(obj, dict) and "action" in obj else None
                except json.JSONDecodeError:
                    return None
        return None

    def current_diff(self) -> str:
        assert self.wt_dir is not None
        return subprocess.run(["git", "-C", str(self.wt_dir), "diff"], capture_output=True, text=True).stdout

    def summarize_episode(self, loop_family: str, models_used: list[str], submitted: bool) -> dict:
        diff = self.current_diff()
        resolved, grade_out = grade_diff(self.task, diff, timeout=60) if diff.strip() else (False, "EMPTY_PATCH")
        by_model: dict[str, dict] = {}
        for e in self.ledger:
            bm = by_model.setdefault(e.model, {"steps": 0, "payload_chars": 0, "raw_in_tokens": 0, "out_tokens": 0, "llm_s": 0.0})
            bm["steps"] += 1
            bm["payload_chars"] += e.payload_chars
            bm["raw_in_tokens"] += e.raw_in_tokens
            bm["out_tokens"] += e.out_tokens
            bm["llm_s"] = round(bm["llm_s"] + e.llm_s, 2)
        total_payload_chars = sum(e.payload_chars for e in self.ledger)
        total_syscall_ms = sum(e.syscall_ms for e in self.ledger)
        total_llm_s = sum(e.llm_s for e in self.ledger)
        return {
            "task_id": self.task["instance_id"],
            "repo": self.repo,
            "difficulty": self.task["difficulty"],
            "loop_family": loop_family,
            "models": models_used,
            "max_steps": self.max_steps,
            "resolved": resolved,
            "submitted": submitted,
            "num_steps": len(self.ledger),
            "est_payload_tokens": round(total_payload_chars / 4.0, 1),
            "total_raw_input_tokens": sum(e.raw_in_tokens for e in self.ledger),
            "total_output_tokens": sum(e.out_tokens for e in self.ledger),
            "total_thinking_tokens": sum(e.think_tokens for e in self.ledger),
            "total_llm_s": round(total_llm_s, 2),
            "total_syscall_ms": round(total_syscall_ms, 2),
            "kernel_overhead_pct": round(100.0 * (total_syscall_ms / 1000.0) / max(0.001, total_llm_s + total_syscall_ms / 1000.0), 3),
            "checkpoints_created": len(self.checkpoints),
            "rollbacks_executed": self.rollbacks_executed,
            "forced_rollbacks": self.forced_rollbacks,
            "negative_memory_entries": len(self.negative_memory),
            "capability_denials": self.capability_denials,
            "path_escape_denials": self.path_escape_denials,
            "protocol_violations": self.protocol_violations,
            "parse_errors": self.parse_errors,
            "artifacts_keys": sorted(self.artifacts),
            "by_model": by_model,
            "patch_chars": len(diff),
            "patch": diff,
            "grade_excerpt": grade_out[-300:],
            "turns": [
                {
                    "step": e.step, "loop": e.loop_name, "model": e.model, "cap": e.capability,
                    "action": e.action, "target": e.target, "ok": e.ok,
                    "syscall_ms": round(e.syscall_ms, 2), "llm_s": round(e.llm_s, 2),
                    "payload_chars": e.payload_chars, "cp": e.checkpoint_id,
                }
                for e in self.ledger
            ],
        }
