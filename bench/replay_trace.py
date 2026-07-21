#!/usr/bin/env python3
"""Harness đo ERS theo đúng công thức chấm (plan_v2_58_to_80.md, Bước 0.2).

Sinh workload đúng theo grading-workload-spec.json (S/P/U/output pinned, token-exact
qua tokenizer thật của model), gửi SSE streaming vào endpoint OpenAI-compatible của
vLLM, đo TTFT/TPOT_mean per-request (client-side wall clock), tính ERS clamp^2 đúng
công thức đề bài (mục 2, ver2_AI Race 2026...md):

    S_request = 0                                   nếu lỗi/timeout/0 token
    S_request = w*s_ttft + (1-w)*s_tpot              nếu thành công
    s_ttft = clamp((C_ttft - TTFT) / (C_ttft - F_ttft), 0, 1) ^ gamma
    s_tpot = clamp((C_tpot - TPOT_mean) / (C_tpot - F_tpot), 0, 1) ^ gamma
    F_ttft=10ms  C_ttft=400ms  F_tpot=1ms  C_tpot=10ms  gamma=2  w=0.5
    ERS = mean(S_request)

Hai giả định KHÔNG có trong grading-workload-spec.json (suy từ trace_grading_public.jsonl
cũ, xem plan §7 mục 7 — CẦN hiệu chỉnh khi biết số thật):
  --conv-arrival-mean-s : nhịp Poisson giữa lúc BẮT ĐẦU mỗi conversation (ước ~4.4s)
  --think-s             : nghỉ giữa các turn trong 1 conversation (trace cũ: think_ms=3000)
Hai giả định này chỉ ảnh hưởng concurrency mô phỏng cục bộ, KHÔNG ảnh hưởng công thức
ERS hay số token mỗi request (những cái đó lấy đúng theo spec).

Cách dùng (trên máy có GPU + vLLM đang chạy):
    python3 replay_trace.py --base-url http://localhost:8000 \
        --tokenizer /model --spec ../../grading-workload-spec.json \
        --repeats 3 --out report.json

Tự kiểm tra công thức tính điểm (không cần mạng/GPU):
    python3 replay_trace.py --selftest
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---- Công thức chấm điểm (đề bài mục 2, xác nhận qua ver2_AI Race 2026...md) ----
F_TTFT, C_TTFT = 10.0, 400.0  # ms
F_TPOT, C_TPOT = 1.0, 10.0    # ms
GAMMA = 2
W = 0.5


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def sub_score(value_ms: float, floor: float, ceil: float) -> float:
    x = _clamp01((ceil - value_ms) / (ceil - floor))
    return x ** GAMMA


def request_score(ttft_ms: float, tpot_mean_ms: float, ok: bool, out_tokens: int) -> float:
    if not ok or out_tokens == 0:
        return 0.0
    return W * sub_score(ttft_ms, F_TTFT, C_TTFT) + (1 - W) * sub_score(tpot_mean_ms, F_TPOT, C_TPOT)


def accuracy_penalty(delta: float) -> float:
    """f(delta) — chỉ dùng khi hậu kiểm GPQA (không ảnh hưởng ERS vòng online)."""
    if delta <= 0.10:
        return 1.0
    if delta < 0.16:
        return 1.0 - (delta - 0.10) / 0.06
    return 0.0


def _selftest() -> None:
    """Đối chiếu với số plan tự tính (§2): TTFT=58ms, TPOT=4ms -> s_ttft=0.769, s_tpot=0.444, ERS~60.7."""
    s_ttft = sub_score(58.0, F_TTFT, C_TTFT)
    s_tpot = sub_score(4.0, F_TPOT, C_TPOT)
    ers = W * s_ttft + (1 - W) * s_tpot
    assert abs(s_ttft - 0.7692) < 1e-3, s_ttft
    assert abs(s_tpot - 0.4444) < 1e-3, s_tpot
    assert abs(ers - 0.6068) < 1e-3, ers
    assert request_score(999, 999, ok=False, out_tokens=5) == 0.0
    assert request_score(58, 4, ok=True, out_tokens=0) == 0.0
    assert accuracy_penalty(0.05) == 1.0
    assert accuracy_penalty(0.20) == 0.0
    assert 0.0 < accuracy_penalty(0.13) < 1.0
    print(f"[selftest] s_ttft(58ms)={s_ttft:.4f} s_tpot(4ms)={s_tpot:.4f} ERS={ers*100:.2f} -- khớp §2 plan (58.35 thực tế đo được). OK")


# ---------------------------------------------------------------------------
# Workload spec + sinh prompt token-exact
# ---------------------------------------------------------------------------

@dataclass
class WorkloadSpec:
    num_conversations: int
    user_turns_per_conversation: int
    shared_system_prefix_tokens: int
    per_conversation_prefix_tokens: int
    new_user_tokens_per_turn: int
    output_tokens_per_turn_pinned: int

    @classmethod
    def from_json(cls, path: str) -> "WorkloadSpec":
        d = json.loads(Path(path).read_text())
        return cls(
            num_conversations=d["num_conversations"],
            user_turns_per_conversation=d["user_turns_per_conversation"],
            shared_system_prefix_tokens=d["shared_system_prefix_tokens"],
            per_conversation_prefix_tokens=d["per_conversation_prefix_tokens"],
            new_user_tokens_per_turn=d["new_user_tokens_per_turn"],
            output_tokens_per_turn_pinned=d["output_tokens_per_turn_pinned"],
        )


def build_token_exact_text(tokenizer, n_tokens: int, rng: random.Random) -> str:
    """Sinh text ~đúng n_tokens theo tokenizer thật. Round-trip decode/encode có thể
    lệch vài token ở biên BPE -> vòng lặp sửa dưới đây hội tụ trong vài bước, dư sai số
    (nếu còn) được hấp thụ bởi headroom max-model-len=16384 (§8.2 mục 1 plan)."""
    special_ids = set(tokenizer.all_special_ids)
    vocab_size = tokenizer.vocab_size
    ids = []
    while len(ids) < n_tokens:
        tid = rng.randrange(vocab_size)
        if tid not in special_ids:
            ids.append(tid)
    text = tokenizer.decode(ids, skip_special_tokens=True)
    for _ in range(10):
        cur_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(cur_ids) == n_tokens:
            break
        if len(cur_ids) > n_tokens:
            cur_ids = cur_ids[:n_tokens]
        else:
            need = n_tokens - len(cur_ids)
            extra = [rng.randrange(vocab_size) for _ in range(need * 2)]
            extra = [t for t in extra if t not in special_ids][:need]
            cur_ids = cur_ids + extra
        text = tokenizer.decode(cur_ids, skip_special_tokens=True)
    return text


def make_workload(spec: WorkloadSpec, tokenizer, seed: int):
    """system prefix: 1 chuỗi dùng chung mọi conversation (bắt buộc để prefix-cache hit).
    per-conv prefix: 1 chuỗi/conversation, cố định qua các turn (mô phỏng "context riêng").
    user turn text: 1 chuỗi mới mỗi turn (nội dung câu hỏi thay đổi)."""
    shared_system_text = build_token_exact_text(tokenizer, spec.shared_system_prefix_tokens, random.Random(seed))
    conversations = []
    for conv_id in range(spec.num_conversations):
        conv_rng = random.Random(seed * 100_003 + conv_id)
        per_conv_prefix = build_token_exact_text(tokenizer, spec.per_conversation_prefix_tokens, conv_rng)
        turns = []
        for turn_idx in range(spec.user_turns_per_conversation):
            turn_rng = random.Random(seed * 1_000_003 + conv_id * 97 + turn_idx)
            turns.append(build_token_exact_text(tokenizer, spec.new_user_tokens_per_turn, turn_rng))
        conversations.append({"conv_id": conv_id, "prefix": per_conv_prefix, "turns": turns})
    return shared_system_text, conversations


def schedule_conv_starts(n: int, mean_interarrival_s: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    t = 0.0
    starts = []
    for _ in range(n):
        t += rng.expovariate(1.0 / mean_interarrival_s)
        starts.append(t)
    return starts


# ---------------------------------------------------------------------------
# Gửi request SSE streaming + đo TTFT/TPOT
# ---------------------------------------------------------------------------

async def send_turn(client, base_url: str, model_name: str, messages: list[dict],
                     max_tokens: int, temperature: float, timeout_s: float) -> dict[str, Any]:
    payload = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "stream": True,
        "temperature": temperature,
    }
    t_send = time.perf_counter()
    ttft = None
    token_times: list[float] = []
    content_parts: list[str] = []
    try:
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, timeout=timeout_s) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                return {"ok": False, "reason": f"http_{resp.status_code}", "detail": body[:300].decode(errors="replace")}
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or [{}]
                delta = choices[0].get("delta", {})
                piece = delta.get("content")
                if piece:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t_send
                    token_times.append(now)
                    content_parts.append(piece)
    except Exception as e:  # noqa: BLE001 - mọi lỗi mạng/timeout đều là request fail = 0 điểm
        return {"ok": False, "reason": f"transport_{type(e).__name__}", "detail": str(e)[:300]}

    out_tokens = len(token_times)
    if out_tokens == 0:
        return {"ok": False, "reason": "zero_tokens"}
    tpot_mean_ms = ((token_times[-1] - token_times[0]) / (out_tokens - 1) * 1000.0) if out_tokens > 1 else 0.0
    return {
        "ok": True,
        "ttft_ms": ttft * 1000.0,
        "tpot_mean_ms": tpot_mean_ms,
        "out_tokens": out_tokens,
        "text": "".join(content_parts),
    }


async def run_conversation(client, args, spec: WorkloadSpec, shared_system_text: str,
                            conv: dict, start_delay_s: float, results: list[dict]) -> None:
    await asyncio.sleep(start_delay_s)
    messages = [{"role": "system", "content": shared_system_text}]
    for turn_idx in range(spec.user_turns_per_conversation):
        user_content = conv["prefix"] + "\n\n" + conv["turns"][0] if turn_idx == 0 else conv["turns"][turn_idx]
        messages.append({"role": "user", "content": user_content})
        res = await send_turn(client, args.base_url, args.model_name, messages,
                               spec.output_tokens_per_turn_pinned, args.temperature, args.timeout_s)
        res["conv_id"] = conv["conv_id"]
        res["turn_idx"] = turn_idx
        results.append(res)
        # Turn fail vẫn tiếp tục hội thoại (giữ shape) — nhưng context từ đây lệch so với
        # grader thật (không biết output thật của model để đưa vào history). Chỉ ảnh hưởng
        # phân tích turn-2..6 SAU 1 lần fail trong cùng conversation; không ảnh hưởng ERS
        # (mỗi request tính điểm độc lập theo formula).
        messages.append({"role": "assistant", "content": res.get("text", "")})
        if turn_idx < spec.user_turns_per_conversation - 1:
            await asyncio.sleep(args.think_s)


def percentile(values: list[float], p: float):
    if not values:
        return None
    s = sorted(values)
    k = max(0, min(len(s) - 1, round(p / 100 * (len(s) - 1))))
    return s[k]


def summarize(results: list[dict]) -> dict:
    n = len(results)
    scores = []
    ttfts_all, ttfts_turn1, ttfts_rest, tpots = [], [], [], []
    fail_reasons: Counter[str] = Counter()
    for r in results:
        ok = r["ok"]
        ttft = r.get("ttft_ms", 0.0)
        tpot = r.get("tpot_mean_ms", 0.0)
        out_tokens = r.get("out_tokens", 0)
        scores.append(request_score(ttft, tpot, ok, out_tokens))
        if ok:
            ttfts_all.append(ttft)
            tpots.append(tpot)
            (ttfts_turn1 if r["turn_idx"] == 0 else ttfts_rest).append(ttft)
        else:
            fail_reasons[r.get("reason", "unknown")] += 1
    ers = sum(scores) / n if n else 0.0
    return {
        "total_count": n,
        "failed_count": n - len(ttfts_all),
        "fail_reasons": dict(fail_reasons),
        "ers": round(ers, 4),
        "score_x100_no_accuracy_gate": round(100 * ers, 2),
        "ttft_p50_ms": percentile(ttfts_all, 50),
        "ttft_p95_ms": percentile(ttfts_all, 95),
        "ttft_turn1_p50_ms": percentile(ttfts_turn1, 50),
        "ttft_turn1_p95_ms": percentile(ttfts_turn1, 95),
        "ttft_turn2_6_p50_ms": percentile(ttfts_rest, 50),
        "ttft_turn2_6_p95_ms": percentile(ttfts_rest, 95),
        "tpot_mean_p50_ms": percentile(tpots, 50),
        "tpot_mean_avg_ms": round(statistics.mean(tpots), 3) if tpots else None,
    }


def print_report(report: dict, label: str = "") -> None:
    print(f"--- Report {label} ---")
    for k, v in report.items():
        print(f"  {k}: {v}")


async def run_once(args, spec: WorkloadSpec, tokenizer) -> dict:
    import httpx  # lazy import: máy dev không cần cài để chạy --selftest

    shared_system_text, conversations = make_workload(spec, tokenizer, args.seed)
    starts = schedule_conv_starts(spec.num_conversations, args.conv_arrival_mean_s, args.seed)
    results: list[dict] = []
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=64)
    async with httpx.AsyncClient(limits=limits) as client:
        tasks = [
            run_conversation(client, args, spec, shared_system_text, conv, start, results)
            for conv, start in zip(conversations, starts)
        ]
        await asyncio.gather(*tasks)
    return summarize(results)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true", help="Chỉ kiểm tra công thức tính điểm, không cần mạng/GPU")
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--model-name", default="LFM2.5-1.2B-Instruct")
    p.add_argument("--tokenizer", default="/model",
                    help="Path/HF-id tokenizer để sinh prompt token-exact. Trong container chấm mount ở /model; "
                         "local dev có thể trỏ LiquidAI/LFM2.5-1.2B-Instruct (cần mạng lần đầu để tải)")
    default_spec = Path(__file__).resolve().parents[2] / "grading-workload-spec.json"
    p.add_argument("--spec", default=str(default_spec))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--conv-arrival-mean-s", type=float, default=4.4,
                    help="ASSUMPTION (không có trong spec) — ước từ trace cũ ~303s/70conv, xem plan §7 mục 7")
    p.add_argument("--think-s", type=float, default=3.0,
                    help="ASSUMPTION (không có trong spec) — trace cũ think_ms=3000")
    p.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy, cần cho correctness-gate Bước 2")
    p.add_argument("--timeout-s", type=float, default=30.0)
    p.add_argument("--repeats", type=int, default=3, help="Plan yêu cầu >=3 lần lấy trung vị")
    p.add_argument("--out", default=None, help="Ghi báo cáo JSON (list các lần lặp + median)")
    args = p.parse_args()

    if args.selftest:
        _selftest()
        return

    from transformers import AutoTokenizer  # lazy import
    spec = WorkloadSpec.from_json(args.spec)
    print(f"[harness] spec: {spec}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    reports = []
    for i in range(args.repeats):
        print(f"[harness] === run {i + 1}/{args.repeats} ===")
        report = asyncio.run(run_once(args, spec, tokenizer))
        print_report(report, label=f"run {i + 1}")
        reports.append(report)

    median_report = {
        k: statistics.median(r[k] for r in reports if r[k] is not None)
        if all(isinstance(r[k], (int, float)) or r[k] is None for r in reports) and k not in ("fail_reasons",)
        else reports[-1][k]
        for k in reports[0]
    }
    print_report(median_report, label=f"MEDIAN of {args.repeats}")

    if args.out:
        Path(args.out).write_text(json.dumps({"runs": reports, "median": median_report}, indent=2, ensure_ascii=False))
        print(f"[harness] wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
