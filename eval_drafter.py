#!/usr/bin/env python3
"""DS4.1 block-drafter evaluation harness.

Compares a learned drafter against the DSpark baseline by reusing the
probe pattern of thinking-budget/tf-accept.py and tf-throughput.py:

  1. warm-up request (excluded from measurement),
  2. snapshot the /metrics counters BEFORE a fixed held-out workload,
  3. run the workload, snapshot AFTER,
  4. report ACCEPT (drafted/accepted delta -> rate) and THROUGHPUT
     (aggregate tok/s from usage.completion_tokens), in the exact
     line formats of tf-accept.py / tf-throughput.py so results are
     directly comparable with the published DSpark numbers
     (73% at width 5/8; x1 53.7 / x4 113.3 / x8 140.3 tok/s).

Stdlib only. No live endpoint is contacted by --help or --dry-run.
"""
import argparse, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

METRICS_URL = os.environ.get("TF_METRICS", "http://192.168.5.223:8888/metrics")
URL = os.environ.get("TF_URL", "http://192.168.5.223:8888/v1/chat/completions")
MODEL = os.environ.get("TF_MODEL", "DeepSeek-V4.1-Flash-1214")
KEY = os.environ.get("FLEET_LLM_KEY", "")
# Same counter names as tf-accept.py; overridable for a differently-named drafter.
DRAFTED_METRIC = os.environ.get("DRAFTER_DRAFTED_METRIC", "tensorfold:mtp_drafted_total")
ACCEPTED_METRIC = os.environ.get("DRAFTER_ACCEPTED_METRIC", "tensorfold:mtp_accepted_total")

# Fixed held-out workload: the tf-* PROSE prompt plus held-out variants.
# Identical across drafter and baseline runs; never tuned on, never
# included in drafter training data (see eval-harness.md).
HELD_OUT_PROMPTS = [
    "Write a detailed essay about the history of lighthouse keeping, from ancient Roman "
    "beacons to modern automated stations, with concrete examples.",
    "Explain how a lighthouse lens focuses light, from Fresnel prisms to modern LED arrays, "
    "with concrete examples.",
    "Write a short history of seafaring navigation aids, from signal fires to GPS, "
    "with concrete examples.",
    "Describe the daily routine of a lighthouse keeper in 1900, with concrete examples.",
]


def metrics():
    with urllib.request.urlopen(METRICS_URL, timeout=10) as r:
        out = {}
        for line in r.read().decode().splitlines():
            if line.startswith("tensorfold:mtp_") or line.startswith(DRAFTED_METRIC) or line.startswith(ACCEPTED_METRIC):
                if " " in line:
                    k, v = line.rsplit(" ", 1)
                    try:
                        out[k] = float(v)
                    except ValueError:
                        pass
        return out


def call(messages, effort="low", max_tokens=512):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens}
    if effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def load_prompts(path):
    if not path:
        return HELD_OUT_PROMPTS
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("prompts", data.get("held_out", []))
    prompts = [p["content"] if isinstance(p, dict) else str(p) for p in data]
    if not prompts:
        raise SystemExit(f"no prompts in {path}")
    return prompts


def run_workload(prompts, concurrency, reps, max_tokens, effort):
    """Run `reps` rounds over `prompts` at `concurrency`. Returns (tokens, elapsed)."""
    jobs = [prompts[i % len(prompts)] for i in range(concurrency * reps)]
    t = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        results = list(ex.map(lambda p: call([{"role": "user", "content": p}],
                                             effort=effort, max_tokens=max_tokens), jobs))
    return (sum(r.get("usage", {}).get("completion_tokens", 0) for r in results),
            time.time() - t)


def accept_run(prompts, concurrency, reps, max_tokens, effort):
    before = metrics()
    tokens, elapsed = run_workload(prompts, concurrency, reps, max_tokens, effort)
    after = metrics()
    drafted = after.get(DRAFTED_METRIC, 0) - before.get(DRAFTED_METRIC, 0)
    accepted = after.get(ACCEPTED_METRIC, 0) - before.get(ACCEPTED_METRIC, 0)
    rate = accepted / drafted * 100 if drafted else 0.0
    print(f"ACCEPT: drafted={drafted:.0f} accepted={accepted:.0f} rate={rate:.1f}% "
          f"agg={tokens/elapsed:.1f} tok/s completion_tokens={tokens} elapsed={elapsed:.1f}s", flush=True)
    return {"drafted": drafted, "accepted": accepted, "rate_pct": rate,
            "agg_tok_s": tokens / elapsed if elapsed else 0.0, "tokens": tokens,
            "elapsed_s": elapsed, "concurrency": concurrency}


def throughput_run(prompts, n, max_tokens, effort):
    # One rep per stream (as tf-throughput.py), cycling the held-out set.
    tokens, elapsed = run_workload(prompts, n, 1, max_tokens, effort)
    agg = tokens / elapsed if elapsed else 0.0
    print(f"THROUGHPUT x{n}: aggregate={agg:.1f} tok/s per-stream={agg/n:.1f} tok/s "
          f"(completion_tokens, max_tokens={max_tokens}, {effort or 'default'})", flush=True)
    return {"n": n, "aggregate_tok_s": agg, "per_stream_tok_s": agg / n,
            "tokens": tokens, "elapsed_s": elapsed}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["accept", "throughput", "all"], default="all",
                    help="accept: ACCEPT delta only; throughput: x1/x4/x8; all: both (default)")
    ap.add_argument("--prompts", help="JSON file with held-out prompts (default: built-in HELD_OUT_PROMPTS)")
    ap.add_argument("--concurrency", type=int, default=4, help="accept-run concurrency (default 4, as tf-accept.py)")
    ap.add_argument("--reps", type=int, default=1, help="accept-run rounds over the prompt set (default 1)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--width", type=int, help="drafter block width (label only; recorded in --output JSON)")
    ap.add_argument("--output", help="optional JSON file to record all measured runs")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the planned run and exit without contacting any endpoint")
    args = ap.parse_args(argv)

    prompts = load_prompts(args.prompts)
    if args.dry_run:
        print(f"DRY_RUN: mode={args.mode} prompts={len(prompts)} concurrency={args.concurrency} "
              f"reps={args.reps} max_tokens={args.max_tokens} effort={args.effort} "
              f"width={args.width} drafted_metric={DRAFTED_METRIC} accepted_metric={ACCEPTED_METRIC} "
              f"url={URL} metrics={METRICS_URL} model={MODEL}")
        return 0

    call([{"role": "user", "content": "Say hi."}], effort=args.effort, max_tokens=8)  # warm
    results = {}
    if args.mode in ("accept", "all"):
        results["accept"] = accept_run(prompts, args.concurrency, args.reps,
                                       args.max_tokens, args.effort)
    if args.mode in ("throughput", "all"):
        for n in (1, 4, 8):
            results[f"throughput_x{n}"] = throughput_run(prompts, n, args.max_tokens, args.effort)
    if args.mode == "all":
        print("EVAL_DONE", flush=True)
    if args.output:
        with open(args.output, "w") as f:
            json.dump({"width": args.width, "model": MODEL, "prompts": prompts,
                       "concurrency": args.concurrency, "reps": args.reps,
                       "max_tokens": args.max_tokens, "effort": args.effort,
                       "drafted_metric": DRAFTED_METRIC,
                       "accepted_metric": ACCEPTED_METRIC, "results": results}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
