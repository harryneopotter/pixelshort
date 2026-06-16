import argparse
import os
import sys
import time
import yaml

from pipeline.scanner  import scan
from pipeline.encoder  import encode_image
from pipeline.prompt   import get_prompt
from pipeline.parser   import parse_response
from pipeline.db       import init_db, write_run, write_results, finish_run
from pipeline.clients  import get_client

VALID_RUNTIMES  = ("ollama", "vllm", "llamacpp")
VALID_RESIZE_PX = (256, 512, 768, 1024)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PixelSort Benchmark")
    p.add_argument("--images",      required=True,              help="Image directory")
    p.add_argument("--runtime",     default="ollama",           choices=VALID_RUNTIMES)
    p.add_argument("--model",       default="gemma4:12b",       help="Model identifier")
    p.add_argument("--batch-size",  type=int,   default=4,      dest="batch_size")
    p.add_argument("--resize-px",   type=int,   default=512,    dest="resize_px")
    p.add_argument("--prompt-ver",  default="v1",               dest="prompt_ver")
    p.add_argument("--max-images",  type=int,   default=None,   dest="max_images")
    p.add_argument("--base-url",    default=None,               dest="base_url")
    p.add_argument("--db",          default="results.db")
    p.add_argument("--notes",       default="")
    p.add_argument("--config",      default=None,               help="YAML config file")
    p.add_argument("--profile",     default=None,               help="Profile name in YAML config")
    p.add_argument("--verbose",     action="store_true",        help="Print subdirectory scan summary")
    return p


def load_config(config_path: str, profile: str) -> dict:
    with open(config_path) as f:
        data = yaml.safe_load(f)
    if profile not in data:
        raise ValueError(f"Profile {profile!r} not found in {config_path}. Available: {list(data)}")
    return data[profile]


def resolve_params(argv=None) -> dict:
    parser = build_parser()
    args = parser.parse_args(argv)
    params = vars(args)

    if params["config"]:
        if not params["profile"]:
            parser.error("--profile required when --config is used")
        yaml_params = load_config(params["config"], params["profile"])
        for k, v in yaml_params.items():
            cli_key = k.replace("-", "_")
            if cli_key in params and params[cli_key] == parser.get_default(cli_key):
                params[cli_key] = v

    if params["batch_size"] < 1:
        parser.error("--batch-size must be >= 1")
    if params["resize_px"] not in VALID_RESIZE_PX:
        parser.error(f"--resize-px must be one of {VALID_RESIZE_PX}")

    return params


def main():
    params = resolve_params()

    if not os.path.isdir(params["images"]):
        print(f"ERROR: --images path does not exist or is not a directory: {params['images']}")
        sys.exit(1)

    client = get_client(params["runtime"], params["model"], params["base_url"])
    print(f"Pinging {params['runtime']} at {params.get('base_url') or 'default URL'}...")
    try:
        client.ping()
    except Exception as e:
        print(f"ERROR: Cannot reach {params['runtime']} server: {e}")
        sys.exit(1)
    print("Runtime OK.")

    print(f"Scanning {params['images']}...")
    images = scan(params["images"], params["max_images"], verbose=params.get("verbose", False))
    if not images:
        print("ERROR: No images found.")
        sys.exit(1)
    print(f"Found {len(images)} images.")

    conn = init_db(params["db"])
    run_id = write_run(conn, params)
    print(f"Run ID: {run_id}")

    batch_size    = params["batch_size"]
    resize_px     = params["resize_px"]
    prompt_ver    = params["prompt_ver"]
    total         = len(images)
    success_count = 0
    fail_count    = 0
    all_latencies = []

    batches = [images[i:i + batch_size] for i in range(0, total, batch_size)]

    print(f"\nStarting benchmark: {len(batches)} batches × {batch_size} images")
    print(f"Model: {params['model']}  Runtime: {params['runtime']}  Prompt: {prompt_ver}\n")

    # Track timing breakdown
    timing_encode = []
    timing_infer = []
    timing_parse = []

    for batch_idx, batch in enumerate(batches):
        paths  = [p for p, _ in batch]
        hashes = [h for _, h in batch]

        # ENCODE: Resize, JPEG, base64
        t_encode = time.perf_counter()
        try:
            b64_images = [encode_image(p, resize_px) for p in paths]
        except Exception as e:
            print(f"  [batch {batch_idx}] Encode error: {e} — skipping")
            fail_count += len(batch)
            continue
        timing_encode.append(int((time.perf_counter() - t_encode) * 1000))

        prompt = get_prompt(prompt_ver, len(b64_images))

        # INFER: Send to model, get response, extract text
        t_infer = time.perf_counter()
        try:
            response   = client.tag_batch(b64_images, prompt)
            raw_text   = client.extract_text(response)
            infer_ms = int((time.perf_counter() - t_infer) * 1000)
            timing_infer.append(infer_ms)
            # Track actual response characteristics
            response_len = len(raw_text) if raw_text else 0
            is_complete = raw_text.rstrip().endswith('}') if raw_text else False
            if params.get("verbose"):
                status = "✓" if is_complete else "⚠️ incomplete"
                print(f"    Response: {response_len} bytes {status} ({infer_ms}ms)")
        except Exception as e:
            timing_infer.append(0)
            timing_parse.append(0)
            raw_text   = ""
            print(f"  [batch {batch_idx}] Inference error: {e}")
            total_batch_ms = timing_encode[-1]
            rows = [{
                "run_id": run_id, "file_path": paths[i], "file_hash": hashes[i],
                "batch_index": batch_idx, "batch_position": i,
                "batch_latency_ms": total_batch_ms,
                "latency_ms": total_batch_ms // len(batch),
                "tags": None, "category": None, "description": None,
                "raw_response": str(e), "parse_success": 0,
                "parse_error": f"inference_error: {e}",
            } for i in range(len(batch))]
            write_results(conn, rows)
            fail_count += len(batch)
            continue

        # PARSE: Extract and validate JSON
        t_parse = time.perf_counter()
        parsed = parse_response(raw_text, len(b64_images))
        timing_parse.append(int((time.perf_counter() - t_parse) * 1000))

        # Total for this batch (encode + infer + parse)
        total_batch_ms = timing_encode[-1] + timing_infer[-1] + timing_parse[-1]
        per_img_ms = total_batch_ms // len(batch)
        all_latencies.append(per_img_ms)

        rows = []
        for i, result in enumerate(parsed):
            if result.parse_success:
                success_count += 1
            else:
                fail_count += 1
            rows.append({
                "run_id": run_id, "file_path": paths[i], "file_hash": hashes[i],
                "batch_index": batch_idx, "batch_position": i,
                "batch_latency_ms": total_batch_ms,
                "latency_ms": per_img_ms,
                "tags": result.tags if result.parse_success else None,
                "category": result.category if result.parse_success else None,
                "description": result.description if result.parse_success else None,
                "raw_response": raw_text,
                "parse_success": 1 if result.parse_success else 0,
                "parse_error": result.parse_error,
            })

        write_results(conn, rows)

        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(batches):
            processed   = (batch_idx + 1) * batch_size
            parse_rate  = success_count / max(success_count + fail_count, 1) * 100
            avg_ms      = sum(all_latencies) / len(all_latencies) if all_latencies else 0
            img_per_sec = 1000 / avg_ms if avg_ms else 0
            print(
                f"  [{batch_idx + 1}/{len(batches)}] "
                f"processed={min(processed, total)}  "
                f"parse_rate={parse_rate:.1f}%  "
                f"avg={avg_ms:.0f}ms/img  "
                f"throughput={img_per_sec:.2f} img/s"
            )

    finish_run(conn, run_id, total, success_count, fail_count)

    avg_ms      = sum(all_latencies) / len(all_latencies) if all_latencies else 0
    img_per_sec = 1000 / avg_ms if avg_ms else 0
    parse_rate  = success_count / total * 100 if total else 0

    # Timing breakdown
    avg_encode = sum(timing_encode) / len(timing_encode) if timing_encode else 0
    avg_infer = sum(timing_infer) / len(timing_infer) if timing_infer else 0
    avg_parse = sum(timing_parse) / len(timing_parse) if timing_parse else 0

    print(f"""
── Run Complete ─────────────────────────────────────
  run_id        : {run_id}
  total images  : {total}
  parse success : {success_count} ({parse_rate:.1f}%)
  parse failed  : {fail_count}
  avg latency   : {avg_ms:.0f} ms/img
  throughput    : {img_per_sec:.2f} img/s
  db            : {params['db']}

── Latency Breakdown (per image) ─────────────────────
  Encode (resize/JPEG/b64) : {avg_encode:.0f} ms
  Inference (model)        : {avg_infer:.0f} ms
  Parsing (JSON validate)  : {avg_parse:.0f} ms
  ───────────────────────────────────
  Total                    : {avg_ms:.0f} ms

  💡 Inference = {avg_infer/avg_ms*100:.0f}% of total time
─────────────────────────────────────────────────────
""")

    # Show sample results if successful
    if success_count > 0:
        print("── Sample Results ────────────────────────────────────\n")
        results = conn.execute('''
            SELECT file_path, tags, category, description
            FROM image_results
            WHERE run_id = ? AND parse_success = 1
            ORDER BY result_id
            LIMIT 3
        ''', (run_id,)).fetchall()

        for path, tags, category, desc in results:
            fname = path.split('/')[-1]
            tags_list = tags if tags else "[]"
            print(f"📷 {fname}")
            print(f"   Category: {category}")
            print(f"   Tags: {tags_list}")
            if desc:
                print(f"   Desc: {desc}")
            print()

        if success_count > 3:
            print(f"   ... and {success_count - 3} more successful images\n")
        print("   Run: python3 report.py --report all")
        print("   For full results and comparisons\n")
        print("─────────────────────────────────────────────────────")

    conn.close()


if __name__ == "__main__":
    main()
