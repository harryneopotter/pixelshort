import argparse
import sqlite3


def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def print_table(rows, headers):
    if not rows:
        print("  (no data)")
        return
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(val) if val is not None else ""))
    fmt = "  " + "  ".join(f"{{:<{w}}}" for w in col_widths)
    print(fmt.format(*headers))
    print("  " + "  ".join("-" * w for w in col_widths))
    for row in rows:
        print(fmt.format(*[str(v) if v is not None else "" for v in row]))


def throughput(conn):
    print("\n── Throughput + Parse Rate (all runs) ──────────────────────\n")
    rows = conn.execute("""
        SELECT
            r.run_id,
            r.runtime,
            r.model,
            r.batch_size,
            r.resize_px,
            COUNT(*) AS total,
            ROUND(AVG(ir.latency_ms), 1) AS avg_ms_per_img,
            ROUND(1000.0 / AVG(ir.latency_ms), 2) AS img_per_sec,
            ROUND(SUM(ir.parse_success) * 100.0 / COUNT(*), 1) AS parse_rate_pct,
            r.notes
        FROM runs r
        JOIN image_results ir ON r.run_id = ir.run_id
        GROUP BY r.run_id
        ORDER BY img_per_sec DESC
    """).fetchall()
    print_table(rows, ["run_id", "runtime", "model", "batch", "resize_px", "total",
                        "avg_ms", "img/s", "parse%", "notes"])


def failures(conn):
    print("\n── Parse Failure Breakdown ──────────────────────────────────\n")
    rows = conn.execute("""
        SELECT r.model, r.batch_size, ir.parse_error, COUNT(*) AS n
        FROM runs r
        JOIN image_results ir ON r.run_id = ir.run_id
        WHERE ir.parse_success = 0
        GROUP BY r.model, r.batch_size, ir.parse_error
        ORDER BY n DESC
    """).fetchall()
    print_table(rows, ["model", "batch_size", "error", "count"])


def vocabulary(conn):
    print("\n── Tag Vocabulary Size (diversity proxy) ────────────────────\n")
    rows = conn.execute("""
        SELECT r.model, r.run_id,
            COUNT(DISTINCT j.value) AS unique_tags,
            ROUND(AVG(json_array_length(ir.tags)), 1) AS avg_tags_per_image
        FROM runs r
        JOIN image_results ir ON r.run_id = ir.run_id
        JOIN json_each(ir.tags) j
        WHERE ir.parse_success = 1
        GROUP BY r.run_id
        ORDER BY unique_tags DESC
    """).fetchall()
    print_table(rows, ["model", "run_id", "unique_tags", "avg_tags/img"])


def skip_rate(conn):
    print("\n── Batch Coherence — Skip Rate by Batch Size ────────────────\n")
    rows = conn.execute("""
        SELECT r.model, r.batch_size,
            SUM(CASE WHEN ir.parse_error LIKE 'Expected%got%' THEN 1 ELSE 0 END) AS skip_failures,
            COUNT(*) AS total_images,
            ROUND(
                SUM(CASE WHEN ir.parse_error LIKE 'Expected%got%' THEN 1 ELSE 0 END)
                * 100.0 / COUNT(*), 1
            ) AS skip_rate_pct
        FROM runs r
        JOIN image_results ir ON r.run_id = ir.run_id
        GROUP BY r.model, r.batch_size
        ORDER BY r.model, r.batch_size
    """).fetchall()
    print_table(rows, ["model", "batch_size", "skip_failures", "total", "skip_rate%"])


def diff(conn, run_a: int, run_b: int, limit: int = 20):
    print(f"\n── Direct Quality Diff: run {run_a} vs run {run_b} ─────────\n")
    rows = conn.execute("""
        SELECT
            ir1.file_path,
            r1.model AS model_a, ir1.tags AS tags_a, ir1.description AS desc_a,
            r2.model AS model_b, ir2.tags AS tags_b, ir2.description AS desc_b
        FROM image_results ir1
        JOIN image_results ir2
            ON  ir1.file_hash = ir2.file_hash
            AND ir1.run_id != ir2.run_id
        JOIN runs r1 ON ir1.run_id = r1.run_id
        JOIN runs r2 ON ir2.run_id = r2.run_id
        WHERE ir1.parse_success = 1 AND ir2.parse_success = 1
          AND ir1.run_id = ? AND ir2.run_id = ?
        LIMIT ?
    """, (run_a, run_b, limit)).fetchall()

    if not rows:
        print("  (no overlapping images with successful parses found)")
        return

    for row in rows:
        print(f"\n  {row['file_path']}")
        print(f"    [{row['model_a']}] tags: {row['tags_a']}")
        print(f"             desc: {row['desc_a']}")
        print(f"    [{row['model_b']}] tags: {row['tags_b']}")
        print(f"             desc: {row['desc_b']}")


def main():
    parser = argparse.ArgumentParser(description="PixelSort Benchmark Reporter")
    parser.add_argument("--db", default="results.db")
    parser.add_argument("--report", default="all",
                        choices=["all", "throughput", "failures", "vocabulary", "skip", "diff"])
    parser.add_argument("--run-a", type=int, help="run_id A for diff report")
    parser.add_argument("--run-b", type=int, help="run_id B for diff report")
    parser.add_argument("--limit", type=int, default=20, help="Row limit for diff")
    args = parser.parse_args()

    conn = connect(args.db)

    if args.report in ("all", "throughput"):
        throughput(conn)
    if args.report in ("all", "failures"):
        failures(conn)
    if args.report in ("all", "vocabulary"):
        vocabulary(conn)
    if args.report in ("all", "skip"):
        skip_rate(conn)
    if args.report == "diff":
        if not args.run_a or not args.run_b:
            parser.error("--run-a and --run-b required for diff report")
        diff(conn, args.run_a, args.run_b, args.limit)

    conn.close()


if __name__ == "__main__":
    main()
