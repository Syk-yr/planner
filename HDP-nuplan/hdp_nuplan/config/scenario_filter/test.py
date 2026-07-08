#!/usr/bin/env python3
import os
import re
import csv
import glob
import sqlite3
from pathlib import Path
from collections import defaultdict

NUPLAN_DATA_ROOT = os.environ.get("NUPLAN_DATA_ROOT", "/mnt/F")

VAL14_YAML = "/home/syk/workspace/Flow-Planner/flow_planner/nuplan_simulation/scenario_filter/val14.yaml"

OUT_CSV = "/home/syk/workspace/Planner/HDP-nuplan/hdp_nuplan/config/scenario_filter/val14_token_type.csv"
OUT_DIR = "/home/syk/workspace/Planner/HDP-nuplan/hdp_nuplan/config/scenario_filter/val14_by_type"

CHUNK_SIZE = 400


def extract_yaml_list(path: str, key: str):
    text = Path(path).read_text()

    pattern = rf"{key}:\s*(.*?)(?:\n[a-zA-Z_][a-zA-Z0-9_]*:|\Z)"
    m = re.search(pattern, text, flags=re.S)
    if not m:
        raise RuntimeError(f"Cannot find {key} block in {path}")

    block = m.group(1)

    # 支持:
    #   - xxx
    #   - "xxx"
    values = []
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith("-"):
            continue

        item = line[1:].strip()

        # 去掉 inline comment
        item = item.split("#", 1)[0].strip()

        # 去掉引号
        item = item.strip('"').strip("'").strip()

        if item:
            values.append(item)

    # 去重但保序
    seen = set()
    out = []
    for x in values:
        if x not in seen:
            out.append(x)
            seen.add(x)

    return out


def has_table(conn, table_name: str) -> bool:
    cur = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    )
    return cur.fetchone() is not None


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i+n]


def main():
    target_types = extract_yaml_list(VAL14_YAML, "scenario_types")
    tokens = extract_yaml_list(VAL14_YAML, "scenario_tokens")

    target_type_set = set(target_types)
    token_set = set(t.lower() for t in tokens)

    print(f"Loaded target scenario types: {len(target_types)}")
    for t in target_types:
        print(f"  - {t}")

    print(f"\nLoaded scenario tokens: {len(tokens)}")
    print(f"Scanning DB files under: {NUPLAN_DATA_ROOT}")

    db_files = sorted(glob.glob(os.path.join(NUPLAN_DATA_ROOT, "**", "*.db"), recursive=True))
    print(f"Found DB files: {len(db_files)}")

    if not db_files:
        raise RuntimeError(f"No .db files found under {NUPLAN_DATA_ROOT}")

    # token -> rows
    mapping = defaultdict(list)

    # token -> all tags, for diagnostics only
    all_tags = defaultdict(set)

    db_with_scenario_tag = 0
    matched_rows = 0

    token_bytes = [(t.lower(), bytes.fromhex(t)) for t in tokens]

    for db_path in db_files:
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        except Exception as e:
            print(f"[WARN] cannot open {db_path}: {e}")
            continue

        try:
            if not has_table(conn, "scenario_tag"):
                conn.close()
                continue

            db_with_scenario_tag += 1

            for part in chunks(token_bytes, CHUNK_SIZE):
                token_hexes = [x[0] for x in part]
                token_blobs = [x[1] for x in part]

                placeholders = ",".join(["?"] * len(token_blobs))

                sql = f"""
                    SELECT
                        hex(lidar_pc_token) AS lidar_pc_token_hex,
                        type,
                        hex(token) AS scenario_tag_token_hex
                    FROM scenario_tag
                    WHERE lidar_pc_token IN ({placeholders})
                """

                for lidar_hex, scenario_type, scenario_tag_token_hex in conn.execute(sql, token_blobs):
                    lidar_hex = lidar_hex.lower()

                    if lidar_hex not in token_set:
                        continue

                    all_tags[lidar_hex].add(scenario_type)

                    # 关键：只保留 val14.yaml scenario_types 白名单中的 type
                    if scenario_type not in target_type_set:
                        continue

                    matched_rows += 1

                    mapping[lidar_hex].append({
                        "scenario_type": scenario_type,
                        "db_file": db_path,
                        "scenario_tag_token": scenario_tag_token_hex.lower(),
                    })

        except Exception as e:
            print(f"[WARN] failed reading {db_path}: {e}")
        finally:
            conn.close()

    missing = [t for t in tokens if t.lower() not in mapping]

    print("\nDiagnostics:")
    print(f"DB with scenario_tag: {db_with_scenario_tag}")
    print(f"Matched target rows:  {matched_rows}")
    print(f"Resolved tokens:      {len(mapping)} / {len(tokens)}")
    print(f"Missing tokens:       {len(missing)} / {len(tokens)}")

    if missing:
        print("\nFirst missing tokens and their non-target tags:")
        for t in missing[:50]:
            print(t, sorted(all_tags.get(t.lower(), [])))

    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "scenario_token",
            "scenario_type",
            "db_file",
            "scenario_tag_token",
            "all_db_tags",
        ])

        for token in tokens:
            token = token.lower()
            if token in mapping:
                for row in mapping[token]:
                    writer.writerow([
                        token,
                        row["scenario_type"],
                        row["db_file"],
                        row["scenario_tag_token"],
                        "|".join(sorted(all_tags.get(token, []))),
                    ])
            else:
                writer.writerow([
                    token,
                    "MISSING",
                    "",
                    "",
                    "|".join(sorted(all_tags.get(token, []))),
                ])

    by_type = defaultdict(list)

    for token in tokens:
        token = token.lower()
        for row in mapping.get(token, []):
            by_type[row["scenario_type"]].append(token)

    for scenario_type, toks in sorted(by_type.items()):
        # 每个 type 内去重但保序
        seen = set()
        toks_unique = []
        for t in toks:
            if t not in seen:
                toks_unique.append(t)
                seen.add(t)

        out_path = Path(OUT_DIR) / f"{scenario_type}.yaml"

        with open(out_path, "w") as f:
            f.write("_target_: nuplan.planning.scenario_builder.scenario_filter.ScenarioFilter\n")
            f.write('_convert_: "all"\n\n')

            f.write("scenario_types:\n")
            f.write(f"  - {scenario_type}\n\n")

            f.write("scenario_tokens:\n")
            for t in toks_unique:
                f.write(f'  - "{t}"\n')

            f.write("\n")
            f.write("log_names: ${splitter.log_splits.val}\n")
            f.write("map_names: null\n")
            f.write("num_scenarios_per_type: null\n")
            f.write("limit_total_scenarios: null\n")
            f.write("timestamp_threshold_s: 15\n")
            f.write("ego_displacement_minimum_m: null\n")
            f.write("ego_start_speed_threshold: null\n")
            f.write("ego_stop_speed_threshold: null\n")
            f.write("speed_noise_tolerance: null\n")
            f.write("expand_scenarios: false\n")
            f.write("remove_invalid_goals: true\n")
            f.write("shuffle: false\n")

    print(f"\nWrote CSV: {OUT_CSV}")
    print(f"Wrote per-type YAMLs: {OUT_DIR}")

    print("\nCounts by target scenario type:")
    total_rows = 0
    unique_tokens = set()

    for scenario_type, toks in sorted(by_type.items()):
        unique_count = len(set(toks))
        row_count = len(toks)
        print(f"{scenario_type}: {unique_count} unique tokens, {row_count} rows")
        total_rows += row_count
        unique_tokens.update(toks)

    print(f"\nTotal unique resolved tokens: {len(unique_tokens)}")
    print(f"Total target rows:           {total_rows}")

    multi_target = {
        t: sorted({r["scenario_type"] for r in rows})
        for t, rows in mapping.items()
        if len({r["scenario_type"] for r in rows}) > 1
    }

    print(f"Tokens with multiple target scenario types: {len(multi_target)}")
    if multi_target:
        print("\nExamples:")
        for t, types in list(multi_target.items()):
            print(t, types)


if __name__ == "__main__":
    main()