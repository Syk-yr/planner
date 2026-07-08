import argparse
import csv
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import OmegaConf

from nuplan.planning.utils.multithreading.worker_sequential import Sequential

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


# ============================================================
# Progress utilities
# ============================================================

def iter_progress(iterable, total=None, desc="", unit="it", disable=False):
    if tqdm is None or disable:
        return iterable

    return tqdm(
        iterable,
        total=total,
        desc=desc,
        unit=unit,
        dynamic_ncols=True,
        leave=True,
    )


def progress_write(msg: str, disable: bool = False):
    if tqdm is not None and not disable:
        tqdm.write(msg)
    else:
        print(msg)


# ============================================================
# Hydra / config utilities
# ============================================================

def clean_overrides(overrides: List[str]) -> List[str]:
    if len(overrides) > 0 and overrides[0] == "--":
        overrides = overrides[1:]
    return [item.strip() for item in overrides if item.strip()]


def clone_cfg(cfg):
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))


def flatten_cfg_value(value):
    if value is None:
        return []

    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)

    if value is None:
        return []

    if isinstance(value, (list, tuple)):
        return list(value)

    return [value]


def get_attr(obj: Any, names: List[str], default=None):
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return default


# ============================================================
# DB discovery and integrity check
# ============================================================

def discover_db_files_from_cfg(cfg, db_root: Optional[str], recursive: bool) -> List[Path]:
    """
    Discover .db files.

    Priority:
    1. If --db-root is provided, search under db_root.
    2. Else search cfg.scenario_builder.db_files.
    3. Else search cfg.scenario_builder.data_root.
    """
    search_entries = []

    if db_root is not None:
        search_entries.append(db_root)
    else:
        scenario_builder_cfg = cfg.scenario_builder

        db_files_value = scenario_builder_cfg.get("db_files", None)
        search_entries.extend(flatten_cfg_value(db_files_value))

        if len(search_entries) == 0:
            data_root = scenario_builder_cfg.get("data_root", None)
            search_entries.extend(flatten_cfg_value(data_root))

    db_files = []

    for entry in search_entries:
        if entry is None:
            continue

        path = Path(str(entry)).expanduser().resolve()

        if path.is_file() and path.suffix == ".db":
            db_files.append(path)
        elif path.is_dir():
            if recursive:
                db_files.extend(sorted(path.rglob("*.db")))
            else:
                db_files.extend(sorted(path.glob("*.db")))
        else:
            print(f"[WARN] Skip invalid db search entry: {path}")

    db_files = sorted(set(p.resolve() for p in db_files))

    if len(db_files) == 0:
        raise RuntimeError(
            "No .db files found. Please check --db-root or scenario_builder.db_files/data_root."
        )

    return db_files


def check_db_integrity(db_path: Path, integrity_mode: str) -> Dict[str, Any]:
    """
    Check whether a nuPlan db file is readable.

    integrity_mode:
      none:
        only check existence and non-empty file.
      fast:
        check sqlite open, required tables, and non-empty core tables.
      quick:
        fast + PRAGMA quick_check.
    """
    db_path = db_path.expanduser().resolve()

    result = {
        "db_file_name": db_path.name,
        "db_file_path": str(db_path),
        "ok": False,
        "reason": "",
        "deleted": False,
    }

    if not db_path.exists():
        result["reason"] = "file_not_found"
        return result

    if not db_path.is_file():
        result["reason"] = "not_a_file"
        return result

    if db_path.stat().st_size <= 0:
        result["reason"] = "empty_file"
        return result

    if integrity_mode == "none":
        result["ok"] = True
        result["reason"] = "ok"
        return result

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
        conn.execute("PRAGMA query_only = ON;")

        if integrity_mode == "quick":
            quick_check = conn.execute("PRAGMA quick_check;").fetchone()
            if quick_check is None or str(quick_check[0]).lower() != "ok":
                result["reason"] = f"quick_check_failed: {quick_check}"
                conn.close()
                return result

        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }

        required_tables = {
            "lidar_pc",
            "lidar",
            "log",
            "scene",
            "scenario_tag",
            "ego_pose",
        }

        missing_tables = sorted(required_tables - tables)
        if missing_tables:
            result["reason"] = f"missing_tables: {missing_tables}"
            conn.close()
            return result

        lidar_pc_has_data = conn.execute("SELECT 1 FROM lidar_pc LIMIT 1;").fetchone()
        scene_has_data = conn.execute("SELECT 1 FROM scene LIMIT 1;").fetchone()

        if lidar_pc_has_data is None:
            result["reason"] = "empty_lidar_pc_table"
            conn.close()
            return result

        if scene_has_data is None:
            result["reason"] = "empty_scene_table"
            conn.close()
            return result

        conn.close()

    except Exception as e:
        result["reason"] = f"sqlite_error: {repr(e)}"
        return result

    result["ok"] = True
    result["reason"] = "ok"
    return result


def delete_file(path: Path, tag: str) -> bool:
    path = path.expanduser().resolve()

    if not path.exists():
        return True

    try:
        print(f"[DELETE_{tag}] {path}")
        path.unlink()
        return True
    except Exception as e:
        print(f"[DELETE_FAILED] {path} | {repr(e)}")
        return False


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def precheck_db_files(
    db_files: List[Path],
    out_dir: Path,
    integrity_mode: str,
    delete_bad: bool,
    disable_progress: bool = False,
) -> List[Path]:
    """
    SQLite-level precheck before NuPlanScenarioBuilder.

    Bad db files are skipped by default.
    They are deleted only when delete_bad=True.
    """
    valid_db_files = []
    check_rows = []
    bad_rows = []

    print("\nPre-checking db files before NuPlanScenarioBuilder...")
    print(f"Total discovered db files: {len(db_files)}")
    print(f"Integrity mode: {integrity_mode}")

    for db_path in iter_progress(
        db_files,
        total=len(db_files),
        desc="SQLite precheck",
        unit="db",
        disable=disable_progress,
    ):
        result = check_db_integrity(db_path, integrity_mode=integrity_mode)

        if result["ok"]:
            valid_db_files.append(db_path.expanduser().resolve())
        else:
            progress_write(f"[BAD_DB] {db_path} | {result['reason']}", disable_progress)

            if delete_bad:
                result["deleted"] = delete_file(db_path, tag="BAD_DB")

            bad_rows.append(result)

        check_rows.append(result)

    write_csv(
        check_rows,
        out_dir / "precheck_all_db_files.csv",
        ["db_file_name", "db_file_path", "ok", "reason", "deleted"],
    )

    write_csv(
        bad_rows,
        out_dir / "precheck_bad_db_files.csv",
        ["db_file_name", "db_file_path", "ok", "reason", "deleted"],
    )

    with (out_dir / "precheck_valid_db_file_paths.txt").open("w") as f:
        for path in valid_db_files:
            f.write(str(path) + "\n")

    print("\nPre-check finished.")
    print(f"Valid db files: {len(valid_db_files)}")
    print(f"Bad db files:   {len(bad_rows)}")

    if len(valid_db_files) == 0:
        raise RuntimeError("All db files are invalid. No valid db files remain.")

    return valid_db_files


# ============================================================
# NuPlan scenario builder utilities
# ============================================================

def build_scenario_builder_with_db_files(cfg, db_files: List[Path]):
    builder_cfg = clone_cfg(cfg.scenario_builder)
    OmegaConf.set_struct(builder_cfg, False)
    builder_cfg.db_files = [str(p.expanduser().resolve()) for p in db_files]
    return instantiate(builder_cfg)


def build_scenario_builder_with_one_db(cfg, db_file: Path):
    builder_cfg = clone_cfg(cfg.scenario_builder)
    OmegaConf.set_struct(builder_cfg, False)
    builder_cfg.db_files = [str(db_file.expanduser().resolve())]
    return instantiate(builder_cfg)


def make_devkit_smoke_filter(original_filter_cfg):
    """
    For per-db runtime precheck.

    Keep scenario_types / map_names / log_names / remove_invalid_goals.
    Disable num_scenarios_per_type and timestamp_threshold_s to make per-db checking faster.
    This smoke filter is NOT used for final selection.
    """
    filter_cfg = clone_cfg(original_filter_cfg)
    OmegaConf.set_struct(filter_cfg, False)

    filter_cfg.num_scenarios_per_type = None
    filter_cfg.limit_total_scenarios = None
    filter_cfg.timestamp_threshold_s = None
    filter_cfg.shuffle = False

    return filter_cfg


def runtime_precheck_with_nuplan_builder(
    cfg,
    valid_db_files: List[Path],
    out_dir: Path,
    delete_runtime_failed: bool,
    disable_progress: bool = False,
) -> List[Path]:
    """
    Some db files may pass sqlite checks but still fail inside nuPlan-devkit.
    This stage checks each db independently before the final global test_random filtering.

    Failed db files are skipped by default.
    They are deleted only when delete_runtime_failed=True.
    """
    smoke_filter_cfg = make_devkit_smoke_filter(cfg.scenario_filter)
    smoke_filter = instantiate(smoke_filter_cfg)
    worker = Sequential()

    runtime_valid_db_files = []
    runtime_bad_rows = []

    print("\nRuntime pre-check with NuPlanScenarioBuilder...")
    print(f"Valid db files to runtime-check: {len(valid_db_files)}")

    for db_file in iter_progress(
        valid_db_files,
        total=len(valid_db_files),
        desc="NuPlan runtime precheck",
        unit="db",
        disable=disable_progress,
    ):
        try:
            scenario_builder = build_scenario_builder_with_one_db(cfg, db_file)
            _ = scenario_builder.get_scenarios(
                scenario_filter=smoke_filter,
                worker=worker,
            )
            runtime_valid_db_files.append(db_file.expanduser().resolve())

        except Exception as e:
            reason = f"nuplan_builder_error: {repr(e)}"
            progress_write(f"[RUNTIME_BAD_DB] {db_file} | {reason}", disable_progress)

            row = {
                "db_file_name": db_file.name,
                "db_file_path": str(db_file.expanduser().resolve()),
                "reason": reason,
                "deleted": False,
            }

            if delete_runtime_failed:
                row["deleted"] = delete_file(db_file, tag="RUNTIME_BAD_DB")

            runtime_bad_rows.append(row)

    write_csv(
        runtime_bad_rows,
        out_dir / "runtime_bad_db_files.csv",
        ["db_file_name", "db_file_path", "reason", "deleted"],
    )

    with (out_dir / "runtime_valid_db_file_paths.txt").open("w") as f:
        for path in runtime_valid_db_files:
            f.write(str(path) + "\n")

    print("\nRuntime pre-check finished.")
    print(f"Runtime valid db files: {len(runtime_valid_db_files)}")
    print(f"Runtime bad db files:   {len(runtime_bad_rows)}")

    if len(runtime_valid_db_files) == 0:
        raise RuntimeError("All db files failed NuPlanScenarioBuilder runtime check.")

    return runtime_valid_db_files


# ============================================================
# Scenario extraction
# ============================================================

def infer_db_path_from_scenario(scenario) -> str:
    value = get_attr(
        scenario,
        [
            "_log_file_load_path",
            "_log_file",
            "log_file_load_path",
            "log_file",
        ],
        default="",
    )
    return str(value) if value is not None else ""


def infer_db_name_from_scenario(scenario, db_path: str) -> str:
    if db_path:
        return Path(db_path).name

    log_name = str(getattr(scenario, "log_name", ""))
    if log_name.endswith(".db"):
        return Path(log_name).name
    if log_name:
        return f"{Path(log_name).stem}.db"

    return "UNKNOWN_DB"


def build_log_to_db_map(db_files: List[Path]) -> Dict[str, str]:
    mapping = {}

    for p in db_files:
        p = p.expanduser().resolve()
        mapping[p.name] = str(p)
        mapping[p.stem] = str(p)

    return mapping


def scenario_to_row(scenario, log_to_db: Dict[str, str]) -> Dict[str, Any]:
    db_path = infer_db_path_from_scenario(scenario)

    if not db_path:
        log_name = str(getattr(scenario, "log_name", ""))
        db_path = log_to_db.get(log_name, "")
        if not db_path:
            db_path = log_to_db.get(Path(log_name).stem, "")

    if not db_path:
        raise RuntimeError(
            f"Cannot infer db path from scenario: "
            f"type={scenario.scenario_type}, token={scenario.token}, log_name={scenario.log_name}"
        )

    db_path_obj = Path(db_path).expanduser().resolve()
    db_name = infer_db_name_from_scenario(scenario, str(db_path_obj))

    timestamp_us = get_attr(
        scenario,
        ["_initial_lidar_timestamp", "initial_lidar_timestamp"],
        default=-1,
    )

    return {
        "scenario_type": str(scenario.scenario_type),
        "token": str(scenario.token),
        "timestamp_us": int(timestamp_us) if timestamp_us is not None else -1,
        "log_name": str(getattr(scenario, "log_name", "")),
        "db_file_name": db_name,
        "db_file_path": str(db_path_obj),
    }


def collect_final_test_random_scenarios(
    cfg,
    runtime_valid_db_files: List[Path],
) -> List[Dict[str, Any]]:
    """
    Final selection.

    This uses the original test_random ScenarioFilter exactly:
      - keep num_scenarios_per_type
      - keep timestamp_threshold_s
      - keep remove_invalid_goals
      - keep shuffle
      - keep all other filter settings
    """
    scenario_builder = build_scenario_builder_with_db_files(cfg, runtime_valid_db_files)
    scenario_filter = instantiate(cfg.scenario_filter)
    worker = Sequential()

    scenarios = scenario_builder.get_scenarios(
        scenario_filter=scenario_filter,
        worker=worker,
    )

    log_to_db = build_log_to_db_map(runtime_valid_db_files)

    return [scenario_to_row(s, log_to_db) for s in scenarios]


# ============================================================
# Output writers
# ============================================================

def write_final_scenarios(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    write_csv(
        rows,
        out_dir / "final_test_random_scenarios.csv",
        [
            "scenario_type",
            "token",
            "timestamp_us",
            "log_name",
            "db_file_name",
            "db_file_path",
        ],
    )


def write_scenario_counts(rows: List[Dict[str, Any]], out_dir: Path) -> Counter:
    counts = Counter(r["scenario_type"] for r in rows)

    with (out_dir / "final_test_random_scenario_type_counts.txt").open("w") as f:
        for scenario_type in sorted(counts.keys()):
            f.write(f"{scenario_type}: {counts[scenario_type]}\n")
        f.write(f"all: {sum(counts.values())}\n")

    print("\nFinal test_random scenario counts:")
    for scenario_type in sorted(counts.keys()):
        print(f"  {scenario_type}: {counts[scenario_type]}")
    print(f"  all: {sum(counts.values())}")

    return counts


def build_db_mappings(rows: List[Dict[str, Any]]):
    db_to_types = defaultdict(Counter)
    type_to_dbs = defaultdict(Counter)
    type_to_db_tokens = defaultdict(lambda: defaultdict(list))
    db_path_by_name = {}

    for r in rows:
        db_name = r["db_file_name"]
        db_path = r["db_file_path"]
        scenario_type = r["scenario_type"]
        token = r["token"]

        db_path_by_name[db_name] = db_path
        db_to_types[db_name][scenario_type] += 1
        type_to_dbs[scenario_type][db_name] += 1
        type_to_db_tokens[scenario_type][db_name].append(token)

    return db_to_types, type_to_dbs, type_to_db_tokens, db_path_by_name


def write_selected_outputs(
    rows: List[Dict[str, Any]],
    out_dir: Path,
) -> List[str]:
    db_to_types, type_to_dbs, type_to_db_tokens, db_path_by_name = build_db_mappings(rows)

    # 1. scenario_type -> db files
    csv_path = out_dir / "test_random_scenario_type_to_db_files.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scenario_type",
                "db_file_name",
                "db_file_path",
                "num_scenarios",
                "tokens",
            ]
        )

        for scenario_type in sorted(type_to_dbs.keys()):
            for db_name, count in type_to_dbs[scenario_type].most_common():
                writer.writerow(
                    [
                        scenario_type,
                        db_name,
                        db_path_by_name[db_name],
                        count,
                        ";".join(type_to_db_tokens[scenario_type][db_name]),
                    ]
                )

    # 2. one txt file per scenario type
    txt_dir = out_dir / "test_random_db_lists_by_type"
    txt_dir.mkdir(parents=True, exist_ok=True)

    for scenario_type in sorted(type_to_dbs.keys()):
        txt_path = txt_dir / f"{scenario_type}.txt"

        with txt_path.open("w") as f:
            for db_name, count in type_to_dbs[scenario_type].most_common():
                f.write(f"{db_path_by_name[db_name]}\t{count}\n")

    # 3. db-type matrix
    scenario_types = sorted(
        {
            scenario_type
            for counter in db_to_types.values()
            for scenario_type in counter.keys()
        }
    )

    matrix_path = out_dir / "test_random_db_type_matrix.csv"

    with matrix_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["db_file_name", "db_file_path", "all"] + scenario_types)

        for db_name in sorted(db_to_types.keys()):
            total = sum(db_to_types[db_name].values())
            writer.writerow(
                [db_name, db_path_by_name[db_name], total]
                + [db_to_types[db_name][scenario_type] for scenario_type in scenario_types]
            )

    # 4. union of db files used by final test_random selection
    selected_db_paths = sorted({r["db_file_path"] for r in rows})

    with (out_dir / "test_random_selected_db_file_paths_union.txt").open("w") as f:
        for p in selected_db_paths:
            f.write(p + "\n")

    with (out_dir / "test_random_selected_db_file_names_union.txt").open("w") as f:
        for p in selected_db_paths:
            f.write(Path(p).name + "\n")

    return selected_db_paths


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Read and analyze nuPlan test_random db usage. "
            "No db copy operation is included."
        )
    )

    parser.add_argument("--config-dir", type=str, required=True)
    parser.add_argument("--config-name", type=str, default="default_simulation")
    parser.add_argument("--out-dir", type=str, required=True)

    parser.add_argument(
        "--db-root",
        type=str,
        default=None,
        help="test_random db root, e.g. /home/syk/mini/nuplan-v1.1/test_random",
    )
    parser.add_argument("--recursive", action="store_true")

    parser.add_argument(
        "--integrity-mode",
        type=str,
        default="fast",
        choices=["none", "fast", "quick"],
        help="fast is recommended; quick is stricter but slower.",
    )

    parser.add_argument(
        "--delete-bad",
        action="store_true",
        help="Delete db files that fail SQLite precheck. Default: only record and skip.",
    )
    parser.add_argument(
        "--delete-runtime-failed",
        action="store_true",
        help="Delete db files that fail NuPlanScenarioBuilder runtime check. Default: only record and skip.",
    )
    parser.add_argument(
        "--disable-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )

    parser.add_argument(
        "overrides",
        nargs=argparse.REMAINDER,
        help="Hydra overrides after --, consistent with run_simulation.py.",
    )

    args = parser.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    config_dir = str(Path(args.config_dir).expanduser().resolve())
    overrides = clean_overrides(args.overrides)

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    with initialize_config_dir(
        config_dir=config_dir,
        version_base=None,
        job_name="select_test_random_db_usage_readonly",
    ):
        cfg = compose(
            config_name=args.config_name,
            overrides=overrides,
        )

    OmegaConf.save(config=cfg, f=str(out_dir / "resolved_full_config.yaml"))
    OmegaConf.save(config=cfg.scenario_builder, f=str(out_dir / "resolved_scenario_builder.yaml"))
    OmegaConf.save(config=cfg.scenario_filter, f=str(out_dir / "resolved_scenario_filter.yaml"))

    print("\nResolved scenario_filter:")
    print(OmegaConf.to_yaml(cfg.scenario_filter, resolve=True))

    # 1. Discover test_random db files
    discovered_db_files = discover_db_files_from_cfg(
        cfg=cfg,
        db_root=args.db_root,
        recursive=args.recursive,
    )

    with (out_dir / "discovered_db_file_paths.txt").open("w") as f:
        for p in discovered_db_files:
            f.write(str(p) + "\n")

    # 2. SQLite precheck
    valid_db_files = precheck_db_files(
        db_files=discovered_db_files,
        out_dir=out_dir,
        integrity_mode=args.integrity_mode,
        delete_bad=args.delete_bad,
        disable_progress=args.disable_progress,
    )

    # 3. NuPlanScenarioBuilder runtime precheck
    runtime_valid_db_files = runtime_precheck_with_nuplan_builder(
        cfg=cfg,
        valid_db_files=valid_db_files,
        out_dir=out_dir,
        delete_runtime_failed=args.delete_runtime_failed,
        disable_progress=args.disable_progress,
    )

    # 4. Final test_random filtering
    rows = collect_final_test_random_scenarios(
        cfg=cfg,
        runtime_valid_db_files=runtime_valid_db_files,
    )

    if len(rows) == 0:
        raise RuntimeError("No final test_random scenarios selected.")

    # 5. Output only analysis results
    write_final_scenarios(rows, out_dir)
    write_scenario_counts(rows, out_dir)
    selected_db_paths = write_selected_outputs(rows, out_dir)

    print("\nDone.")
    print(f"Output dir:                              {out_dir}")
    print(f"Resolved scenario filter:               {out_dir / 'resolved_scenario_filter.yaml'}")
    print(f"Discovered db paths:                     {out_dir / 'discovered_db_file_paths.txt'}")
    print(f"Precheck valid db paths:                 {out_dir / 'precheck_valid_db_file_paths.txt'}")
    print(f"Precheck bad db files:                   {out_dir / 'precheck_bad_db_files.csv'}")
    print(f"Runtime valid db paths:                  {out_dir / 'runtime_valid_db_file_paths.txt'}")
    print(f"Runtime bad db files:                    {out_dir / 'runtime_bad_db_files.csv'}")
    print(f"Final test_random scenarios:             {out_dir / 'final_test_random_scenarios.csv'}")
    print(f"Final scenario counts:                   {out_dir / 'final_test_random_scenario_type_counts.txt'}")
    print(f"Scenario type -> selected dbs:           {out_dir / 'test_random_scenario_type_to_db_files.csv'}")
    print(f"Selected db lists by type:               {out_dir / 'test_random_db_lists_by_type'}")
    print(f"Selected db type matrix:                 {out_dir / 'test_random_db_type_matrix.csv'}")
    print(f"Selected db union paths:                 {out_dir / 'test_random_selected_db_file_paths_union.txt'}")
    print(f"Selected db union names:                 {out_dir / 'test_random_selected_db_file_names_union.txt'}")
    print(f"Total discovered db files:               {len(discovered_db_files)}")
    print(f"Total valid db files after sqlite check: {len(valid_db_files)}")
    print(f"Total valid db files after runtime check:{len(runtime_valid_db_files)}")
    print(f"Total selected union db files:           {len(selected_db_paths)}")


if __name__ == "__main__":
    main()