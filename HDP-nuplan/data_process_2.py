import os
import json
import time
import argparse
import multiprocessing as mp
from math import ceil
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor, as_completed

from tqdm.auto import tqdm

from hdp_nuplan.data_process.data_processor import DataProcessor,DataProcessor2
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder


def get_filter_parameters(
    num_scenarios_per_type=None,
    limit_total_scenarios=None,
    shuffle=True,
    scenario_tokens=None,
    log_names=None,
):
    scenario_types = None
    map_names = None
    timestamp_threshold_s = None
    ego_displacement_minimum_m = None
    expand_scenarios = True
    remove_invalid_goals = False
    ego_start_speed_threshold = None
    ego_stop_speed_threshold = None
    speed_noise_tolerance = None

    return (
        scenario_types,
        scenario_tokens,
        log_names,
        map_names,
        num_scenarios_per_type,
        limit_total_scenarios,
        timestamp_threshold_s,
        ego_displacement_minimum_m,
        expand_scenarios,
        remove_invalid_goals,
        shuffle,
        ego_start_speed_threshold,
        ego_stop_speed_threshold,
        speed_noise_tolerance,
    )


def chunk_list(items, num_chunks):
    if num_chunks <= 1:
        return [items]
    chunk_size = ceil(len(items) / num_chunks)
    return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]


def split_quota(total, n):
    """
    把全局 total_scenarios 均匀分给 n 个 worker。
    例如 total=10, n=4 -> [3, 3, 2, 2]
    """
    base = total // n
    rem = total % n
    return [base + (1 if i < rem else 0) for i in range(n)]


def _worker_process_log_chunk(
    args_dict,
    log_names_chunk,
    worker_id,
    worker_target,
    progress_counter,
    progress_lock,
):
    """
    每个子进程内部：
    1) 自己创建 builder
    2) 自己根据 log_names_chunk 构造 scenarios
    3) 串行 process_one
    4) 每成功保存一个 npz，全局计数器 +1
    """
    args = SimpleNamespace(**args_dict)
    processor = DataProcessor2(args)

    if worker_target <= 0:
        return {
            "worker_id": worker_id,
            "num_scenarios": 0,
            "saved_files": [],
        }

    sensor_root = None
    db_files = None
    map_version = "nuplan-maps-v1.0"

    builder = NuPlanScenarioBuilder(
        args.data_path,
        args.map_path,
        sensor_root,
        db_files,
        map_version,
    )

    # 注意：这里不能再传全局 args.total_scenarios
    # 否则每个 worker 都会各自按 total_scenarios 限制一次
    scenario_filter = ScenarioFilter(
        *get_filter_parameters(
            args.scenarios_per_type,
            worker_target,
            args.shuffle_scenarios,
            log_names=log_names_chunk,
        )
    )

    # 子进程里不要再套进程池
    worker = SingleMachineParallelExecutor(use_process_pool=False)
    scenarios = builder.get_scenarios(scenario_filter, worker)

    # 双保险：就算 filter 返回更多，也只截取本 worker 配额
    scenarios = scenarios[:worker_target]

    saved_files = []

    for scenario in scenarios:
        out = processor.process_one(scenario)
        if out is not None:
            saved_files.append(out)
            with progress_lock:
                progress_counter.value += 1

    return {
        "worker_id": worker_id,
        "num_scenarios": len(scenarios),
        "saved_files": saved_files,
    }



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data Processing")
    parser.add_argument('--data_path', default='/data/nuplan-v1.1/trainval', type=str)
    parser.add_argument('--map_path', default='/data/nuplan-v1.1/maps', type=str)
    parser.add_argument('--train_json', default='/data/nuplan_train.json', type=str)
    parser.add_argument('--preprocess_json', default='/data/nuplan_preprocess.json', type=str)

    parser.add_argument('--save_path', default='./cache', type=str)
    parser.add_argument('--scenarios_per_type', type=int, default=None)
    parser.add_argument('--total_scenarios', type=int, default=10)
    parser.add_argument('--shuffle_scenarios', type=bool, default=True)

    parser.add_argument('--agent_num', type=int, default=32)
    parser.add_argument('--static_objects_num', type=int, default=5)
    parser.add_argument('--lane_len', type=int, default=20)
    parser.add_argument('--lane_num', type=int, default=70)
    parser.add_argument('--route_len', type=int, default=20)
    parser.add_argument('--route_num', type=int, default=25)

    parser.add_argument('--threads_per_node', type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.save_path, exist_ok=True)

    with open(args.train_json, "r", encoding="utf-8") as f:
        log_names = json.load(f)

    log_chunks = chunk_list(log_names, args.threads_per_node)
    num_workers = len([c for c in log_chunks if len(c) > 0])

    # 把全局 total_scenarios 分给每个 worker
    worker_quotas = split_quota(args.total_scenarios, num_workers)

    args_dict = vars(args)
    saved_files = []

    ctx = mp.get_context("spawn")

    with ctx.Manager() as manager:
        progress_counter = manager.Value('i', 0)
        progress_lock = manager.Lock()

        with ProcessPoolExecutor(
            max_workers=args.threads_per_node,
            mp_context=ctx
        ) as executor:
            futures = []

            quota_idx = 0
            for worker_id, chunk in enumerate(log_chunks):
                if len(chunk) == 0:
                    continue

                worker_target = worker_quotas[quota_idx]
                quota_idx += 1

                futures.append(
                    executor.submit(
                        _worker_process_log_chunk,
                        args_dict,
                        chunk,
                        worker_id,
                        worker_target,
                        progress_counter,
                        progress_lock,
                    )
                )

            # 你真正想要的进度条：已生成 npz 数 / total_scenarios
            pbar = tqdm(
                total=args.total_scenarios,
                desc="npz",
                dynamic_ncols=True,
            )

            # 实时刷新进度
            while True:
                current = progress_counter.value
                pbar.n = min(current, args.total_scenarios)
                pbar.refresh()

                if all(f.done() for f in futures):
                    break

                time.sleep(0.05)

            # 收集结果
            for future in as_completed(futures):
                result = future.result()
                saved_files.extend(result["saved_files"])

            # 最终再刷一次
            pbar.n = min(progress_counter.value, args.total_scenarios)
            pbar.refresh()
            pbar.close()

    saved_files = sorted(saved_files)

    with open(args.preprocess_json, 'w', encoding='utf-8') as f:
        json.dump(saved_files, f, indent=4, ensure_ascii=False)

    print(f"Saved {len(saved_files)} .npz file names to {args.preprocess_json}")

    if len(saved_files) < args.total_scenarios:
        print(
            f"[WARN] Requested total_scenarios={args.total_scenarios}, "
            f"but only generated {len(saved_files)} npz files."
        )