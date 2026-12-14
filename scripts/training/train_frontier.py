"""Train one pointwise Frontier scorer. Select on val and audit only after freezing."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from navsim.agents.dino_drift.dino_drift_agent import DinoDriftAgent
from navsim.agents.dino_drift.dino_drift_config import DinoDriftConfig
from navsim.agents.dino_drift.frontier_recording import fold_names, open_arrays, recording_id, split_keys, validate_manifest, write_once
from navsim.agents.dino_drift.frontier_scorer import FrontierScorer, PDM_COLUMNS, conditional_pdm_bce
from navsim.agents.dino_drift.pdm_pool_cache import file_digest


class RecordingDataset(Dataset):
    def __init__(self, arrays, rows):
        self.arrays = arrays
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        i, a = self.rows[index], self.arrays
        return (a["trajectory_candidates"][i].copy(), a["scene_tokens"][i].copy(), a["ego_status"][i, -1].copy(),
                a["pdm_subscores"][i][:, PDM_COLUMNS], a["pdms"][i].copy(), np.int64(a["status"][i]["chosen"]))


@torch.no_grad()
def evaluate(model, loader, device):
    model.to(device).eval()
    results = []
    for poses, scene, ego, labels, pdms, baseline in loader:
        idx = model(poses.to(device), scene.to(device), ego.to(device))["selected_index"].cpu()
        rows = torch.arange(len(idx))
        results.append(torch.column_stack((
            pdms[rows, idx], pdms[rows, baseline], pdms.amax(1), labels[rows, idx],
        )))
    return torch.cat(results).numpy()


def paired_report(keys, results):
    """Scene-weighted difference. Resample entire driving recordings in paired blocks."""
    score, source, oracle = results[:, :3].T
    delta = score - source
    _, groups = np.unique([recording_id(k.split("/")[0]) for k in keys], return_inverse=True)
    counts = np.bincount(groups)
    sums = np.bincount(groups, weights=delta)
    rng = np.random.default_rng(0)
    draw = rng.integers(len(counts), size=(10000, len(counts)))
    gains = 100 * sums[draw].sum(1) / counts[draw].sum(1)
    terms = dict(zip(("nc", "dac", "ttc", "ep", "comfort"), (100 * results[:, 3:].mean(0)).tolist()))
    return dict(scenes=len(keys), recordings=len(counts), pdms=100 * score.mean(), crzr=100 * source.mean(),
                oracle_gap=100 * (oracle - score).mean(), delta=100 * delta.mean(),
                paired_ci95=np.quantile(gains, [.025, .975]).tolist(),
                lost=int(((score == 0) & (source > 0)).sum()),
                saved=int(((score > 0) & (source == 0)).sum()), **terms)


def fit(args, training, validation):
    model = FrontierScorer().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best = -1.
    for epoch in range(args.epochs):
        model.train()
        for poses, scene, ego, labels, _, _ in training:
            logits = model.predict_logits(poses.to(args.device), scene.to(args.device), ego.to(args.device))
            loss = conditional_pdm_bce(logits, labels.to(args.device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        score = float(evaluate(model, validation, args.device)[:, 0].mean() * 100)
        print(f"epoch={epoch} val PDMS={score:.6f}", flush=True)
        if score > best:
            best = score
            selected = copy.deepcopy(model).cpu()
            metrics = dict(epoch=epoch, val_pdms=score)
    return selected, metrics


def export(source, scorer, metadata, target):
    """Package only the CRZR inference weights and the selected second-stage head."""
    model = DinoDriftAgent(DinoDriftConfig(), checkpoint_path=str(source))._model
    model.final_selector = scorer
    state = {"agent._model." + k: v for k, v in model.state_dict().items()}
    with target.open("xb") as stream:
        torch.save(dict(state_dict=state, frontier=metadata), stream)
    return DinoDriftAgent(DinoDriftConfig(), checkpoint_path=str(target)).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0:
        parser.error("Expected positive epochs and batch size, non-negative worker count")
    torch.manual_seed(args.seed)
    source, manifest_file = map(Path, args.ready_file.read_text().splitlines())
    root = manifest_file.parent
    manifest = json.loads(manifest_file.read_text())
    if manifest.get("format") != "frontier_recording_fp32":
        parser.error("Run scripts/data/prepare_dino_drift_frontier.sh before training")
    plan = json.loads((root / "plan.json").read_text())
    validate_manifest(manifest, plan)
    full = manifest["sources"]["full"]
    if source != root / full["checkpoint"] or file_digest(source) != full["sha256"]:
        raise ValueError("Deployment and validation must use the same CRZR checkpoint")
    arrays = {}
    for split, keys in split_keys(plan).items():
        paths = manifest["files"][split]
        arrays[split] = open_arrays(paths, len(keys))
        if {k: file_digest(p) for k, p in paths.items()} != manifest["sha256"][split]:
            raise ValueError(f"Changed {split} cache. Run scripts/data/prepare_dino_drift_frontier.sh to repair it")
    if args.dry_run:
        print(f"Verified {manifest_file}, {source}, {args.epochs} epochs, batch {args.batch_size}")
        return
    protocol = dict(manifest=file_digest(manifest_file), source=full["sha256"], seed=args.seed,
                    epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
                    loss="conditional_pdm_bce", selection="val_selected_pdms")
    target = args.output / "frontier.ckpt"
    if target.exists():
        raise FileExistsError(target)
    write_once(args.output / "protocol.json", protocol)
    rows = manifest["groups"]

    def loader(samples, training=False):
        dataset = RecordingDataset(arrays["train" if training else "val"], samples)
        return DataLoader(dataset, shuffle=training, drop_last=False,
                          batch_size=args.batch_size if training else 1, num_workers=args.workers)

    train = [row for name in fold_names(rows) for row in rows[name]["rows"]]
    scorer, metrics = fit(args, loader(train, True), loader(rows["val"]["rows"]))
    deployed = export(source, scorer, {**protocol, **metrics}, target)
    write_once(args.output / "frozen.json", dict(**protocol, **metrics, sha256=file_digest(target)))
    results = evaluate(deployed._model.final_selector, loader(rows["calibration"]["rows"]), args.device)
    report = paired_report(plan["calibration"], results)
    write_once(args.output / "calibration.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
