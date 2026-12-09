"""Optional FP32 teacher scene memory alongside each sample's serialized four-view pixels."""
import argparse
from functools import lru_cache
import hashlib
from pathlib import Path
import pickle
import zlib

import torch
from torch.utils.data import DataLoader, Dataset

from .image_codec import load_pickle_gz, write_pickle_gz_atomic


@lru_cache(maxsize=4)
def _checkpoint_digest(path, mtime_ns, size):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def scene_filename(config):
    path = Path(config.teacher_checkpoint_path).resolve()
    stat = path.stat()
    digest = _checkpoint_digest(path, stat.st_mtime_ns, stat.st_size)
    width, height = config.image_size
    # v1: clean cached RGB F0/B0/L0/R0, released teacher normalization and 16 tokens per camera.
    return f"dino_drift_scene_v1_{config.teacher_type}_{width}x{height}_{digest}.gz"


def read_scene(pixel_path, filename):
    path = pixel_path.with_name(filename)
    if not path.is_file():
        return None
    try:
        data = load_pickle_gz(path)
        source = pixel_path.stat()
        if not isinstance(data, dict) or data.get("pixel_stamp") != (source.st_size, source.st_mtime_ns):
            return None
        tokens = data.get("teacher_scene_tokens")
        if (isinstance(tokens, torch.Tensor) and tokens.shape == (64, 256)
                and tokens.dtype == torch.float32 and tokens.device.type == "cpu" and tokens.isfinite().all()):
            return tokens
    except (OSError, EOFError, pickle.UnpicklingError, RuntimeError, ValueError, zlib.error):
        pass
    return None


class _PixelsToEncode(Dataset):
    def __init__(self, paths, filename):
        self.paths = paths
        self.filename = filename

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        if read_scene(path, self.filename) is not None:
            return None
        stat = path.stat()
        image = load_pickle_gz(path)["image"]
        return path, (stat.st_size, stat.st_mtime_ns), image


def _uncached_batch(rows):
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    paths, stamps, pixels = zip(*rows)
    return paths, stamps, torch.stack(pixels)


@torch.inference_mode()
def main():
    from .dino_drift_config import DinoDriftConfig
    from .dino_drift_features import DinoDriftFeatureBuilder
    from .image_encoder.dinov2_lora import reference_state
    from .teacher_adapter import teacher_vision

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-size", nargs=2, type=int, default=(1148, 672), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--limit", type=int, help="Process the first N sorted sample paths")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Expected a positive batch size/limit and non-negative worker count")
    cfg = DinoDriftConfig(teacher_checkpoint_path=args.checkpoint, image_size=tuple(args.image_size))
    name = scene_filename(cfg)
    pixels = DinoDriftFeatureBuilder(cfg).get_unique_name() + ".gz"
    paths = sorted(args.cache.glob(f"*/*/{pixels}"))[:args.limit]
    if not paths:
        parser.error(f"No */*/{pixels} in {args.cache}")
    loader = DataLoader(_PixelsToEncode(paths, name), batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=_uncached_batch)
    vision = None
    device = torch.device(args.device)
    processed = written = 0
    print(f"{len(paths)} samples | {name} | {device}", flush=True)
    for batch in loader:
        if batch is not None:
            if vision is None:
                vision = teacher_vision(cfg)
                vision.load_reference(reference_state(args.checkpoint), args.checkpoint)
                vision = vision.requires_grad_(False).eval().to(device)
            files, stamps, images = batch
            with torch.autocast(device.type, enabled=False):
                scene = vision(images.to(device)).cpu()
            if scene.shape != (len(files), 64, 256) or scene.dtype != torch.float32 or not scene.isfinite().all():
                raise ValueError(f"Invalid teacher scene tokens for {files}")
            for path, stamp, tokens in zip(files, stamps, scene):
                write_pickle_gz_atomic(path.with_name(name), {"teacher_scene_tokens": tokens.clone(),
                                                              "pixel_stamp": stamp})
            written += len(files)
        previous = processed
        processed = min(len(paths), processed + args.batch_size)
        if processed == len(paths) or processed // 250 != previous // 250:
            print(f"{processed}/{len(paths)} | wrote {written} | reused {processed-written}", flush=True)


if __name__ == "__main__":
    main()
