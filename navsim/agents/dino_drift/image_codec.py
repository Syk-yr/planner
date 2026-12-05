"""Lightweight four-view cache codecs with zero nuplan/rasterio dependencies."""
import gzip
import io
import pickle
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from PIL import Image, WebPImagePlugin  # noqa: F401 - bind PIL._webp before any GDAL/rasterio import

WEBP_LOSSLESS_METHOD = 4
PACKED_CODECS = ("webp_lossless", "jpeg95", "jpeg92")


def encode_four_view_image(image: torch.Tensor, codec: str):
    """Encode uint8 [4, 3, H, W] RGB pixels into four per-view compressed byte buffers."""
    if not isinstance(image, torch.Tensor) or image.dtype != torch.uint8 or image.ndim != 4 or image.shape[:2] != (4, 3):
        raise ValueError("Expected uint8 four-camera tensor [4, 3, H, W]")
    cpu_image = image.detach().cpu()
    if codec == "webp_lossless":
        blobs = []
        for view in cpu_image:
            rgb = view.permute(1, 2, 0).contiguous().numpy()
            buf = io.BytesIO()
            Image.fromarray(rgb, mode="RGB").save(buf, format="WEBP", lossless=True, method=WEBP_LOSSLESS_METHOD)
            blobs.append(buf.getvalue())
        return tuple(blobs)
    if codec in ("jpeg95", "jpeg92"):
        quality = int(codec.removeprefix("jpeg"))
        try:
            from torchvision.io import encode_jpeg
            return tuple(encode_jpeg(view.contiguous(), quality=quality).numpy().tobytes() for view in cpu_image)
        except Exception:
            blobs = []
            for view in cpu_image:
                rgb = view.permute(1, 2, 0).contiguous().numpy()
                buf = io.BytesIO()
                Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
                blobs.append(buf.getvalue())
            return tuple(blobs)
    raise ValueError(f"Unsupported packed image_cache_codec: {codec!r}")


def _decode_cached_views(codec: str, blobs) -> torch.Tensor:
    """Unpickle hook: decode four compressed camera views back into contiguous uint8 [4, 3, H, W]."""
    if len(blobs) != 4:
        raise ValueError(f"Expected 4 encoded camera views, got {len(blobs)}")
    if codec in ("jpeg95", "jpeg92"):
        try:
            from torchvision.io import decode_jpeg
            views = [decode_jpeg(torch.frombuffer(bytearray(blob), dtype=torch.uint8)) for blob in blobs]
            out = torch.stack(views)
            if out.dtype == torch.uint8 and out.ndim == 4 and out.shape[:2] == (4, 3):
                return out
        except Exception:
            pass
    views = []
    for blob in blobs:
        with Image.open(io.BytesIO(blob)) as im:
            if im.mode != "RGB":
                im = im.convert("RGB")
            views.append(torch.from_numpy(np.array(im, dtype=np.uint8, copy=True)).permute(2, 0, 1))
    return torch.stack(views)


class _CachedImageTensor(torch.Tensor):
    """Behaves like a plain uint8 [4, 3, H, W] tensor in memory; pickles as compressed per-view bytes."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, codec: str, blobs=None):
        obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
        obj._codec = codec
        obj._blobs = blobs
        return obj

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        def _unwrap(value):
            if isinstance(value, cls):
                return value.as_subclass(torch.Tensor)
            if isinstance(value, (list, tuple)):
                return type(value)(_unwrap(v) for v in value)
            if isinstance(value, dict):
                return {k: _unwrap(v) for k, v in value.items()}
            return value

        return func(*_unwrap(args), **_unwrap(kwargs))

    def __reduce_ex__(self, protocol):
        if self._blobs is None:
            self._blobs = encode_four_view_image(self.as_subclass(torch.Tensor), self._codec)
        return (_decode_cached_views, (self._codec, self._blobs))


def pack_cached_image(image: torch.Tensor, codec: str, blobs=None) -> torch.Tensor:
    plain = image.as_subclass(torch.Tensor) if isinstance(image, _CachedImageTensor) else image
    if not isinstance(plain, torch.Tensor) or plain.dtype != torch.uint8 or plain.ndim != 4 or plain.shape[:2] != (4, 3):
        raise ValueError("Expected uint8 four-camera tensor [4, 3, H, W]")
    if codec == "raw":
        return plain.contiguous()
    if codec not in PACKED_CODECS:
        raise ValueError(f"Unsupported image_cache_codec: {codec!r}")
    return _CachedImageTensor(plain.contiguous(), codec, blobs=blobs)


def peek_cached_image_codec(path: Path) -> str:
    """Inspect the pickle header of a feature .gz without decoding the four camera images."""
    with gzip.open(path, "rb") as fp:
        head = fp.read(4096)
    if not head:
        raise EOFError(f"Empty gzip cache file: {path}")
    if b"_decode_cached_views" in head:
        for codec in PACKED_CODECS:
            if codec.encode("ascii") in head:
                return codec
        return "packed_unknown"
    return "raw"


def load_pickle_gz(path: Path) -> dict:
    """Load a gzipped pickle dictionary without importing SceneLoader/nuplan."""
    with gzip.open(path, "rb") as fp:
        return pickle.load(fp)


def write_pickle_gz_atomic(path: Path, data: dict) -> None:
    """Write a .gz cache atomically; uses stored gzip blocks for already-compressed image payloads."""
    compresslevel = 0 if isinstance(data.get("image"), _CachedImageTensor) else 1
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        with gzip.open(temporary, "wb", compresslevel=compresslevel) as fp:
            pickle.dump(data, fp, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
