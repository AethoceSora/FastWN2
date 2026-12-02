"""Pack the released mesh adjacency into exact GPU attention tiles."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import sparse

QUERY_TILE = 64
KEY_TILE = 32


def aligned_order(xyz):
    """Recursively cut on the widest axis while keeping each query tile together."""

    def partition(indices):
        if len(indices) <= QUERY_TILE:
            return indices
        points = xyz[indices]
        axis = np.ptp(points, axis=0).argmax()
        cut = min(
            len(indices) - 1,
            max(QUERY_TILE, round(len(indices) / (2 * QUERY_TILE)) * QUERY_TILE),
        )
        indices = indices[np.argpartition(points[:, axis], cut)]
        return np.concatenate((partition(indices[:cut]), partition(indices[cut:])))

    return partition(np.arange(len(xyz)))


def pack_layout(adjacency, lat, lon):
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    xyz = np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    )
    order = aligned_order(xyz)
    n = len(order)
    adjacency = adjacency[order][:, order].tocsr()
    offsets = [0]
    columns = []
    masks = []
    for i in range(0, n, QUERY_TILE):
        rows = adjacency[i : i + QUERY_TILE]
        blocks, inverse = np.unique(rows.indices // KEY_TILE, return_inverse=True)
        mask = np.zeros((len(blocks), QUERY_TILE, KEY_TILE), dtype=bool)
        mask[
            inverse,
            np.repeat(np.arange(rows.shape[0]), np.diff(rows.indptr)),
            rows.indices % KEY_TILE,
        ] = True
        masks.append(np.packbits(mask, axis=2, bitorder="little"))
        columns.append(blocks)
        offsets.append(offsets[-1] + len(blocks))
    packed = np.concatenate(masks).view("<u4")
    return {
        "order": order,
        "inverse": np.argsort(order),
        "offsets": np.asarray(offsets, np.int32),
        "columns": np.concatenate(columns).astype(np.int32),
        "masks": packed,
    }


def fingerprint(assets):
    combined = hashlib.sha256(
        f"wn2-tiles-{QUERY_TILE}x{KEY_TILE}-aligned-u32-v1".encode()
    )
    for name in ("attention.npz", "coordinates.npz"):
        with (assets / name).open("rb") as f:
            combined.update(hashlib.file_digest(f, "sha256").digest())
    return combined.hexdigest()


def build(assets):
    with np.load(assets / "coordinates.npz") as coords:
        return pack_layout(
            sparse.load_npz(assets / "attention.npz"),
            coords["mesh_lat"],
            coords["mesh_lon"],
        )


def load_layout(assets):
    path = assets / "attention_aligned_u32.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["fingerprint"].item() == fingerprint(assets):
                return {
                    name: saved[name]
                    for name in ("order", "inverse", "offsets", "columns", "masks")
                }
    return build(assets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    assets = args.assets
    packed = build(assets)
    with NamedTemporaryFile(dir=assets, suffix=".npz", delete=False) as f:
        temp = Path(f.name)
        try:
            np.savez(f, fingerprint=fingerprint(assets), **packed)
            f.flush()
            temp.replace(assets / "attention_aligned_u32.npz")
        finally:
            temp.unlink(missing_ok=True)
