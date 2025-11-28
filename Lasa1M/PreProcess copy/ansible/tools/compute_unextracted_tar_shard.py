#!/usr/bin/env python3
from __future__ import annotations

import os
import re
import sys
import json
from typing import List, Set, Dict


def list_tar_files(tar_dir: str) -> List[str]:
    try:
        names = os.listdir(tar_dir)
    except Exception:
        return []
    out: List[str] = []
    for n in names:
        # Accept .tar, .tar.gz, .tgz
        if n.endswith(".tar") or n.endswith(".tar.gz") or n.endswith(".tgz"):
            out.append(os.path.join(tar_dir, n))
    return sorted(out)


_TAR_ID_RE = re.compile(r"^ca1m-train-(\d+)\.(?:tar(?:\.gz)?|tgz)$")


def tar_id_from_path(path: str) -> str | None:
    base = os.path.basename(path)
    m = _TAR_ID_RE.match(base)
    if not m:
        return None
    return m.group(1)


def list_existing_ids(existing_dirs: List[str]) -> Set[str]:
    ids: Set[str] = set()
    for root in existing_dirs:
        if not root:
            continue
        try:
            for n in os.listdir(root):
                full = os.path.join(root, n)
                if os.path.isdir(full) and n.isdigit():
                    ids.add(n)
        except Exception:
            # Ignore non-existent or unreadable dirs
            pass
    return ids


def main(argv: List[str]) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Compute unextracted CA-1M tar shard for a host")
    p.add_argument("--tar_dir", required=True, help="Directory containing ca1m-train-*.tar[.gz]")
    p.add_argument("--existing_dirs", action="append", default=[], help="Existing scenes roots to skip (repeat)")
    p.add_argument("--host_index", type=int, default=0, help="0-based shard index of this host")
    p.add_argument("--total_hosts", type=int, default=1, help="Total number of hosts")
    args = p.parse_args(argv)

    tar_paths = list_tar_files(args.tar_dir)
    items: List[Dict[str, str]] = []
    for pth in tar_paths:
        tid = tar_id_from_path(pth)
        if tid is None:
            continue
        items.append({"path": pth, "id": tid})

    # Sort by numeric id for stable sharding
    items.sort(key=lambda x: int(x["id"]))

    existing = list_existing_ids(args.existing_dirs)

    # Filter out already extracted ids
    remaining = [it for it in items if it["id"] not in existing]

    # Shard by index
    total = max(1, int(args.total_hosts))
    idx = max(0, int(args.host_index))
    assigned = [it for i, it in enumerate(remaining) if (i % total) == idx]

    out = {
        "tar_dir": os.path.abspath(args.tar_dir),
        "total_tars": len(items),
        "existing_ids_count": len(existing),
        "remaining_count": len(remaining),
        "assigned_count": len(assigned),
        "assigned_paths": [it["path"] for it in assigned],
        "assigned_ids_sample": [it["id"] for it in assigned[:10]],
    }
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

