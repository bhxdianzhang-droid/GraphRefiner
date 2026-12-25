from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DATASET_REGISTRY: Dict[str, Dict[str, Any]] = {
    "cora": {
        "hf_repo": "Heinz217/GraspLLM-Datasets",
        "files": ["cora/processed_data.pt"],
        "target_subdir": "benchmarks",
        "domain": "citation",
        "split": "official",
        "url": "https://huggingface.co/datasets/Heinz217/GraspLLM-Datasets",
    },
    "citeseer": {
        "hf_repo": "Heinz217/GraspLLM-Datasets",
        "files": ["citeseer/processed_data.pt"],
        "target_subdir": "benchmarks",
        "domain": "citation",
        "split": "official",
        "url": "https://huggingface.co/datasets/Heinz217/GraspLLM-Datasets",
    },
    "wikics": {
        "hf_repo": "Heinz217/GraspLLM-Datasets",
        "files": ["wikics/processed_data.pt"],
        "target_subdir": "benchmarks",
        "domain": "knowledge",
        "split": "official",
        "url": "https://huggingface.co/datasets/Heinz217/GraspLLM-Datasets",
    },
    "instagram": {
        "hf_repo": "Heinz217/GraspLLM-Datasets",
        "files": ["instagram/processed_data.pt"],
        "target_subdir": "benchmarks",
        "domain": "social",
        "split": "official",
        "url": "https://huggingface.co/datasets/Heinz217/GraspLLM-Datasets",
    },
    "ele-photo": {
        "hf_repo": "Heinz217/GraspLLM-Datasets",
        "files": ["photo/processed_data.pt"],
        "target_subdir": "benchmarks",
        "domain": "e-commerce",
        "split": "official",
        "url": "https://huggingface.co/datasets/Heinz217/GraspLLM-Datasets",
    },
    "pubmed": {
        "hf_repo": "Heinz217/GraspLLM-Datasets",
        "files": ["pubmed/processed_data.pt"],
        "target_subdir": "benchmarks",
        "domain": "citation",
        "split": "official",
        "url": "https://huggingface.co/datasets/Heinz217/GraspLLM-Datasets",
    },
    "history": {
        "hf_repo": "Heinz217/GraspLLM-Datasets",
        "files": ["history/processed_data.pt"],
        "target_subdir": "benchmarks",
        "domain": "e-commerce",
        "split": "official",
        "url": "https://huggingface.co/datasets/Heinz217/GraspLLM-Datasets",
    },
    "children": {
        "hf_repo": "Graph-COM/Text-Attributed-Graphs",
        "files": [
            "bookchild/processed_data.pt",
            "bookchild/raw_texts.pt",
            "bookchild/categories.csv",
        ],
        "target_subdir": "books",
        "domain": "e-commerce",
        "split": "official",
        "url": "https://huggingface.co/datasets/Graph-COM/Text-Attributed-Graphs",
    },
    "arxiv": {
        "hf_repo": "Heinz217/GraspLLM-Datasets",
        "files": ["ogbn-arxiv/processed_data.pt"],
        "target_subdir": "benchmarks",
        "domain": "citation",
        "split": "official",
        "url": "https://huggingface.co/datasets/Heinz217/GraspLLM-Datasets",
    },
}

DATASET_GROUPS: Dict[str, List[str]] = {
    "all": ["cora", "citeseer", "wikics", "instagram", "ele-photo", "pubmed", "history", "children", "arxiv"],
    "table1": ["pubmed", "arxiv", "cora", "citeseer", "wikics", "instagram", "ele-photo"],
    "table2": ["wikics", "ele-photo", "cora", "pubmed", "children", "history"],
    "table3": ["arxiv", "cora", "pubmed"],
}

DEFAULT_ENCODERS: List[str] = [
    "intfloat/e5-base-v2",
    "BAAI/bge-base-en-v1.5",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_hf_dataset(
    name: str,
    data_dir: Path,
    hf_endpoint: Optional[str] = None,
) -> Dict[str, Any]:
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{name}'. Supported: {sorted(DATASET_REGISTRY.keys())}")
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint

    from huggingface_hub import hf_hub_download

    spec = DATASET_REGISTRY[name]
    target_root = data_dir / spec["target_subdir"]
    target_root.mkdir(parents=True, exist_ok=True)
    downloaded: List[str] = []

    for rel_file in spec["files"]:
        local_dst = target_root / rel_file
        if not local_dst.exists():
            hf_hub_download(
                repo_id=spec["hf_repo"],
                repo_type="dataset",
                filename=rel_file,
                local_dir=str(target_root),
            )
        downloaded.append(str(local_dst))

    return {
        "dataset_key": name,
        "source_dataset": spec["hf_repo"],
        "source_file": spec["files"][0],
        "source_split": spec["split"],
        "source_url": spec["url"],
        "domain": spec["domain"],
        "local_files": downloaded,
    }


def export_sampled_nodes(
    name: str,
    data_dir: Path,
    output_dir: Path,
    max_samples: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    from graphrefiner.datasets import load_tag_dataset

    spec = DATASET_REGISTRY[name]
    ds = load_tag_dataset(name, data_root=data_dir)
    total = ds.num_nodes
    if max_samples <= 0 or max_samples >= total:
        indices = list(range(total))
    else:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(total), max_samples))

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_sample{len(indices)}" if max_samples > 0 else "_full"
    out_path = output_dir / f"{name}{suffix}.jsonl"

    lines: List[str] = []
    for idx in indices:
        lbl = int(ds.y[idx].item())
        lname = ds.class_names[lbl] if 0 <= lbl < len(ds.class_names) else str(lbl)
        row = {
            "source_dataset": spec["hf_repo"],
            "source_file": spec["files"][0],
            "source_split": spec["split"],
            "source_index": int(idx),
            "node_id": int(idx),
            "label_id": lbl,
            "label_name": lname,
            "text": ds.raw_texts[idx][:400],
        }
        lines.append(json.dumps(row, ensure_ascii=False))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "file": out_path.name,
        "source_dataset": spec["hf_repo"],
        "source_file": spec["files"][0],
        "source_split": spec["split"],
        "source_url": spec["url"],
        "domain": spec["domain"],
        "num_nodes_full": int(ds.num_nodes),
        "num_edges_full": int(ds.edge_index.size(1)),
        "num_classes": int(ds.num_classes),
        "sampled_nodes": int(len(indices)),
        "sampling_seed": int(seed),
        "sha256": _sha256_file(out_path),
        "class_names": list(ds.class_names),
    }


def download_encoders(
    ckpt_dir: Path,
    encoders: Optional[List[str]] = None,
    hf_endpoint: Optional[str] = None,
) -> List[str]:
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    from huggingface_hub import snapshot_download

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    for repo_id in encoders or DEFAULT_ENCODERS:
        local_name = repo_id.replace("/", "__")
        dst = ckpt_dir / local_name
        if not (dst / "config.json").exists():
            snapshot_download(repo_id=repo_id, local_dir=str(dst))
        saved.append(str(dst))
    return saved


def load_local_file(
    local_path: Path,
    max_samples: int = 0,
    seed: int = 42,
    split_name: str = "local",
) -> Dict[str, Any]:
    if not local_path.exists():
        raise FileNotFoundError(f"Local dataset file not found: {local_path}")

    suffix = local_path.suffix.lower()
    raw_rows: List[Dict[str, Any]] = []
    if suffix == ".jsonl":
        for line in local_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw_rows.append(json.loads(line))
    elif suffix == ".json":
        obj = json.loads(local_path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            raw_rows = obj
        elif isinstance(obj, dict) and "items" in obj:
            raw_rows = obj["items"]
        else:
            raise ValueError("JSON file must be a list of records or contain an 'items' list.")
    elif suffix == ".csv":
        with local_path.open("r", encoding="utf-8", newline="") as f:
            raw_rows = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported file extension '{suffix}'. Use .jsonl, .json, or .csv.")

    total = len(raw_rows)
    if max_samples <= 0 or max_samples >= total:
        indices = list(range(total))
    else:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(total), max_samples))

    records = [
        {
            "source_dataset": local_path.name,
            "source_split": split_name,
            "source_index": int(i),
            "record": raw_rows[i],
        }
        for i in indices
    ]
    return {
        "dataset_key": local_path.stem,
        "source_dataset": local_path.name,
        "source_split": split_name,
        "total_source_rows": total,
        "sampled_rows": len(records),
        "sampling_seed": seed,
        "items": records,
    }


def _resolve_targets(requested: List[str]) -> List[str]:
    targets: List[str] = []
    for item in requested:
        key = item.strip().lower()
        if key in DATASET_GROUPS:
            targets.extend(DATASET_GROUPS[key])
        elif key in DATASET_REGISTRY:
            targets.append(key)
        else:
            raise ValueError(f"Unknown dataset or group '{item}'.")
    return list(dict.fromkeys(targets))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="load_datasets.py")
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=sorted(list(DATASET_REGISTRY.keys()) + list(DATASET_GROUPS.keys())),
        default=None,
    )
    parser.add_argument("--local-file", type=Path, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/loaded"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf-endpoint", type=str, default=os.getenv("HF_ENDPOINT", ""))
    parser.add_argument("--download-encoders", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)

    if args.list:
        print(json.dumps({"datasets": DATASET_REGISTRY, "groups": DATASET_GROUPS}, indent=2))
        return 0

    if args.local_file is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        payload = load_local_file(
            args.local_file,
            max_samples=args.max_samples,
            seed=args.seed,
            split_name=args.split or "local",
        )
        out_path = args.output_dir / f"{payload['dataset_key']}.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] {payload['dataset_key']}: {payload['sampled_rows']}/{payload['total_source_rows']} -> {out_path}")
        return 0

    if not args.dataset and not args.download_encoders:
        parser.error("Specify --dataset, --local-file, --download-encoders, or --list.")

    endpoint = args.hf_endpoint.strip() or None

    if args.dataset:
        targets = _resolve_targets(args.dataset)
        manifest_datasets: Dict[str, Any] = {}
        for name in targets:
            info = download_hf_dataset(name, data_dir=args.data_dir, hf_endpoint=endpoint)
            print(f"[OK] Downloaded {name} from {info['source_dataset']} -> {info['local_files'][0]}", flush=True)
            if args.max_samples > 0:
                meta = export_sampled_nodes(
                    name,
                    data_dir=args.data_dir,
                    output_dir=args.output_dir,
                    max_samples=args.max_samples,
                    seed=args.seed,
                )
                manifest_datasets[name] = meta
                print(
                    f"[OK] Exported {meta['sampled_nodes']}/{meta['num_nodes_full']} nodes -> "
                    f"{args.output_dir / meta['file']}",
                    flush=True,
                )
            else:
                manifest_datasets[name] = info

        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output_dir / "manifest.json"
        manifest_payload = {
            "seed": args.seed,
            "max_samples": args.max_samples,
            "datasets": manifest_datasets,
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] Manifest written -> {manifest_path}", flush=True)

    if args.download_encoders:
        saved = download_encoders(args.ckpt_dir, hf_endpoint=endpoint)
        for s in saved:
            print(f"[OK] Encoder ready -> {s}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
