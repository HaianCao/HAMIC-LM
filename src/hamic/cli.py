"""Command-line interface: thin wrappers around the library API."""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import yaml

__all__ = ["main"]


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _expand(patterns: Sequence[str]) -> list[Path]:
    paths = sorted({Path(p) for pattern in patterns for p in glob.glob(pattern)})
    if not paths:
        raise SystemExit(f"No files match: {' '.join(patterns)}")
    return paths


def _texts(paths: Sequence[Path], limit: int | None = None) -> Iterator[str]:
    from hamic.data import read_jsonl

    count = 0
    for path in paths:
        for document in read_jsonl(path):
            if limit is not None and count >= limit:
                return
            count += 1
            yield document.text


def _cmd_probe(args: argparse.Namespace) -> int:
    from hamic.runtime import probe_runtime

    _print_json(probe_runtime(args.scratch))
    return 0


def _cmd_params(args: argparse.Namespace) -> int:
    from hamic.modeling import ModelPreset, parameter_report

    reports = [parameter_report(ModelPreset.from_yaml(p)).to_dict() for p in args.presets]
    _print_json(reports)
    return 0 if all(r["within_label"] for r in reports) else 1


def _build_source(item: dict[str, Any], exclude: Any = None) -> Any:
    from hamic.data import GroupedSource, HuggingFaceStreamSource, JsonlSource

    group = item.pop("group", None)
    if group is not None:
        if exclude is None:
            raise SystemExit("A grouped source needs `contamination` in the pipeline config")
        return GroupedSource(_build_source(item), exclude=exclude, **group)
    kind = item.pop("type")
    if kind == "huggingface":
        item["meta_fields"] = tuple(item.get("meta_fields", ("url", "title")))
        if item.get("data_files"):
            item["data_files"] = tuple(item["data_files"])
        return HuggingFaceStreamSource(**item)
    if kind == "jsonl":
        return JsonlSource(source_id=item["source_id"], paths=_expand(item["paths"]))
    raise SystemExit(f"Unknown source type: {kind}")


def _cmd_corpus_build(args: argparse.Namespace) -> int:
    from hamic.data import CorpusPipeline, DedupIndex, PipelineConfig, SourceRegistry
    from hamic.provenance import file_sha256

    with Path(args.sources).open(encoding="utf-8") as stream:
        source_items = yaml.safe_load(stream)["sources"]
    registry = SourceRegistry.from_yaml(args.registry)
    config = PipelineConfig.from_yaml(args.config) if args.config else None
    index = DedupIndex.load(args.dedup_index) if args.dedup_index else None
    base = None
    if args.base:
        if index is None:
            raise SystemExit("--base needs --dedup-index (the delta is deduplicated against it)")
        base_manifest = Path(args.base) / "manifest.json"
        base = {
            "corpus_version": json.loads(base_manifest.read_text(encoding="utf-8"))[
                "corpus_version"
            ],
            "manifest_sha256": file_sha256(base_manifest),
        }
        if base["corpus_version"] not in index.versions:
            raise SystemExit(f"The dedup index does not include {base['corpus_version']}")
    pipeline = CorpusPipeline(
        registry, workers=args.workers, config=config, dedup_index=index, base_corpus=base
    )
    exclude = None
    if config is not None and config.contamination is not None:
        from hamic.data import BenchmarkIndex

        # Rows of grouped (social-media) sources are short: exact match and 8-grams.
        exclude = BenchmarkIndex.from_file(config.contamination.benchmarks, ngram=8)
    result = pipeline.run(
        [_build_source(dict(item), exclude) for item in source_items], args.out, args.version
    )
    if index is not None:
        index.save(args.dedup_index, version=args.version)
    _print_json({"output": str(result.output_dir), "documents": result.counts})
    return 0


def _cmd_corpus_benchmark_texts(args: argparse.Namespace) -> int:
    import gzip
    import io

    from hamic.downstream import TASKS, load_task
    from hamic.downstream.tasks import task_texts
    from hamic.provenance import file_sha256

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    seen: set[str] = set()
    raw = gzip.GzipFile(filename=str(out), mode="wb", mtime=0)
    with io.TextIOWrapper(raw, encoding="utf-8") as stream:
        for name in sorted(TASKS):
            data = load_task(TASKS[name], cache_dir=args.cache_dir, vlsp_dir=args.vlsp_dir)
            for split, text in task_texts(data):
                if not text.strip() or text in seen:
                    continue
                seen.add(text)
                row = {"task": name, "split": split, "text": text}
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                counts[name] = counts.get(name, 0) + 1
    _print_json({"out": str(out), "texts": counts, "sha256": file_sha256(out)})
    return 0


def _cmd_corpus_index(args: argparse.Namespace) -> int:
    from hamic.data import DedupIndex, index_corpus

    target = Path(args.out)
    index = DedupIndex.load(target) if (target / "dedup_index.json").is_file() else DedupIndex()
    if args.version in index.versions:
        raise SystemExit(f"{args.version} is already in the index")
    added = index_corpus(args.corpus, index, args.version, workers=args.workers)
    manifest = index.save(target)
    _print_json({"added": added, **manifest})
    return 0


def _cmd_corpus_assemble(args: argparse.Namespace) -> int:
    from hamic.data import assemble_tokenized

    if bool(args.base) == bool(args.base_remote):
        raise SystemExit("Pass exactly one of --base (local) or --base-remote (published)")
    if args.base_remote:
        if not args.store:
            raise SystemExit("--base-remote needs --store")
        raw = _store(args.store).read_bytes(f"{args.base_remote}/tokenized_manifest.json")
        if raw is None:
            raise SystemExit(f"No tokenized manifest under {args.base_remote!r}")
        manifest = assemble_tokenized(
            None,
            args.delta,
            args.out,
            args.version,
            base_manifest=json.loads(raw.decode("utf-8")),
            base_prefix=args.base_remote,
        )
    else:
        manifest = assemble_tokenized(args.base, args.delta, args.out, args.version)
    splits = manifest["splits"]
    _print_json({"output": args.out, "tokens": {k: v["tokens"] for k, v in splits.items()}})
    return 0


def _cmd_corpus_tokenize(args: argparse.Namespace) -> int:
    from hamic.data import tokenize_corpus

    manifest = tokenize_corpus(
        args.corpus, args.tokenizer, args.out, shard_tokens=args.shard_tokens
    )
    _print_json(
        {
            "tokenizer": manifest["tokenizer"]["name"],
            "dtype": manifest["dtype"],
            "splits": {
                k: {"documents": v["documents"], "tokens": v["tokens"]}
                for k, v in manifest["splits"].items()
            },
        }
    )
    return 0


def _cmd_corpus_segment(args: argparse.Namespace) -> int:
    from hamic.text.segmentation import segment_sample

    manifest = segment_sample(args.sample, args.out, args.segmenter, workers=args.workers)
    _print_json(manifest["segmented"])
    return 0


def _cmd_corpus_proxy_build(args: argparse.Namespace) -> int:
    from hamic.data.proxy_pipeline import ProxyPlan, build_proxy, estimate

    plan = ProxyPlan.from_yaml(args.plan)
    if args.estimate:
        _print_json(estimate(plan))
        return 0
    _print_json(build_proxy(plan, max_chunks=args.max_chunks, merge=not args.no_merge))
    return 0


def _cmd_corpus_tokenize_samples(args: argparse.Namespace) -> int:
    from hamic.data import tokenize_samples

    manifest = tokenize_samples(
        args.sample, args.tokenizer, args.out, shard_tokens=args.shard_tokens
    )
    _print_json(
        {
            "tokenizer": manifest["tokenizer"]["name"],
            "splits": {
                key: {"documents": value["documents"], "tokens": value["tokens"]}
                for key, value in manifest["splits"].items()
            },
        }
    )
    return 0


def _default_prefix(directory: str) -> str:
    path = Path(directory).resolve()
    return f"tokenized/{path.parent.name}/{path.name}"


def _cmd_corpus_push(args: argparse.Namespace) -> int:
    from hamic.data import publish_tokenized

    prefix = args.prefix or _default_prefix(args.tokenized)
    count = publish_tokenized(args.tokenized, _store(args.store), prefix, args.copy_from)
    _print_json({"prefix": prefix, "files": count})
    return 0


def _cmd_corpus_pull(args: argparse.Namespace) -> int:
    from hamic.data import fetch_tokenized

    prefix = args.prefix or _default_prefix(args.out)
    corpus = fetch_tokenized(_store(args.store), prefix, args.out)
    splits = corpus.manifest["splits"]
    _print_json({"prefix": prefix, "tokens": {k: v["tokens"] for k, v in splits.items()}})
    return 0


def _cmd_corpus_annotate(args: argparse.Namespace) -> int:
    from hamic.data import annotate_sources

    manifest = annotate_sources(args.corpus, args.tokenized)
    _print_json({"tokenized": args.tokenized, "source_ids": manifest["source_ids"]})
    return 0


def _source_weights(items: Sequence[str]) -> dict[str, float]:
    """Parse repeated ``SOURCE=WEIGHT`` CLI values."""
    weights: dict[str, float] = {}
    for item in items:
        source, separator, value = item.partition("=")
        if not separator or not source:
            raise SystemExit(f"Invalid source weight {item!r}; expected SOURCE=WEIGHT")
        weights[source] = float(value)
    return weights


def _cmd_corpus_sample(args: argparse.Namespace) -> int:
    from hamic.data import sample_corpora

    manifest = sample_corpora(
        args.corpus,
        args.out,
        args.documents,
        seed=args.seed,
        source_weights=_source_weights(args.source_weight),
        shard_documents=args.shard_documents,
    )
    _print_json(
        {
            "output": args.out,
            "documents": manifest["documents"],
            "characters": manifest["characters"],
            "files": len(manifest["files"]),
            "sources": manifest["sources"],
        }
    )
    return 0


def _cmd_corpus_retokenize(args: argparse.Namespace) -> int:
    from hamic.data import retokenize_published

    result = retokenize_published(
        args.tokenized,
        _store(args.store),
        args.prefix,
        args.tokenizer,
        args.out,
        args.push_prefix,
        workers=args.workers,
        batch_size=args.batch_size,
        push_every=args.push_every,
        max_shards=args.max_shards,
        check_every=args.check_every,
    )
    summary = (
        {
            s: {k: v for k, v in info.items() if k != "shards"}
            for s, info in result["splits"].items()
        }
        if "splits" in result
        else result
    )
    _print_json({"output": args.out, "push_prefix": args.push_prefix, "splits": summary})
    return 0


def _cmd_corpus_sample_tokenized(args: argparse.Namespace) -> int:
    from hamic.data import sample_published_tokenized

    manifest = sample_published_tokenized(
        args.tokenized,
        _store(args.store),
        args.prefix,
        args.out,
        args.tokens,
        seed=args.seed,
        source_weights=_source_weights(args.source_weight),
        shard_documents=args.shard_documents,
        batch_size=args.batch_size,
        shard_indices=args.shard_index or None,
        split=args.split,
        lossy_ok=args.lossy_ok,
    )
    _print_json(
        {
            "output": args.out,
            "covered_tokens": manifest["selection"]["covered_tokens"],
            "documents": manifest["documents"],
            "files": len(manifest["files"]),
            "sources": manifest["sources"],
        }
    )
    return 0


def _cmd_tokenizer_train(args: argparse.Namespace) -> int:
    from hamic.tokenization import TokenizerKind, TokenizerSpec, export_tokenizer, train_tokenizer

    spec = TokenizerSpec.from_yaml(args.spec)
    corpus = _expand(args.corpus)
    tokenizer = train_tokenizer(spec, _texts(corpus, args.limit), show_progress=True)
    provenance = {"corpus_files": [p.as_posix() for p in corpus], "limit": args.limit}
    for kind in args.kind:
        export_tokenizer(tokenizer, spec, Path(args.out) / kind, TokenizerKind(kind), provenance)
    _print_json({"name": spec.name, "vocab_size": tokenizer.get_vocab_size(), "out": args.out})
    return 0


def _tokenizer_name(directory: Path) -> str:
    """Spec name from ``hamic_tokenizer.json``, else the directory name."""
    metadata = directory / "hamic_tokenizer.json"
    if metadata.is_file():
        return str(json.loads(metadata.read_text(encoding="utf-8"))["spec"]["name"])
    return directory.name


def _cmd_tokenizer_eval(args: argparse.Namespace) -> int:
    from tokenizers import Tokenizer

    from hamic.tokenization import TokenizerEvaluator, text_preparer_for

    tokenizer = Tokenizer.from_file(str(Path(args.tokenizer) / "tokenizer.json"))
    prepare = text_preparer_for(args.tokenizer) or (lambda text: text)
    report = TokenizerEvaluator(tokenizer, name=_tokenizer_name(Path(args.tokenizer))).run(
        prepare(text) for text in _texts(_expand(args.corpus), args.limit)
    )
    data = report.to_dict()
    if args.out:
        Path(args.out).write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    _print_json({k: v for k, v in data.items() if k != "probes"})
    return 0 if report.passed_hard_gates else 1


def _cmd_tokenizer_compare(args: argparse.Namespace) -> int:
    from hamic.tokenization import comparison_table

    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.reports]
    print(comparison_table(reports))
    return 0


def _store(spec: str) -> Any:
    from hamic.checkpoint import HuggingFaceObjectStore, LocalObjectStore

    kind, _, location = spec.partition(":")
    if kind == "local" and location:
        return LocalObjectStore(location)
    if kind in {"hf", "hf-dataset"} and location:
        repo_type = "dataset" if kind == "hf-dataset" else "model"
        return HuggingFaceObjectStore(location, repo_type=repo_type, private=True)
    raise SystemExit(
        "--store must be local:<dir>, hf:<namespace/repo> or hf-dataset:<namespace/repo>"
    )


def _cmd_drill(args: argparse.Namespace) -> int:
    from hamic.training import SmokeConfig, run_smoke

    result = run_smoke(
        _store(args.store),
        args.workdir,
        SmokeConfig(run_id=args.run_id, steps=args.steps),
        stop_after_step=args.stop_after,
    )
    _print_json(
        {
            "resumed_from_step": result.resumed_from_step,
            "final_step": result.final_step,
            "published_steps": result.published_steps,
            "losses": result.losses,
        }
    )
    return 0


def _cmd_branch(args: argparse.Namespace) -> int:
    from hamic.training.branch import branch_config

    trunk = yaml.safe_load(Path(args.trunk).read_text(encoding="utf-8"))
    run_id = args.run_id or f"{trunk['run_id']}-d{args.at_tokens / 1e9:g}b"
    config = branch_config(trunk, args.at_tokens, args.decay_share, run_id)
    header = (
        f"# Decay branch of {trunk['run_id']} at {args.at_tokens:.3g} tokens "
        f"(step {config['init_from_step']}), decay {args.decay_share:g} of the milestone.\n"
        "# Written by `hamic branch`.\n"
    )
    Path(args.out).write_text(
        header + yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    _print_json(
        {
            "out": args.out,
            **{k: config[k] for k in ("run_id", "init_from_step", "total_tokens", "decay_tokens")},
        }
    )
    return 0


def _cmd_queue(args: argparse.Namespace) -> int:
    from hamic.runtime.queue import QueueRun, run_session

    outcome = run_session(
        [QueueRun.from_yaml(path) for path in args.runs],
        _store(args.store),
        args.store,
        args.workdir,
        args.logs,
        owner=args.owner,
        session_hours=args.session_hours,
        gpus=args.gpus,
        reserve_hours=args.reserve_hours,
        min_hours=args.min_hours,
        seed_files=args.seed_files,
    )
    return 1 if outcome["failed"] else 0


def _cmd_train(args: argparse.Namespace) -> int:
    from hamic.training import PretrainConfig, Pretrainer

    config = PretrainConfig.from_yaml(args.config)
    # Session limits are operational (not in the identity): a launcher running several runs
    # in one Kaggle session gives each the time left in that session.
    limits = {
        key: value
        for key, value in (
            ("session_soft_hours", args.session_soft_hours),
            ("session_hard_hours", args.session_hard_hours),
        )
        if value is not None
    }
    if limits:
        config = dataclasses.replace(config, **limits)
    result = Pretrainer(config, _store(args.store), args.workdir).run(
        stop_after_steps=args.stop_after_steps
    )
    _print_json(
        {
            "status": result.status,
            "final_step": result.final_step,
            "total_steps": config.total_steps,
            "resumed_from_step": result.resumed_from_step,
            "published_steps": result.published_steps,
            "last_eval_loss": list(result.evaluations.values())[-1:] or None,
            "warnings": result.warnings,
        }
    )
    return 0 if result.status in {"completed", "paused", "already_complete"} else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hamic", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    probe = sub.add_parser("probe", help="describe the runtime (GPU, CUDA, versions)")
    probe.add_argument("--scratch", default=".")
    probe.set_defaults(func=_cmd_probe)

    params = sub.add_parser("params", help="count runtime parameters of model presets")
    params.add_argument("presets", nargs="+")
    params.set_defaults(func=_cmd_params)

    corpus = sub.add_parser("corpus", help="corpus pipeline").add_subparsers(
        dest="corpus_command", required=True
    )
    build = corpus.add_parser("build", help="clean, deduplicate and split sources")
    build.add_argument("--registry", required=True)
    build.add_argument("--sources", required=True)
    build.add_argument("--out", required=True)
    build.add_argument("--version", required=True)
    build.add_argument("--config", help="pipeline configuration YAML (defaults if omitted)")
    build.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 2),
        help="worker processes for normalize/PII/quality/MinHash (1 = serial)",
    )
    build.add_argument(
        "--dedup-index",
        help="persistent dedup index of earlier versions; the build writes a delta and "
        "extends the index",
    )
    build.add_argument("--base", help="previous corpus version this delta extends")
    build.set_defaults(func=_cmd_corpus_build)

    tokenize = corpus.add_parser("tokenize", help="write memory-mappable token shards")
    tokenize.add_argument("--corpus", required=True, help="frozen corpus directory")
    tokenize.add_argument("--tokenizer", required=True, help="directory with tokenizer.json")
    tokenize.add_argument("--out", required=True)
    tokenize.add_argument("--shard-tokens", type=int, default=50_000_000)
    tokenize.set_defaults(func=_cmd_corpus_tokenize)

    tokenize_sample = corpus.add_parser(
        "tokenize-samples", help="tokenize verified decoded sample manifests"
    )
    tokenize_sample.add_argument("--sample", nargs="+", required=True)
    tokenize_sample.add_argument("--tokenizer", required=True)
    tokenize_sample.add_argument("--out", required=True)
    tokenize_sample.add_argument("--shard-tokens", type=int, default=50_000_000)
    tokenize_sample.set_defaults(func=_cmd_corpus_tokenize_samples)

    segment = corpus.add_parser(
        "segment", help="copy a decoded sample with word-segmented text (tokenizer ablation)"
    )
    segment.add_argument("--sample", required=True, help="decoded sample directory")
    segment.add_argument("--out", required=True)
    segment.add_argument("--segmenter", required=True, choices=["vncorenlp", "underthesea"])
    segment.add_argument("--workers", type=int, default=4)
    segment.set_defaults(func=_cmd_corpus_segment)

    proxy = corpus.add_parser(
        "proxy-build", help="v2 proxy corpora: decode, segment and tokenize as a pipeline"
    )
    proxy.add_argument("--plan", required=True, help="YAML plan (configs/data/proxy-v2.yaml)")
    proxy.add_argument("--max-chunks", type=int, help="trial on the first N chunks")
    proxy.add_argument("--no-merge", action="store_true", help="leave per-chunk outputs")
    proxy.add_argument("--estimate", action="store_true", help="print the selection only")
    proxy.set_defaults(func=_cmd_corpus_proxy_build)

    store_help = "local:<dir>, hf:<namespace/repo> or hf-dataset:<namespace/repo>"
    prefix_help = "remote prefix (default: tokenized/<parent dir>/<dir>)"
    push = corpus.add_parser("push", help="upload tokenized shards to a store")
    push.add_argument("--tokenized", required=True, help="tokenized directory")
    push.add_argument("--store", required=True, help=store_help)
    push.add_argument("--prefix", help=prefix_help)
    push.add_argument(
        "--copy-from",
        help="published folder of the previous version; identical files are copied on the "
        "server instead of uploaded",
    )
    push.set_defaults(func=_cmd_corpus_push)

    texts = corpus.add_parser(
        "benchmark-texts", help="write every downstream task text (contamination removal)"
    )
    texts.add_argument("--out", required=True, help="output .jsonl.gz")
    texts.add_argument("--cache-dir", default="data/downstream-cache")
    texts.add_argument(
        "--vlsp-dir", help="folder of the official VLSP archives (default: data/downstream/vlsp)"
    )
    texts.set_defaults(func=_cmd_corpus_benchmark_texts)

    index = corpus.add_parser("index", help="add a frozen corpus to a persistent dedup index")
    index.add_argument("--corpus", required=True, help="frozen corpus directory")
    index.add_argument("--version", required=True, help="corpus version recorded in the index")
    index.add_argument("--out", required=True, help="index directory (created or extended)")
    index.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    index.set_defaults(func=_cmd_corpus_index)

    assemble = corpus.add_parser(
        "assemble", help="hard-link a complete tokenized version from base + delta"
    )
    assemble.add_argument("--base", help="previous complete tokenized version (local)")
    assemble.add_argument(
        "--base-remote",
        help="published folder of the previous version, e.g. tokenized/v0.4/t1-bbpe-20544; "
        "only the delta is written locally",
    )
    assemble.add_argument("--store", help=f"store of --base-remote ({store_help})")
    assemble.add_argument("--delta", required=True, help="tokenized delta")
    assemble.add_argument("--out", required=True, help="complete version to write")
    assemble.add_argument("--version", required=True, help="corpus version, e.g. v0.3")
    assemble.set_defaults(func=_cmd_corpus_assemble)

    pull = corpus.add_parser("pull", help="download and verify tokenized shards")
    pull.add_argument("--store", required=True, help=store_help)
    pull.add_argument("--out", required=True, help="local tokenized directory")
    pull.add_argument("--prefix", help=prefix_help)
    pull.set_defaults(func=_cmd_corpus_pull)

    annotate = corpus.add_parser(
        "annotate-sources",
        help="add per-document source ids to shards tokenized without them",
    )
    annotate.add_argument("--corpus", required=True, help="frozen corpus the shards came from")
    annotate.add_argument("--tokenized", required=True, help="tokenized directory to update")
    annotate.set_defaults(func=_cmd_corpus_annotate)

    sample = corpus.add_parser(
        "sample", help="deterministically sample train documents from corpus deltas"
    )
    sample.add_argument("--corpus", nargs="+", required=True, help="frozen base/delta dirs")
    sample.add_argument("--out", required=True, help="new sample directory")
    sample.add_argument(
        "--documents", type=int, required=True, help="expected documents before weighting"
    )
    sample.add_argument("--seed", default="hamic-tokenizer-sample-v1")
    sample.add_argument(
        "--source-weight",
        action="append",
        default=[],
        metavar="SOURCE=WEIGHT",
        help="multiply the selection probability for one source (repeatable)",
    )
    sample.add_argument("--shard-documents", type=int, default=50_000)
    sample.set_defaults(func=_cmd_corpus_sample)

    retok = corpus.add_parser(
        "retokenize",
        help="convert a published tokenized version to a new tokenizer, shard by shard",
    )
    retok.add_argument("--tokenized", required=True, help="local lightweight manifest dir")
    retok.add_argument("--store", required=True, help=store_help)
    retok.add_argument("--prefix", required=True, help="published folder to convert")
    retok.add_argument("--tokenizer", required=True, help="new tokenizer directory")
    retok.add_argument("--out", required=True, help="local working directory (resumable)")
    retok.add_argument("--push-prefix", required=True, help="published folder to write")
    retok.add_argument("--workers", type=int, default=4)
    retok.add_argument("--batch-size", type=int, default=512)
    retok.add_argument("--push-every", type=int, default=16, help="shards per Hub commit")
    retok.add_argument("--max-shards", type=int, help="trial: stop after this many shards")
    retok.add_argument(
        "--check-every", type=int, default=50, help="old-tokenizer round-trip every n-th doc"
    )
    retok.set_defaults(func=_cmd_corpus_retokenize)

    sample_tokens = corpus.add_parser(
        "sample-tokenized",
        help="decode and round-trip-check distributed published token shards",
    )
    sample_tokens.add_argument("--tokenized", required=True, help="local lightweight manifest")
    sample_tokens.add_argument("--store", required=True, help=store_help)
    sample_tokens.add_argument("--prefix", required=True, help="current published folder")
    sample_tokens.add_argument("--out", required=True, help="new decoded sample directory")
    sample_tokens.add_argument("--tokens", type=int, required=True, help="approximate coverage")
    sample_tokens.add_argument("--seed", default="hamic-tokenizer-shards-v1")
    sample_tokens.add_argument(
        "--source-weight", action="append", default=[], metavar="SOURCE=WEIGHT"
    )
    sample_tokens.add_argument("--shard-documents", type=int, default=50_000)
    sample_tokens.add_argument("--batch-size", type=int, default=256)
    sample_tokens.add_argument("--split", choices=["train", "validation", "test"], default="train")
    sample_tokens.add_argument(
        "--shard-index",
        action="append",
        type=int,
        default=[],
        help="decode this exact split-shard index instead of quantiles (repeatable)",
    )
    sample_tokens.add_argument(
        "--lossy-ok",
        action="store_true",
        help="count (not fail on) documents whose decoded text re-encodes differently",
    )
    sample_tokens.set_defaults(func=_cmd_corpus_sample_tokenized)

    tok = sub.add_parser("tokenizer", help="tokenizer training and evaluation").add_subparsers(
        dest="tokenizer_command", required=True
    )
    train = tok.add_parser("train", help="train and export a tokenizer")
    train.add_argument("--spec", required=True)
    train.add_argument("--corpus", nargs="+", required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--kind", nargs="+", default=["encoder", "decoder"])
    train.add_argument("--limit", type=int)
    train.set_defaults(func=_cmd_tokenizer_train)

    evaluate = tok.add_parser("eval", help="run the acceptance suite")
    evaluate.add_argument("--tokenizer", required=True)
    evaluate.add_argument("--corpus", nargs="+", required=True)
    evaluate.add_argument("--out")
    evaluate.add_argument("--limit", type=int, default=5000)
    evaluate.set_defaults(func=_cmd_tokenizer_eval)

    compare = tok.add_parser("compare", help="print a Markdown comparison of eval reports")
    compare.add_argument("reports", nargs="+")
    compare.set_defaults(func=_cmd_tokenizer_compare)

    train = sub.add_parser("train", help="pretrain (or resume) a model from a run config")
    train.add_argument("--config", required=True, help="pretraining config YAML")
    train.add_argument("--store", required=True, help="local:<dir> or hf:<namespace/repo>")
    train.add_argument("--workdir", required=True, help="local scratch directory")
    train.add_argument("--stop-after-steps", type=int, help="drill: stop without a checkpoint")
    train.add_argument(
        "--session-soft-hours", type=float, help="override: stop taking steps after this long"
    )
    train.add_argument("--session-hard-hours", type=float, help="override: hard session limit")
    train.set_defaults(func=_cmd_train)

    branch = sub.add_parser(
        "branch", help="write the config of a decay branch cut from a trunk checkpoint"
    )
    branch.add_argument("--trunk", required=True, help="trunk pretraining config YAML")
    branch.add_argument("--at-tokens", type=float, required=True, help="milestone, e.g. 1e9")
    branch.add_argument(
        "--decay-share", type=float, default=0.2, help="decay length / milestone tokens"
    )
    branch.add_argument("--run-id", help="default: <trunk run id>-d<milestone>")
    branch.add_argument("--out", required=True, help="branch config YAML to write")
    branch.set_defaults(func=_cmd_branch)

    queue = sub.add_parser(
        "queue", help="train a list of runs in one time-limited session (Kaggle, Colab)"
    )
    queue.add_argument("--runs", nargs="+", required=True, help="configs in priority order")
    queue.add_argument("--store", required=True, help="local:<dir> or hf:<namespace/repo>")
    queue.add_argument("--workdir", required=True, help="local scratch directory")
    queue.add_argument("--logs", required=True, help="per-run log directory")
    queue.add_argument("--owner", required=True, help="lease owner, e.g. kaggle or colab")
    queue.add_argument("--session-hours", type=float, required=True, help="time left now")
    queue.add_argument("--gpus", type=int, default=1, help="one worker per GPU")
    queue.add_argument("--reserve-hours", type=float, default=0.6)
    queue.add_argument("--min-hours", type=float, default=1.0)
    queue.add_argument("--seed-files", nargs="*", default=[], help="copied into each workdir")
    queue.set_defaults(func=_cmd_queue)

    drill = sub.add_parser("drill", help="checkpoint/strict-resume recovery drill")
    drill.add_argument("--store", required=True, help="local:<dir> or hf:<namespace/repo>")
    drill.add_argument("--workdir", required=True)
    drill.add_argument("--run-id", default="smoke")
    drill.add_argument("--steps", type=int, default=12)
    drill.add_argument("--stop-after", type=int)
    drill.set_defaults(func=_cmd_drill)

    evaluate = sub.add_parser(
        "eval-mlm",
        help="score published MLM checkpoints under token, span and PMI masking views",
    )
    evaluate.add_argument("--store", required=True, help="store holding runs/<run_id>/")
    evaluate.add_argument("--runs", nargs="+", required=True, help="run ids to score")
    evaluate.add_argument(
        "--tokenized", help="validation shards (default: the first run's tokenized directory)"
    )
    evaluate.add_argument("--views", nargs="+", default=["token", "span", "pmi"])
    evaluate.add_argument("--rate", type=float, default=0.15, help="mask rate of every view")
    evaluate.add_argument("--sequences", type=int, default=512, help="validation rows")
    evaluate.add_argument("--batch-size", type=int, default=16)
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--workdir", default=".hamic-eval", help="PMI pair cache")
    evaluate.add_argument("--out", help="write results as JSON")
    evaluate.set_defaults(func=_cmd_eval_mlm)

    downstream = sub.add_parser(
        "downstream", help="fine-tune a published encoder on the Vietnamese task suite"
    )
    downstream.add_argument("--store", required=True, help="store holding runs/<run_id>/")
    downstream.add_argument("--run", required=True, help="run id of the encoder")
    downstream.add_argument(
        "--tokenizer", required=True, help="tokenizer.json of the run (e.g. its tokenized dir)"
    )
    downstream.add_argument("--tasks", nargs="+", help="task names (default: all)")
    downstream.add_argument(
        "--vlsp-dir", help="folder of the official VLSP archives (default: data/downstream/vlsp)"
    )
    downstream.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="autocast dtype (auto: bf16 where native, fp16 on T4/V100)",
    )
    downstream.add_argument("--learning-rates", nargs="+", type=float, default=[2e-5, 5e-5])
    downstream.add_argument("--seeds", nargs="+", type=int, default=[10, 42, 100])
    downstream.add_argument("--max-epochs", type=int, default=10)
    downstream.add_argument("--batch-size", type=int, default=32)
    downstream.add_argument("--device", default="auto")
    downstream.add_argument("--workdir", default=".hamic-downstream")
    downstream.add_argument("--out", help="write results as JSON")
    downstream.set_defaults(func=_cmd_downstream)
    return parser


def _cmd_eval_mlm(args: argparse.Namespace) -> int:
    import torch

    from hamic.data import TokenizedCorpus
    from hamic.training.evaluate import evaluate_views, load_published_model, masking_views

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    store = _store(args.store)
    results: dict[str, Any] = {}
    corpus = None
    views = None
    for run_id in args.runs:
        published = load_published_model(store, run_id, device=device)
        if corpus is None:
            corpus = TokenizedCorpus(args.tokenized or published.config.tokenized)
            views = masking_views(
                corpus, published.preset, rate=args.rate, cache_dir=args.workdir, views=args.views
            )
        assert views is not None
        losses = evaluate_views(
            published, corpus, views, args.sequences, args.batch_size, device=device
        )
        results[run_id] = {"step": published.step, **losses}
        _print_json({run_id: results[run_id]})
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


def _cmd_downstream(args: argparse.Namespace) -> int:
    import torch

    from hamic.downstream import (
        TASKS,
        FinetuneConfig,
        build_tokenizer,
        load_task,
        run_task,
        save_for_finetuning,
    )
    from hamic.training.evaluate import load_published_model

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    names = args.tasks or list(TASKS)
    unknown = sorted(set(names) - set(TASKS))
    if unknown:
        raise SystemExit(f"Unknown tasks: {unknown}")
    workdir = Path(args.workdir)
    published = load_published_model(_store(args.store), args.run, device="cpu")
    model_dir = save_for_finetuning(published.model, workdir / "models" / args.run)
    from hamic.tokenization import tokenizer_spec_data

    tokenizer = build_tokenizer(args.tokenizer)
    tokenizer_spec = tokenizer_spec_data(args.tokenizer)
    cfg = FinetuneConfig(
        prepare_text=tokenizer_spec.get("pipeline", "hamic") != "generic",
        text_version=int(tokenizer_spec.get("text_version", 1)),
        learning_rates=tuple(args.learning_rates),
        seeds=tuple(args.seeds),
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        device=device,
        precision=args.precision,
    )
    results = {"run": args.run, "step": published.step, "tasks": {}}
    for name in names:
        data = load_task(TASKS[name], cache_dir=str(workdir / "datasets"), vlsp_dir=args.vlsp_dir)
        result = run_task(
            model_dir, data, tokenizer, cfg, log=lambda line: print(line, flush=True)
        )
        results["tasks"][name] = result.to_dict()
        _print_json({name: {"mean": result.mean, "std": result.std, "metric": result.metric}})
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``hamic`` command."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = _parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
