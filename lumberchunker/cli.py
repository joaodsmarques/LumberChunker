"""Installed command and python -m lumberchunker use the same entry point."""

import argparse
import json
from pathlib import Path
import sys

from . import __version__
from .core import Config, SegmentationError, is_demo, segment
from .documents import load_document
from .providers import PROVIDER_NAMES, make_provider
from .results import FORMATS, export_result


def main(argv=None):
    parser = argparse.ArgumentParser(description="LumberChunker — narrative segmentation")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Open the local browser interface; no dependencies required")
    serve.add_argument("--port", type=int, default=5050)
    serve.add_argument("--host", choices=["127.0.0.1", "0.0.0.0"], default="127.0.0.1",
                       help="0.0.0.0 has no login and exposes saved runs and server API keys; "
                            "use it only inside a container published to 127.0.0.1")
    serve.add_argument("--data-dir", type=Path, default=Path(".lumberchunker"))
    serve.add_argument("--open", action="store_true", help="Open a browser automatically")
    run = commands.add_parser("segment", help="Segment a local document")
    run.add_argument("input", type=Path)
    run.add_argument("--output", "-o", type=Path, required=True)
    run.add_argument("--provider", choices=PROVIDER_NAMES, default="demo")
    run.add_argument("--model", default="", help="Required for live providers; use a model available to your account")
    run.add_argument("--threshold", type=int, default=550)
    run.add_argument("--attempts", type=int, default=3)
    run.add_argument("--retry-delay", type=float, default=1)
    run.add_argument("--temperature", type=float, default=0.1)
    run.add_argument("--omit-temperature", action="store_true", help="For models that require provider defaults")
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--format", choices=FORMATS, default="json")
    validate = commands.add_parser("validate", help="Check input locally without any API calls")
    validate.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            from .web import serve as start_server
            start_server(args.host, args.port, args.data_dir, args.open)
            return 0
        document = load_document(args.input)
        if args.command == "validate":
            print(json.dumps({"paragraphs": len(document.paragraphs), "characters": len(document.text)}))
            return 0
        paths = [args.input.resolve(), args.output.resolve()]
        if args.checkpoint:
            paths.append(args.checkpoint.resolve())
        if len(set(paths)) != len(paths):
            raise ValueError("Input, output, and checkpoint must be different files.")
        if args.output.exists():
            raise ValueError("Output already exists; choose a new filename.")
        if args.checkpoint and args.checkpoint.exists() and not args.resume:
            raise ValueError("Checkpoint already exists; use --resume or a new filename.")
        provider = make_provider(args.provider, args.model)
        config = Config(args.threshold, args.attempts, args.retry_delay,
                        None if args.omit_temperature else args.temperature)
        def report(event):
            waiting = f" (waiting {event['wait']:g} s)" if event.get("wait") else ""
            print(f"{event['event']}: {event['processed']}/{event['total']} paragraphs{waiting}", file=sys.stderr)
        if is_demo(provider):
            print("OFFLINE DEMO: midpoint boundaries, not semantic model output.", file=sys.stderr)
        result = segment(document, provider, config, checkpoint=args.checkpoint, resume=args.resume, progress=report)
        output, _ = export_result(result, args.format)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as target:
            target.write(output)
        print(f"Saved {len(result['chunks'])} chunks to {args.output}")
        return 0
    except (OSError, ValueError, SegmentationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Resume using the same checkpoint and settings.", file=sys.stderr)
        return 130
