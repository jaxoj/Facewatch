"""Command-line entry point for Vigil configuration and watchlist operations."""
from __future__ import annotations

import argparse
import logging
import sys

from vigil.config import CameraConfig, ConfigError, load_config


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vigil")
    p.add_argument("--config", help="YAML config file")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="start monitoring")
    run.add_argument("--camera", action="append", default=[],
                     help="camera URI; repeat for several (overrides cameras in the config)")
    run.add_argument("--no-display", action="store_true")

    en = sub.add_parser("enroll", help="add a person to the watchlist")
    en.add_argument("--id", required=True)
    en.add_argument("--name", required=True)
    en.add_argument("--force", action="store_true",
                    help="overwrite an existing entry with the same id")
    en.add_argument("images", nargs="+")

    sub.add_parser("list", help="list watchlist entries")
    rm = sub.add_parser("remove", help="remove a watchlist entry")
    rm.add_argument("id")

    en_v = sub.add_parser("enroll-voice", help="add a voiceprint to the watchlist")
    en_v.add_argument("--id", required=True)
    en_v.add_argument("--name", required=True)
    en_v.add_argument("--force", action="store_true")
    en_v.add_argument("wavs", nargs="+")

    sub.add_parser("list-voices")
    rm_v = sub.add_parser("remove-voice")
    rm_v.add_argument("id")

    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _dispatch(args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _dispatch(args) -> int:
    cfg = load_config(args.config)
    logging.basicConfig(
        level=cfg.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    from vigil.bootstrap import build_manager, build_repository
    from vigil.face.enrollment import EnrollmentError

    try:
        if args.cmd == "run":
            if args.camera:
                cfg.cameras = [CameraConfig(f"cam-{i}", uri) for i, uri in enumerate(args.camera)]
            if args.no_display:
                cfg.display = False
            cfg.validate()
            build_manager(cfg).run()
        elif args.cmd == "enroll":
            from vigil.face.analyzer import InsightFaceAnalyzer
            from vigil.face.enrollment import Enroller

            entry = Enroller(
                InsightFaceAnalyzer(cfg.analyzer),
                build_repository(cfg),
                model_name=cfg.analyzer.model_name,
            ).enroll(args.id, args.name, args.images, force=args.force)
            print(f"Enrolled {entry.name} ({entry.id}) from {len(args.images)} image(s)")
        elif args.cmd == "list":
            for e in build_repository(cfg).list_all():
                tag = f" [{e.model}]" if e.model else ""
                print(f"{e.id}\t{e.name}{tag}")
        elif args.cmd == "remove":
            print("Removed" if build_repository(cfg).remove(args.id) else "Not found")
    except (ConfigError, EnrollmentError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0