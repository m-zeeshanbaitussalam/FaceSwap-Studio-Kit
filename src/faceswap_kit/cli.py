"""Command-line entry point for FaceSwap Studio Kit."""
import argparse
import json
from pathlib import Path

from .hardware import build_commands, detect_hardware, recommend_profile
from .quality import audit_directory
from .report import write_reports


def main(argv=None):
    parser = argparse.ArgumentParser(description="Companion dataset & hardware toolkit for deepfakes/faceswap.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit", help="Score face dataset quality and detect near-duplicates.")
    p_audit.add_argument("folder", type=Path)
    p_audit.add_argument("--out", type=Path, default=Path("fs_kit_report"))
    p_audit.add_argument("--min-dim", type=int, default=256)
    p_audit.add_argument("--min-blur", type=float, default=60.0)
    p_audit.add_argument("--max-hamming", type=int, default=5)

    sub.add_parser("hardware", help="Detect CPU/GPU/VRAM and recommend FaceSwap training profile.")

    p_plan = sub.add_parser("plan", help="Generate ready-to-run extract/train/convert commands.")
    p_plan.add_argument("--src-a", required=True)
    p_plan.add_argument("--src-b", required=True)
    p_plan.add_argument("--model-dir", default="models/run1")
    p_plan.add_argument("--work-dir", default="workspace")

    args = parser.parse_args(argv)
    if args.cmd == "audit":
        report = audit_directory(args.folder, min_dim=args.min_dim, min_blur=args.min_blur, max_hamming=args.max_hamming)
        jp, hp = write_reports(report, args.out)
        summary = {k: v for k, v in report.items() if k not in ("frames", "duplicate_groups")}
        summary["reports"] = [str(jp), str(hp)]
        print(json.dumps(summary, indent=2))
    elif args.cmd == "hardware":
        hw = detect_hardware()
        print(json.dumps({"hardware": hw, "recommended": recommend_profile(hw)}, indent=2))
    elif args.cmd == "plan":
        hw = detect_hardware()
        prof = recommend_profile(hw)
        cmds = build_commands(args.src_a, args.src_b, args.model_dir, args.work_dir, prof)
        print(json.dumps({"profile": prof, "commands": cmds}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
