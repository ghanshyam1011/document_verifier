#!/usr/bin/env python3
"""
Single entry point for ID OCR project.
Usage:
  python run.py aadhaar --image path/to/aadhaar.jpg
  python run.py pan --image path/to/pan.jpg
  python run.py verify --aadhaar a.jpg --pan p.jpg [--voter v.jpg]
  python run.py aadhaar --image a.jpg --save-stages
"""

import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description="ID OCR Project — Aadhaar, PAN, Voter ID OCR and cross-verification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", help="Command")

    # aadhaar
    p_aadhaar = sub.add_parser("aadhaar", help="Run Aadhaar card OCR")
    p_aadhaar.add_argument("--image", required=True, help="Path to Aadhaar card image")
    p_aadhaar.add_argument("--save-stages", action="store_true", help="Save preprocessing stage images")
    p_aadhaar.add_argument("--debug", action="store_true", help="Debug output")

    # pan
    p_pan = sub.add_parser("pan", help="Run PAN card OCR")
    p_pan.add_argument("--image", required=True, help="Path to PAN card image")
    p_pan.add_argument("--save-stages", action="store_true", help="Save preprocessing stage images")
    p_pan.add_argument("--debug", action="store_true", help="Debug output")

    # verify
    p_verify = sub.add_parser("verify", help="Multi-document cross-verification")
    p_verify.add_argument("--aadhaar", default=None, help="Path to Aadhaar image")
    p_verify.add_argument("--pan", default=None, help="Path to PAN image")
    p_verify.add_argument("--voter", default=None, help="Path to Voter ID image")

    args = parser.parse_args()

    # Ensure we can import core (run from project root or with PYTHONPATH)
    root = os.path.dirname(os.path.abspath(__file__))
    if root not in sys.path:
        sys.path.insert(0, root)

    if args.command == "aadhaar":
        from core.aadhaar_ocr import main as aadhaar_main
        # Pass through: script expects sys.argv style; we set it
        sys.argv = ["aadhaar_ocr", "--image", args.image]
        if args.save_stages:
            sys.argv.append("--save-stages")
        if args.debug:
            sys.argv.append("--debug")
        aadhaar_main()
    elif args.command == "pan":
        from core.pan_ocr import main as pan_main
        sys.argv = ["pan_ocr", "--image", args.image]
        if args.save_stages:
            sys.argv.append("--save-stages")
        if args.debug:
            sys.argv.append("--debug")
        pan_main()
    elif args.command == "verify":
        from core.multi_doc_verifier import main as verify_main
        sys.argv = ["multi_doc_verifier"]
        if args.aadhaar:
            sys.argv.extend(["--aadhaar", args.aadhaar])
        if args.pan:
            sys.argv.extend(["--pan", args.pan])
        if args.voter:
            sys.argv.extend(["--voter", args.voter])
        verify_main()
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
