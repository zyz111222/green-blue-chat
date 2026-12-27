#!/usr/bin/env python3
"""Compatibility wrapper for the fixed 128K warmup entry point."""
import argparse, subprocess, sys
parser = argparse.ArgumentParser()
parser.add_argument('stage', choices=('warm128', 'warm16'))
args = parser.parse_args()
if args.stage != 'warm128':
    raise SystemExit('The green-128k1k package only warms the 128K target. warm16 was removed from the active flow.')
raise SystemExit(subprocess.call([sys.executable, '/runner/warm_direct.py', '--role', 'both', '--rounds', '2']))
