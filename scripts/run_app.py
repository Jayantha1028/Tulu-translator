#!/usr/bin/env python3
"""
Tulu Transliterator & ASR Speech Studio Launcher
Runs the local Web Transliterator & Speech Studio with Apple M4 MPS acceleration.
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from kannada_tigalari_converter.cli import launch_web

def main():
    port = int(os.environ.get("PORT", 9000))
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])
    launch_web(port=port)

if __name__ == "__main__":
    main()
