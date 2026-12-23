#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""支持 python -m scripts.plain_draft 调用。"""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
