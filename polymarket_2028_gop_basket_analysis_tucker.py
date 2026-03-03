#!/usr/bin/env python3

import sys

import polymarket_2028_gop_basket_analysis as base


def main() -> int:
    if "Tucker Carlson" not in base.STRICT_REPUBLICANS:
        base.STRICT_REPUBLICANS.append("Tucker Carlson")

    argv = sys.argv[1:]
    if "--output-stem" not in argv:
        argv = [*argv, "--output-stem", "gop_basket_tucker"]

    sys.argv = [sys.argv[0], *argv]
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
