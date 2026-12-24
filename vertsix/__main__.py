"""vertsix sample, vertsix link, vertsix app."""
import argparse
import sys

import vertsix


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="vertsix", description="Samples of the six-vertex model.")
    p.add_argument("--version", action="version", version=vertsix.__version__)
    todo = p.add_subparsers(dest="do", required=True, metavar="{sample,link,app}")

    s = todo.add_parser("sample", help="draw samples with domain walls")
    s.add_argument("n", type=int, help="size")
    how = s.add_mutually_exclusive_group()
    how.add_argument("--delta", type=float, help="Delta; 1/2 if neither it nor c is given")
    how.add_argument("--c", type=float)
    s.add_argument("--a", type=float, default=1.0)
    s.add_argument("--b", type=float, default=1.0)
    s.add_argument("--seed", type=int)
    s.add_argument("--count", type=int, help="so many, to a .npy file")
    s.add_argument("--approximate", action="store_true",
                   help="fast and near the right law, NOT exact")

    k = todo.add_parser("link", help="draw what a link of the page names")
    k.add_argument("link")
    for q in (s, k):
        q.add_argument("-o", "--output", help=".png, .npy, or .txt for a table")

    a = todo.add_parser("app", help="the page in your browser, without the network")
    a.add_argument("link", nargs="?", help="a link to open in it")
    a.add_argument("--port", type=int, default=0)
    a.add_argument("--no-browser", action="store_true", help="only say where it is")
    args = p.parse_args(argv)

    try:
        if args.do == "app":
            from ._serve import run
            run(args.port, args.link, not args.no_browser)
            return 0
        if args.do == "link":
            got = vertsix.from_link(args.link)
        else:
            which = dict(a=args.a, b=args.b, c=args.c, seed=args.seed,
                         delta=args.delta if args.delta is not None or args.c is not None
                         else .5, approximate=args.approximate)
            got = (vertsix.sample(args.n, **which) if args.count is None
                   else vertsix.samples(args.n, args.count, **which))
        return show(got, args.output)
    except (ValueError, RuntimeError, OSError) as e:
        print(f"vertsix: {e}", file=sys.stderr)
        return 1


def show(got, output):
    import numpy as np
    one = isinstance(got, vertsix.Sample)
    if output and not one:
        if not output.lower().endswith(".npy"):
            raise ValueError("several samples go to a .npy file")
        np.save(output, got.heights if isinstance(got, vertsix.Samples)
                else np.array([g.heights for g in got]))
    elif output:
        got.save(output)
    print(got)
    if one:
        print("vertices:", ", ".join(f"{k} {v}" for k, v in got.counts.items()))
    if getattr(got, "link", None):
        print(got.link)
    if output:
        print(f"saved to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
