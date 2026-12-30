"""Dependency-light entry point. Torch is provided by the target accelerator environment."""

import argparse

from . import bundle, doctor, eval, quantize, serve
from .integrations import lightx2v


def main(argv=None):
    parser = argparse.ArgumentParser(prog="magi2-kit")
    from . import __version__

    parser.add_argument("--version", action="version", version="magi2-kit " + __version__)
    sub = parser.add_subparsers(required=True)
    for name, module in [
        ("doctor", doctor),
        ("quantize", quantize),
        ("infer", lightx2v),
        ("serve", serve),
        ("eval", eval),
        ("bundle", bundle),
    ]:
        cmd = sub.add_parser(name, help=module.__doc__)
        module.add_arguments(cmd)
        cmd.set_defaults(handler=module.run)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
