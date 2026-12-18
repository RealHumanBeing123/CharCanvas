import sys

if len(sys.argv) > 1:
    from .cli import main
    sys.exit(main())
else:
    from .ui import run
    sys.exit(run())
