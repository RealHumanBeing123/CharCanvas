import sys

if len(sys.argv) > 1:
    from charcanvas.cli import main
    sys.exit(main())
else:
    from charcanvas.ui import run
    sys.exit(run())
