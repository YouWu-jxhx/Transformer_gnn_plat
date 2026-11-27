"""Allow python -m gridml as an alternative to the installed entry point."""

from .cli import main

raise SystemExit(main())
