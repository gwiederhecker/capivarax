import sys

from ..cli import main

sys.exit(main(["ui", *sys.argv[1:]]))
