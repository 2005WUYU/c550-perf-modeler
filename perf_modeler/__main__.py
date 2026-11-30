"""支持 python3 -m perf_modeler 直接调用。"""

import sys
from .cli import main

if __name__ == "__main__":
    sys.exit(main())
