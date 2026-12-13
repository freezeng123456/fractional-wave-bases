"""Supply the missing Path symbol to the frozen parent launcher."""
from pathlib import Path
import bench84
bench84.Path=Path
if __name__=='__main__':bench84.main()
