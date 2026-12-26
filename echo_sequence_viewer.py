"""Full sequence viewer: ordinary video, NIfTI and original CardiacUDC split ZIP."""
from pathlib import Path
import sys,argparse
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source');p.add_argument('--model');args=p.parse_args()
    from echo_ai.gui.sequence_viewer import run
    sys.exit(run(root,args.source,args.model))
