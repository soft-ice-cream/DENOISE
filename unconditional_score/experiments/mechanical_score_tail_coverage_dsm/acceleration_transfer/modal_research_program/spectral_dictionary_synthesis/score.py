"""Reuse the frozen R1 evaluation for all five waveform outputs."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from spectral_context_pilot import evaluate as ev
ev.HERE=HERE
ev.ARMS=("raw","C","initial","rotated","physical")
ev.CONTRASTS=[(a,b) for i,b in enumerate(ev.ARMS) for a in ev.ARMS[:i]]
if __name__=="__main__":
    ev.main()
