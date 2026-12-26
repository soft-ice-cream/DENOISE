"""Expose bounded traceback locations in Actions annotations on failure."""
import runpy
import sys
import traceback
from pathlib import Path

sys.argv.pop(0)
try:
    runpy.run_path(sys.argv[0],run_name='__main__')
except Exception as exc:
    stack=traceback.extract_tb(exc.__traceback__)
    where=' / '.join(f'{Path(t.filename).name}:{t.lineno}' for t in stack[-9:])
    print('::error::'+where+' '+type(exc).__name__+' '+str(exc)[:250].replace('%','%25').replace('\n','%0A'))
    raise
