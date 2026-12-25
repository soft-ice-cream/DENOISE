from published_frequency import *
from summarize_frame import main
if __name__=='__main__':
    name=sys.argv[1];d=D/'xhframe';out=D/name
    main(name)
    reference_tables(d,out,load(d,'scores'))
    known=get(out/'OK.json')
    for k in ['updates','files','code']:known.pop(k)
    finish(out,**known,external_frequencies=freq)
