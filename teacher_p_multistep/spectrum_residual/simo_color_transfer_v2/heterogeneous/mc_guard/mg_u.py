from mg_stats import *
if __name__=='__main__':
    assert verify_stage('mgtrain')['updates']==1024
    main(sys.argv[1],['U'+p for p in PARTS],'Tune')
