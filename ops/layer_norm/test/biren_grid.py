"""Regression for non-power-of-two row/column launch counts in SUPA."""
import itertools,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ops.layer_norm.kernel.api import initialize_device
from ops.layer_norm.test.kernel_level import check_case,TOLERANCES


def main():
    initialize_device('supa');records=[]
    for rows,n,dtype in itertools.product((17,31,33,51),(32,768,1025),TOLERANCES):
        records.append(check_case((rows,n),(n,),dtype,42,device='supa'))
    print(json.dumps({'status':'PASS','check':'biren_grid_stride','cases':len(records),'records':records}),flush=True)


if __name__=='__main__':main()
