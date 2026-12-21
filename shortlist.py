"""Repeat two finalists and the fixed sentence-only reference, with search scores only."""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

from export_scores import export
from prepare import ROOT

REFERENCE='full-0-42-w1'


def replications(finalists):
    if len(set(finalists))!=2:
        raise ValueError('provide two distinct finalists')
    parents=list(dict.fromkeys([REFERENCE,*finalists]))
    result=[]
    for name in parents:
        mode,depth,seed,w=name.split('-')
        if seed!='42' or mode not in ('full','masked','lora','random') or not w.startswith('w'):
            raise ValueError(name)
        for n in (17,73):
            result.append((name.replace('-42-',f'-{n}-'),[
                'encoder.py','--mode',mode,'--depth',depth,'--seed',str(n),'--weight',w[1:]]))
    return result


def run(finalists,destination):
    jobs=replications(finalists)
    lock=ROOT/'finalists.json.lock'
    if lock.exists() and json.loads(lock.read_text())!=finalists:
        raise ValueError('shortlist already locked')
    for name in [REFERENCE,*finalists]:
        if not (ROOT/(name+'.json')).exists():
            raise FileNotFoundError(name)
    lock.write_text(json.dumps(finalists))
    def worker(gpu):
        for name,args in jobs[gpu::2]:
            if all((ROOT/(name+ext)).is_file() for ext in ['.pt','.json','.npz']):
                print('Resume',name,flush=True)
                continue
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',
                     TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_PROGRESS_BARS='1')
            subprocess.run([sys.executable,'-u',*args],env=env,check=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(worker,[0,1]))
    export(destination)
    print('CONFIRMATION IDS',REFERENCE,*[n for n in finalists if n!=REFERENCE],
          *[n for n,_ in jobs],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    parser.add_argument('finalists',nargs=2)
    run(**vars(parser.parse_args()))
