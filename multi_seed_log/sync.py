"""Pull small logs over SSH, validate locally, then publish complete pairs only. Run from Windows."""
import argparse
import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

from progress import ROOT, RESULTS, WORK, TRACK, check, matrix, report

# Only objects produced by this experiment are eligible for synchronization.
SNAPSHOT = r"""
import time,os,json,base64,zlib,hashlib
from pathlib import Path
runs=Path('out/a100/runs')
files={}
for p in sorted(runs.glob('*')):
    if p.is_symlink() or not p.is_file():continue
    if p.suffix=='.pt' and time.time()-p.stat().st_mtime>45:
        files[p.name]=p.stat().st_size
    if p.suffix in ('.env','.exit','.log','.start','.jsonl') and p.stat().st_size<8000000:
        if p.suffix=='.jsonl' and (p.with_suffix('.exit').is_file() and p.stem in SKIP):continue
        files[p.name]=base64.b64encode(p.read_bytes()).decode()
for p in Path('data').glob('*/contexts.json'):
    if not p.is_symlink() and p.stat().st_size<10000:
        files['ctx-'+p.parent.name]=base64.b64encode(p.read_bytes()).decode()
print(base64.b64encode(zlib.compress(json.dumps(files).encode(),3)).decode())
"""


def save(p, data):
    if p.exists() and p.read_bytes() == data:
        return
    temp = p.with_suffix(p.suffix+".download")
    temp.write_bytes(data)
    temp.replace(p)


def fetch(args):
    ssh = ["ssh", "-o", "ForwardAgent=no", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", args.host]
    command = 'test "$(hostname)" = ' + shlex.quote(args.machine) + ' && cd /workspace/Hermit && '
    jobs = matrix()
    done = {n for n in jobs.values() if (RESULTS/(n+'.jsonl')).exists() and (RESULTS/(n+'.log')).exists()}
    data = ("SKIP="+repr(sorted(done))+"\n"+SNAPSHOT).encode()
    result = subprocess.run(ssh+[command+"python3 -"],input=data,stdout=subprocess.PIPE,check=True,timeout=100)
    obj = json.loads(zlib.decompress(base64.b64decode(result.stdout)))
    WORK.mkdir(parents=True,exist_ok=True)
    RESULTS.mkdir(parents=True,exist_ok=True)
    ctx=RESULTS.parent/"contexts"
    ctx.mkdir(exist_ok=True)
    for model in ["Qwen3-4B","Qwen2.5-7B-Instruct","Llama-3.1-8B-Instruct"]:
        if "ctx-"+model in obj:
            save(ctx/(model+".json"),base64.b64decode(obj["ctx-"+model]))
    for (p,e,d),n in jobs.items():
        if n in done:continue
        for ext in [".start",".env",".log",".jsonl",".exit"]:
            if n+ext in obj: save(WORK/(n+ext),base64.b64decode(obj[n+ext]))
        status=WORK/(n+".exit")
        if status.exists() and status.read_text().startswith("0 "):
            try:
                check(WORK,n,d,e)
                for ext in [".jsonl",".log"]:
                    save(RESULTS/(n+ext),(WORK/(n+ext)).read_bytes())
                print("Verified",n,flush=True)
            except Exception as err:
                print("Validation pending",n,str(err),flush=True)
    report()
    if not args.checkpoints:return
    for n in jobs.values():
        for step in (2000,1000,500):
            key=f"{n}_dW{step}.pt"
            path=WORK/key
            if key not in obj or path.exists() or not 0 < obj[key] < 3_000_000_000:continue
            src="out/a100/runs/"+key
            tmp=path.with_suffix(".pt.download")
            if tmp.exists() and tmp.stat().st_size>=obj[key]:tmp.unlink()
            offset=tmp.stat().st_size if tmp.exists() else 0
            print("Checkpoint",key,offset,obj[key],flush=True)
            with tmp.open("ab") as f:
                subprocess.run(ssh+[command+f"tail -c +{offset+1} {src}"],stdout=f,check=True,timeout=1800)
            with tmp.open("rb") as f:
                sha=hashlib.file_digest(f,"sha256").hexdigest()
            expected=subprocess.check_output(ssh+[command+"sha256sum "+src],timeout=120).decode().split()[0]
            if sha!=expected or tmp.stat().st_size!=obj[key]:
                raise ValueError("Checkpoint hash/size mismatch "+key)
            tmp.replace(path)
            path.with_suffix(".pt.sha256").write_text(sha+"\n")
            print("Saved checkpoint",key,sha,flush=True)
    report()


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("machine")
    ap.add_argument("--checkpoints",action="store_true")
    ap.add_argument("--until",help="stop polling at this ISO-8601 UTC timestamp")
    ap.add_argument("--interval",type=int,default=90)
    args=ap.parse_args()
    stop=datetime.fromisoformat(args.until).timestamp() if args.until else 0
    while True:
        print(datetime.now(timezone.utc).isoformat(timespec="seconds"),flush=True)
        try:
            fetch(args)
        except Exception as ex:
            print(type(ex).__name__,str(ex)[:500],flush=True)
            if not stop:raise
        if not stop or time.time()>=stop:break
        time.sleep(min(args.interval,max(0,stop-time.time())))
