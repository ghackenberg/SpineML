"""Windows experiment queue. Restart with .venv\Scripts\python.exe study.py."""
import ctypes, json, msvcrt, os, re, shutil, subprocess, sys, time
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
root = Path("rl_runs/study")
root.mkdir(parents=True, exist_ok=True)
lock = (root / "queue.lock").open("a+b")
msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
model = "sources/examples/normal/example-5.py"
mc = "monte-carlo"
env = dict(os.environ, PYTHONIOENCODING="utf-8", SPINEML_WAIT_SECONDS="900")

def status(name, state, **data):
    row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), task=name, state=state,
               manager=os.getpid(), free_GiB=round(shutil.disk_usage(root).free/2**30,1), **data)
    print(row, flush=True)
    with (root/"events.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(row), file=f)
    tmp = root/"status.tmp"
    tmp.write_text(json.dumps(row,indent=2))
    tmp.replace(root/"status.json")

def space():
    if shutil.disk_usage(root).free < 45*2**30:
        status("queue","paused_low_disk")
        raise SystemExit(2)

def run(name, args, folder=None):
    space()
    start = time.monotonic()
    cmd = [sys.executable,"-u", *map(str,args)]
    with (root/(name+".log")).open("a",encoding="utf8") as log:
        print(cmd,file=log,flush=True)
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              env=env,encoding="utf8",errors="replace") as proc:
            status(name,"running",pid=proc.pid,wait_seconds=int(env["SPINEML_WAIT_SECONDS"]))
            for line in proc.stdout:
                print(line,end="",file=log,flush=True)
                hit = re.search(r"Trainingsstand gesichert: (\d+)/\d+ Episoden \(([^)]+)\)",line)
                if hit and folder:
                    n = int(hit[1])
                    status(name,"checkpoint",episodes=n,pid=proc.pid)
                    if n in (10,50,100,200,500,750):
                        src = folder/hit[2]
                        dst = folder/f"snapshot_{n}{src.suffix}"
                        shutil.copyfile(src,dst.with_suffix(".tmp"))
                        dst.with_suffix(".tmp").replace(dst)
                    if shutil.disk_usage(root).free < 45*2**30:
                        subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"])
                        space()
            rc = proc.wait()
    status(name,"failed" if rc else "finished",seconds=round(time.monotonic()-start),code=rc)
    return rc == 0

def train(name,algo,seed,pilot=False):
    if algo != mc:
        raise ValueError("Diese Studie trainiert nur Monte Carlo.")
    folder = root/name
    if (folder/"training_report.json").exists() and (folder/"model.pt").exists():
        return
    script = "sources/tools/train_rl_policy.py"
    args = [script,"--algorithm",algo,"--model",model,"--output",folder,
            "--episodes",10 if pilot else 1000,"--workers",2,"--seed",seed,
            "--train-seeds",*range(1,11 if pilot else 31),"--baseline-seeds",*range(31,33 if pilot else 41),
            "--evaluation-seeds",49,50,"--checkpoint-every",1 if pilot else 5]
    for attempt in range(2):
        if list(folder.glob("training_checkpoint.*")):
            args = [script,"--resume",folder]
        elif (folder/"manifest.json").exists() or attempt:
            break
        if run(name,args,folder):
            return
    status(name,"needs_review")
    raise SystemExit(1)

def main():
    if len(sys.argv)>1:
        pid=int(sys.argv[1])
        status("pilot_mc","running",pid=pid)
        handle=ctypes.windll.kernel32.OpenProcess(0x100000,False,pid)
        if handle:
            ctypes.windll.kernel32.WaitForSingleObject(handle,0xffffffff)
            ctypes.windll.kernel32.CloseHandle(handle)
    train("pilot_mc",mc,100,True)
    for algo in (mc,):
        folder=root.parent/"downloaded_weights"/(algo+"-testgewichte-20261215")
        marker=root/(algo+".done")
        if not marker.exists() and run("reference_"+algo,["sources/tools/evaluate_rl_policy.py",
            "--run-dir",folder,"--model",model,"--seeds",49,50,"--skip-comparisons"]):
            marker.touch()
    for seed in range(101,106):
        train(f"mc_{seed}",mc,seed)
    status("queue","finished")

if __name__=="__main__":
    main()
