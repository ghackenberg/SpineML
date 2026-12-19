"""Record machine-wide usage while the study manager is alive."""
import csv, ctypes, datetime, json, shutil, subprocess
from pathlib import Path

root = Path(__file__).resolve().parent / "rl_runs/study"
def read():
    return json.loads((root/"status.json").read_text())

manager = read()["manager"]
kernel = ctypes.windll.kernel32
handle = kernel.OpenProcess(0x100000, False, manager)
if not handle:
    raise SystemExit("Manager unavailable")
with (root/"resources.csv").open("a",newline="") as stream:
    writer = csv.writer(stream)
    if not stream.tell():
        writer.writerow(["time","task","state","free_disk_GiB","free_RAM_GiB","GPU_MiB","GPU_percent","GPU_C"])
    while kernel.WaitForSingleObject(handle,0)==258:
        info=read()
        mem=(ctypes.c_ulonglong*8)()
        mem[0]=64
        kernel.GlobalMemoryStatusEx(mem)
        try:
            gpu=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits"],text=True,timeout=10).splitlines()[0].split(", ")
        except (OSError,subprocess.SubprocessError,IndexError):
            gpu=[""]*3
        writer.writerow([datetime.datetime.now().isoformat(timespec="seconds"),info["task"],info["state"],
            round(shutil.disk_usage(root).free/2**30,2),round(mem[2]/2**30,2),*gpu])
        stream.flush()
        kernel.WaitForSingleObject(handle,60000)
kernel.CloseHandle(handle)
