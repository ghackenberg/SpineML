import json, os, time, ctypes
from pathlib import Path

root = Path(__file__).resolve().parent / "rl_runs/study"

def tail(path, count):
    if not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 16384))
        return f.read().decode("utf8", "replace").splitlines()[-count:]

while True:
    s = json.loads((root / "status.json").read_text())
    task = s["task"]
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x100000, False, s["manager"])
    active = h and k.WaitForSingleObject(h, 0) == 258
    if h:
        k.CloseHandle(h)
    os.system("cls")
    print("SpineML    ", time.strftime("%H:%M:%S"), "   Aktualisierung alle 5 Sekunden")
    print("Steuerung:", "aktiv" if active else "inaktiv", "   Aufgabe:", task, "  Status:", s["state"])
    print("\nLetzte Meldungen")
    for suffix in (".log", ".err"):
        for line in tail(root / (task + suffix), 9 if suffix == ".log" else 2):
            print(line[:150])
    for row in tail(root / "resources.csv", 1):
        t, _, _, disk, ram, gpu, load, temp = row.split(",")
        print(f"\nMessung {t}   GPU {load}%   {gpu} MiB   {temp} C")
        print(f"Frei: RAM {ram} GiB   Laufwerk {disk} GiB")
    print("\nFenster schliessen beendet nur die Anzeige.")
    time.sleep(5)
