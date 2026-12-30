"""Runs every model, disorder and seed with two workers on each of two GPUs.

Usage: python queue_deep.py            (transfer and within)
       python queue_deep.py matched    (size-matched transfer)"""

import sys, subprocess, threading, queue, os

Q = queue.Queue()
PY = sys.executable
X = sys.argv[1:]
os.makedirs("log", exist_ok=True)
for s in (0, 1, 2):
    for m in ("EEGNet", "Conformer", "LaBraM", "Medformer"):
        for t in ("pd", "dep", "sz", "ad"):
            Q.put((m, t, s))


def run_job(gpu):
    while True:
        try:
            m, t, s = Q.get_nowait()
        except queue.Empty:
            return
        for _ in range(3):
            with open(f"log/{m}_{t}_{s}{''.join(X)}.log", "a") as f:
                r = subprocess.run(
                    [PY, "-W", "ignore", "deep.py", str(gpu), m, t, str(s), *X], stdout=f, stderr=subprocess.STDOUT
                ).returncode
            if r == 0:
                break
        print(m, t, s, "GPU", gpu, "exit code", r, flush=True)


T = [threading.Thread(target=run_job, args=(g,)) for g in (0, 1, 0, 1)]
[a.start() for a in T]
[a.join() for a in T]
print("DONE ALL", flush=True)
