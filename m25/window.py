"""Wait for agreed availability and the original 85 percent idle start condition."""
import time
import os
import psutil
import shutil
from nano import ROOT,save
from retained_cost import bench


if __name__=="__main__":
    start,stop=(int(os.environ[k]) for k in ("M25_START_UTC","M25_STOP_UTC"))
    assert start<stop and stop-start<=600 and 0<stop-time.time()<=900
    time.sleep(max(0,start-time.time()))
    checks=[]
    while stop-time.time()>135:
        idle=psutil.cpu_times_percent(interval=5).idle
        ram=psutil.virtual_memory().available
        disk=shutil.disk_usage(ROOT).free
        checks.append([time.time(),idle,ram,disk])
        print("idle",checks[-1],flush=True)
        if idle>=85 and ram>=4*2**30 and disk>=8*2**30:
            break
    save(ROOT/"r2"/f"idle-{start}.json",checks)
    if checks and checks[-1][1]>=85 and checks[-1][2]>=4*2**30 and checks[-1][3]>=8*2**30 and stop-time.time()>125:
        bench()
    else:
        raise RuntimeError("Insufficient quiet time")
