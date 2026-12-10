# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""A stand-in for the model process in plant tests: speaks stepper.py's protocol with made-up
numbers (beta falls with amplitude, cortical rate follows the drive), no NEURON.

    python fake_driver.py [--misbehave none|crash|hang|spin|stall|wrong-amp|bad-k|error] [--at K] --fds IN,OUT
"""
import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--fds", required=True)
ap.add_argument("--misbehave", default="none")
ap.add_argument("--at", type=int, default=2)
ap.add_argument("--pidfile", default=None)
a = ap.parse_args()
fd_in, fd_out = (int(x) for x in a.fds.split(","))
rd, wr = os.fdopen(fd_in, "r"), os.fdopen(fd_out, "w", buffering=1)
if a.pidfile:
    with open(a.pidfile, "w") as fh:
        fh.write(str(os.getpid()))


def send(m):
    wr.write(json.dumps(m) + "\n")
    wr.flush()


send({"type": "hello", "protocol": 1, "pid": os.getpid(), "call0_ms": 8020.0, "fs_hz": 2000.0})
k, amp, bias, delivered = 0, 0.0, 0.245, None
while True:
    if a.misbehave == "crash" and k == a.at:
        sys.exit(7)
    if a.misbehave == "hang" and k == a.at:
        time.sleep(3600)
    if a.misbehave == "spin" and k == a.at:
        while True:
            pass
    if a.misbehave == "stall" and k == a.at:
        time.sleep(3)  # silent for 3 s, then carries on and sends this obs late
    if a.misbehave == "error" and k == a.at:
        send({"type": "error", "message": "fake failure"})
        sys.exit(2)
    lfp = [0.0] * 4039 if k == 0 else [float(k) + i / 100.0 for i in range(40)]
    send({"type": "obs", "k": k if not (a.misbehave == "bad-k" and k == a.at) else k + 5,
          "t_s": round(0.02 * k, 9), "sim_t_ms": 8019.99 + 20 * k, "beta_arv": 2e-4 / (1.0 + amp),
          "lfp_mV": lfp, "cortical_rate_pps": 26.0 if bias > 0.24 else 14.0, "drive": None, "bias_nA": bias,
          "delivered": delivered})
    line = rd.readline()
    if not line:
        sys.exit(3)
    cmd = json.loads(line)
    if cmd["type"] == "stop":
        sys.exit(0)
    amp = float(cmd["amplitude_mA"])
    if cmd.get("drive") is not None:
        bias = 0.245 if cmd["drive"] == "high" else 0.2
    t0 = 0.02 * k
    onsets = [round(t0 + i / 130.0, 8) for i in range(3)] if amp > 0 else []
    shown = amp + 0.5 if a.misbehave == "wrong-amp" and k + 1 == a.at else amp
    delivered = {"amplitude_mA": shown, "onsets_s": onsets, "widths_ms": [0.06] * len(onsets), "gpe_entrained": 0}
    k += 1
