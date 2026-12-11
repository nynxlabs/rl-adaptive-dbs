# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""A stand-in for the model process in plant tests: speaks stepper.py's protocol with made-up
numbers (beta falls with amplitude, cortical rate follows the drive), no NEURON.

    python fake_driver.py [--misbehave none|crash|hang|spin|stall|wrong-amp|bad-k|error|diverge|ckpt-fail] [--at K]
                          [--resume DIR] --fds IN,OUT

A ``cmd`` with ``"checkpoint": DIR`` makes it write DIR/model.json (its state after that call) and
DIR/neuron.bin, then answer with a ``checkpoint`` message before the next obs. ``--resume DIR``
starts from such a folder: the hello says ``resumed_from_call``, and the loop goes on from the
call after the saved one. ``--misbehave diverge`` (resumed runs only) perturbs the first resumed
obs's beta ARV by 1e-12; ``--misbehave ckpt-fail`` answers every checkpoint request with an error.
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
ap.add_argument("--resume", default=None)
a = ap.parse_args()
fd_in, fd_out = (int(x) for x in a.fds.split(","))
rd, wr = os.fdopen(fd_in, "r"), os.fdopen(fd_out, "w", buffering=1)
if a.pidfile:
    with open(a.pidfile, "w") as fh:
        fh.write(str(os.getpid()))


def send(m):
    wr.write(json.dumps(m) + "\n")
    wr.flush()


RESUME = None
if a.resume is not None:
    with open(os.path.join(a.resume, "model.json")) as fh:
        RESUME = json.load(fh)
hello = {"type": "hello", "protocol": 1, "pid": os.getpid(), "call0_ms": 8020.0, "fs_hz": 2000.0}
if RESUME is not None:
    hello["resumed_from_call"] = RESUME["k"]
send(hello)
if RESUME is None:
    k, amp, bias, delivered = 0, 0.0, 0.245, None
else:
    k, amp, bias, delivered = RESUME["k"] + 1, RESUME["amp"], RESUME["bias"], RESUME["delivered"]
first_resumed_obs = RESUME is not None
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
    beta = 2e-4 / (1.0 + amp)
    if a.misbehave == "diverge" and first_resumed_obs:
        beta += 1e-12
    first_resumed_obs = False
    send({"type": "obs", "k": k if not (a.misbehave == "bad-k" and k == a.at) else k + 5,
          "t_s": round(0.02 * k, 9), "sim_t_ms": 8019.99 + 20 * k, "beta_arv": beta,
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
    if cmd.get("checkpoint") is not None and a.misbehave == "ckpt-fail":
        send({"type": "checkpoint", "k": k, "path": cmd["checkpoint"], "error": "OSError: no space left on device"})
    elif cmd.get("checkpoint") is not None:
        ckdir = cmd["checkpoint"]
        os.makedirs(ckdir, exist_ok=True)
        with open(os.path.join(ckdir, "model.json"), "w") as fh:
            json.dump({"format": "fake-driver-checkpoint/1", "k": k, "amp": amp, "bias": bias,
                       "delivered": delivered}, fh)
        with open(os.path.join(ckdir, "neuron.bin"), "wb") as fh:
            fh.write(b"fake neuron state\n")
        send({"type": "checkpoint", "k": k, "path": ckdir,
              "files": {"model.json": os.path.getsize(os.path.join(ckdir, "model.json")),
                        "neuron.bin": os.path.getsize(os.path.join(ckdir, "neuron.bin"))},
              "save_s": 0.0, "sim_t_ms": 8019.99 + 20 * k})
    k += 1
