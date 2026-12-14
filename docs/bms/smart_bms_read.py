#!/usr/bin/env python3
"""Read-only UART reader for Shenzhen Smart Li-ion BMS (e.g. ZBL48V40A TC4-13S).

Protocol recovered from the maker's PC software (PC_software.exe, .NET, decompiled):

  Frame (ASCII):  ':' ADDR CMD VER LEN DATA CHK '~'
    ADDR  2 hex chars   BMS address (PC tool default 1)
    CMD   2 hex chars   0x02 info, 0x09 firmware version, 0x22 pack SN, 0x01 read params
                        (0x05 write params, 0x11 bootloader, 0x19 password: NOT used here)
    VER   2 hex chars   protocol version (0x52 = 82 or 0x53 = 83; tool sends 0 until it knows)
    LEN   4 hex chars   14 + len(DATA)
    DATA  ASCII         the PC tool sends the CID string from config.ini ("bms")
    CHK   2 hex chars   (sum of ASCII bytes between ':' and CHK) & 0xFF, then XOR 0xFF
  Reply to CMD n has CMD = n | 0x80. Serial: 9600 8N1.

Usage:  pip install pyserial
        python smart_bms_read.py COM5            (Windows)   or /dev/ttyUSB0 (Linux)
        python smart_bms_read.py COM5 --loop 2   (poll every 2 s, Ctrl+C to stop)
        python smart_bms_read.py --selftest      (check the parser offline)

This script never sends write, password or bootloader commands.
"""
import argparse
import sys
import time

CMD_PARAMS, CMD_INFO, CMD_VERSION, CMD_SN = 0x01, 0x02, 0x09, 0x22

VSTA = ["Cell over-charge prot", "Cell over-discharge prot", "Pack over-charge prot",
        "Pack over-discharge prot", "Cell high-voltage alarm", "Cell low-voltage alarm",
        "Pack high-voltage alarm", "Pack low-voltage alarm", "Voltage-difference prot",
        "Broken balance wire prot", "Low-voltage charging prot", "Voltage-difference alarm",
        "Deep over-discharge alarm"]
CSTA = ["Charging", "Discharging", "Charge over-current prot", "Short-circuit prot",
        "Discharge over-current prot I", "Discharge over-current prot II",
        "Charge over-current alarm", "Discharge over-current alarm"]
TSTA = ["High-temp charge prot", "Low-temp charge prot", "High-temp discharge prot",
        "Low-temp discharge prot", "Ambient high-temp prot", "Ambient low-temp prot",
        "MOSFET high-temp prot", "MOSFET low-temp prot", "Battery high-temp alarm",
        "Battery low-temp alarm", "Ambient high-temp alarm", "Ambient low-temp alarm",
        "MOSFET high-temp alarm", "MOSFET low-temp alarm"]
FETSTA = ["Discharge FET on", "Charge FET on", "Discharge allowed", "Charge allowed",
          "Discharge FET damaged", "Charge FET damaged"]


def checksum(body: str) -> str:
    return "%02X" % ((sum(body.encode("ascii")) & 0xFF) ^ 0xFF)


def build(addr: int, cmd: int, ver: int, data: str) -> bytes:
    body = "%02X%02X%02X%04X%s" % (addr, cmd, ver, 14 + len(data), data)
    return (":" + body + checksum(body) + "~").encode("ascii")


def check(frame: str, cmd: int) -> None:
    if not (frame.startswith(":") and frame.endswith("~")):
        raise ValueError("bad frame delimiters: %r" % frame)
    if frame[3:5] != "%02X" % (cmd | 0x80):
        raise ValueError("unexpected reply command %s" % frame[3:5])
    if frame[-3:-1] != checksum(frame[1:-3]):
        raise ValueError("checksum mismatch")


def bits(value, names):
    return [n for i, n in enumerate(names) if value >> i & 1]


def parse_info(frame: str) -> dict:
    check(frame, CMD_INFO)
    p = 1
    def take(n):
        nonlocal p
        v = int(frame[p:p + n], 16)
        p += n
        return v
    d = {"addr": take(2), "cmd": take(2), "ver": take(2), "len": take(4)}
    v83 = d["ver"] == 83
    if d["ver"] not in (82, 83):
        raise ValueError("unknown protocol version %d" % d["ver"])
    if v83:
        d["run_time"] = take(8)
    else:
        p += 14  # skipped by the PC tool for v82
    take(4)  # pack voltage field; the PC tool recomputes it from the cells
    n = take(2)
    d["cells_mV"] = [take(4) for _ in range(n)]
    chg, dsg = take(4), take(4)
    d["current_A"] = -dsg / 100.0 if dsg else chg / 100.0  # + charge, - discharge
    n = take(2)
    d["temps_C"] = [take(2) - 40 for _ in range(n)]
    d["vstate"], d["cstate"], d["tstate"], d["alarm"] = take(4), take(4), take(4), take(4)
    d["fetstate"] = take(2)
    w = 8 if v83 else 4
    for k in ("vov_flags", "vuv_flags", "vhigh_flags", "vlow_flags", "balance_flags"):
        d[k] = take(w)
    d["discharge_cycles"], d["charge_cycles"] = take(4), take(4)
    d["soc_pct"] = take(2)
    d["cap_now_Ah"], d["cap_full_Ah"] = take(4) / 10.0, take(4) / 10.0
    if v83:
        d["time_to_full"], d["time_to_empty"] = take(4), take(4)
    d["pack_V"] = sum(d["cells_mV"]) / 1000.0
    return d


def show(d: dict) -> None:
    c = d["cells_mV"]
    print("Pack %.3f V  current %+.2f A  SOC %d %%  capacity %.1f / %.1f Ah  (protocol v%d, addr %d)"
          % (d["pack_V"], d["current_A"], d["soc_pct"], d["cap_now_Ah"], d["cap_full_Ah"], d["ver"], d["addr"]))
    print("Cells (%d): %s" % (len(c), " ".join("%d" % v for v in c)))
    if c:
        print("  max %d mV  min %d mV  delta %d mV" % (max(c), min(c), max(c) - min(c)))
    print("Temps (C): %s" % d["temps_C"])
    print("FETs: %s" % (", ".join(bits(d["fetstate"], FETSTA)) or "all off"))
    bal = [i + 1 for i in range(len(c)) if d["balance_flags"] >> i & 1]
    print("Balancing cells: %s" % (bal or "none"))
    for label, key, names in (("Voltage", "vstate", VSTA), ("Current", "cstate", CSTA),
                              ("Temperature", "tstate", TSTA)):
        flags = bits(d[key], names)
        print("%s status 0x%04X: %s" % (label, d[key], ", ".join(flags) or "normal"))
    print("Cycles: discharge %d, charge %d" % (d["discharge_cycles"], d["charge_cycles"]))


def transact(port, addr, cmd, ver, cid, timeout=1.0) -> str:
    port.reset_input_buffer()
    port.write(build(addr, cmd, ver, cid))
    buf, t0 = b"", time.time()
    while time.time() - t0 < timeout:
        buf += port.read(port.in_waiting or 1)
        if buf.endswith(b"~"):
            break
    s = buf.decode("ascii", "replace")
    i = s.rfind(":")
    if i < 0 or not s.endswith("~"):
        raise TimeoutError("no complete reply (got %r)" % s)
    return s[i:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", nargs="?")
    ap.add_argument("--addr", type=int, default=1)
    ap.add_argument("--cid", default="bms", help="CID from config.ini (default: bms)")
    ap.add_argument("--loop", type=float, default=0, help="poll interval in seconds")
    ap.add_argument("--params", action="store_true", help="also dump the raw parameter frame (read-only)")
    ap.add_argument("--raw", action="store_true", help="print raw frames")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if not a.port:
        ap.error("give a serial port, e.g. COM5 or /dev/ttyUSB0")
    import serial
    port = serial.Serial(a.port, 9600, bytesize=8, parity="N", stopbits=1, timeout=0.1)
    ver = 0
    for name, cmd in (("Pack SN", CMD_SN), ("Firmware", CMD_VERSION)):
        try:
            r = transact(port, a.addr, cmd, ver, a.cid)
            if a.raw:
                print("<-", r)
            print("%s: %s" % (name, r[11:-3]))
        except Exception as e:
            print("%s: no answer (%s)" % (name, e))
    if a.params:
        try:
            print("Params raw:", transact(port, a.addr, CMD_PARAMS, 0, a.cid))
        except Exception as e:
            print("Params: no answer (%s)" % e)
    while True:
        try:
            r = transact(port, a.addr, CMD_INFO, ver, a.cid)
            if a.raw:
                print("<-", r)
            d = parse_info(r)
            ver = d["ver"]
            print("-" * 60)
            show(d)
        except Exception as e:
            print("Info: %s" % e)
        if not a.loop:
            break
        time.sleep(a.loop)


def selftest():
    # Request format check: matches what PC_software.exe would send for the info command.
    req = build(1, CMD_INFO, 0, "bms").decode()
    assert req[:11] == ":0102000011", req
    # Build a synthetic v83 reply for 13 cells and 4 NTCs, then parse it.
    cells = [4000 + i for i in range(13)]
    body = "%02X%02X%02X%04X" % (1, 0x82, 83, 0)
    body += "%08X" % 1234 + "%04X" % (sum(cells) // 10) + "%02X" % 13
    body += "".join("%04X" % v for v in cells)
    body += "%04X%04X" % (0, 523)          # discharging 5.23 A
    body += "%02X" % 4 + "".join("%02X" % (t + 40) for t in (25, 26, 27, 28))
    body += "%04X%04X%04X%04X" % (0, 0x0002, 0, 0) + "%02X" % 0x0F
    body += "%08X" % 0 * 4 + "%08X" % 0b101
    body += "%04X%04X" % (3, 4) + "%02X" % 77 + "%04X%04X" % (308, 400) + "%04X%04X" % (0, 0)
    frame = ":" + body + checksum(body) + "~"
    d = parse_info(frame)
    assert d["cells_mV"] == cells and d["current_A"] == -5.23 and d["temps_C"] == [25, 26, 27, 28]
    assert d["soc_pct"] == 77 and d["cap_full_Ah"] == 40.0 and d["balance_flags"] == 5
    show(d)
    print("selftest OK; info request =", req)


if __name__ == "__main__":
    sys.exit(main())
