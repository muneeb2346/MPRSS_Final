"""
MPRSS Module 7 - Sandbox Orchestration API
Ties the full pipeline together: APK upload -> package name extraction ->
install -> spawn+hook (behavioral log) -> network capture slice -> scoring
through Module 2 (static, port 5000) and Module 3 (anomaly, port 5001).

This is the "automated" version of everything we proved manually today:
  - Package name extraction:      androguard (same library Module 2 uses)
  - Install + spawn:               adb + frida.get_usb_device().spawn()
  - Behavioral hooking:            behavior_hooks_compiled.js (proven working
                                    against YouTube and F-Droid)
  - Network capture:               sliced from the emulator's CONTINUOUS
                                    -tcpdump capture, by timestamp range
                                    (see IMPORTANT note below)
  - Static + anomaly scoring:      delegated via HTTP to the existing
                                    Module 2 / Module 3 Flask apps, so this
                                    endpoint doesn't duplicate their logic

Run with: python module7_orchestrator.py   (default port 5002)

IMPORTANT - emulator setup requirement:
    The emulator must be running with a continuous tcpdump capture, e.g.:
        emulator -avd Pixel_6_Pro -no-snapshot -tcpdump C:\\path\\to\\continuous_capture.pcap
    Set CONTINUOUS_CAPTURE_PATH below to match that path. This endpoint
    slices each run's window out of that ongoing file rather than
    restarting the emulator per APK (which would kill the frida-server /
    installed-app state between runs).

IMPORTANT - root/SELinux requirement:
    Before calling this endpoint, run once per emulator session:
        adb root
        adb shell setenforce 0
        adb shell "/data/local/tmp/frida-server &"
    (Frida's spawn+attach will time out otherwise - see today's session notes.)
"""

import os
import re
import json
import time
import shutil
import tempfile
import zipfile
import subprocess

import requests
from flask import Flask, request, jsonify
from flask_cors import CORS

import frida
from scapy.utils import PcapReader, PcapWriter
from risk_scorer import compute_combined_risk
import family_predictor

from loguru import logger
import sys
logger.remove()
logger.add(sys.stderr, level="WARNING")

import logging
logging.getLogger('androguard').setLevel(logging.WARNING)
try:
    from androguard.core.apk import APK  # androguard 4.x layout
except ImportError:
    from androguard.core.bytecodes.apk import APK  # androguard 3.x layout

# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)

ADB_PATH = r"C:\Users\numl-\AppData\Local\Android\Sdk\platform-tools\adb.exe"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))        # the folder this script lives in (moves with the project)
HOOK_SCRIPT_PATH = os.path.join(BASE_DIR, "behavior_hooks_compiled.js")
MODELS_DIR = os.path.join(BASE_DIR, "models")                # Module 5 family models
FRIDA_SERVER_PATH = "/data/local/tmp/frida-server"   # where frida-server was pushed on the emulator
CONTINUOUS_CAPTURE_PATH = r"C:\Users\numl-\Downloads\continuous_capture.pcap"

MODULE2_URL = "http://localhost:5000/api/analyze/apk"
MODULE3_URL = "http://localhost:5001/api/analyze/flow"
MODULE1_URL = "http://localhost:5003/api/analyze/behavior"
XAI_URL = "http://localhost:5004/api/explain"      # Module 4 (Explainable AI)
XAI_TIMEOUT_SECONDS = 120                          # the anomaly explanation is the slowest part (seconds, not minutes)

RUN_DURATION_SECONDS = 120  # how long to monitor behavior + capture traffic

# Random taps/swipes during the run, like the Monkey runs that produced the training traces.
# 400 events x 250 ms = about 100 s, which fits inside RUN_DURATION_SECONDS.
USE_MONKEY = True
MONKEY_EVENTS = 400
MONKEY_THROTTLE_MS = 250
MONKEY_WARMUP_SECONDS = 5   # let the app finish starting before tapping

# Every run's network capture is KEPT here (one .pcap per analysis, named by package + timestamp)
# so the traffic can be opened later in Wireshark. Previously these were temp files deleted after scoring.
# Default: a 'captures' folder next to this script. To keep them somewhere fixed instead (for example outside
# OneDrive / Desktop / Documents, which Windows can protect against writes), set CAPTURES_DIR_OVERRIDE,
# e.g.  CAPTURES_DIR_OVERRIDE = r"C:\MPRSS_captures"
CAPTURES_DIR_OVERRIDE = None
CAPTURES_DIR = CAPTURES_DIR_OVERRIDE or os.path.join(BASE_DIR, "captures")
TSHARK_PATH = r"C:\Program Files\Wireshark\tshark.exe"


# ---------------------------------------------------------------------------
def adb(*args):
    """Run an adb command, return (returncode, stdout, stderr)."""
    result = subprocess.run([ADB_PATH] + list(args), capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


def wait_for_device(timeout=30):
    """Block until adb sees the emulator again (after 'adb root' restarts adbd)."""
    try:
        subprocess.run([ADB_PATH, 'wait-for-device'], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        pass


def frida_server_running():
    code, out, err = adb('shell', 'pidof', 'frida-server')
    return code == 0 and bool(out.strip())


def start_frida_server():
    """Start frida-server on the emulator in the background and wait until it is really running."""
    code, out, err = adb('shell', 'ls', FRIDA_SERVER_PATH)
    if code != 0:
        raise RuntimeError(
            f"frida-server is not installed on the emulator at {FRIDA_SERVER_PATH}. Push it once with: "
            f"adb push frida-server {FRIDA_SERVER_PATH}  and  adb shell chmod 755 {FRIDA_SERVER_PATH}"
        )
    subprocess.Popen(
        [ADB_PATH, 'shell', f'nohup {FRIDA_SERVER_PATH} >/dev/null 2>&1 &'],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(10):
        time.sleep(1)
        if frida_server_running():
            return
    raise RuntimeError("frida-server did not start on the emulator. Check that the file matches the emulator's CPU type "
                       "and that its version matches the frida package on this PC.")


def restart_frida_server():
    """Kill a stuck frida-server and start a fresh one."""
    adb('shell', 'pkill', 'frida-server')
    time.sleep(1)
    start_frida_server()


def preflight_check():
    """
    Get the emulator ready for Frida BEFORE installing anything.
    Everything that can be fixed from here is fixed automatically (adb root, SELinux Permissive,
    frida-server running), so nothing has to be typed by hand after an emulator restart.
    Only what cannot be fixed from here (no emulator, not booted, wrong emulator image) stops the
    analysis, and then with a message that says exactly what to do.
    """
    code, out, err = adb('get-state')
    if code != 0 or out.strip() != 'device':
        raise RuntimeError("No emulator connected to adb. Start the emulator, then check 'adb devices'.")

    code, out, err = adb('shell', 'getprop', 'sys.boot_completed')
    if out.strip() != '1':
        raise RuntimeError("Emulator is not fully booted (or its system crashed). Cold-boot it and retry.")

    code, out, err = adb('shell', 'id')
    if 'uid=0' not in out:
        adb('root')                      # restarts adbd as root; the emulator is briefly offline
        time.sleep(2)
        wait_for_device()
        code, out, err = adb('shell', 'id')
        if 'uid=0' not in out:
            raise RuntimeError("adb could not become root. Use an emulator image of type 'Google APIs' "
                               "(images with the Play Store icon do not allow root).")

    code, out, err = adb('shell', 'getenforce')
    if out.strip().lower() != 'permissive':
        adb('shell', 'setenforce', '0')
        code, out, err = adb('shell', 'getenforce')
        if out.strip().lower() != 'permissive':
            raise RuntimeError("SELinux is Enforcing and could not be switched to Permissive. Run: adb shell setenforce 0")

    if not frida_server_running():
        start_frida_server()


def extract_package_name(apk_path):
    """
    Extract the package identifier from an APK using androguard - the same
    library Module 2's apk_static_parser.py already depends on. Uses the
    lightweight APK() manifest parser (not full AnalyzeAPK) since we only
    need the package name here, not the DEX/method analysis.
    """
    a = APK(apk_path)
    package_name = a.get_package()
    if not package_name:
        raise ValueError("Could not extract package name from APK manifest")
    return package_name


def apk_native_abis(apk_path):
    """CPU types the APK ships native (.so) libraries for, e.g. {'armeabi-v7a', 'arm64-v8a'}.
    An empty set means the APK has no native code and installs on any emulator."""
    abis = set()
    with zipfile.ZipFile(apk_path) as z:
        for name in z.namelist():
            parts = name.split('/')
            if len(parts) >= 3 and parts[0] == 'lib' and parts[-1].endswith('.so'):
                abis.add(parts[1])
    return abis


def install_apk(apk_path):
    code, out, err = adb('install', '-r', '-g', apk_path)
    if code != 0 or 'Success' not in out:
        code, out, err = adb('install', '-r', apk_path)
    if code != 0 or 'Success' not in out:
        if 'NO_MATCHING_ABIS' in (out + err):
            try:
                apk_abis = ', '.join(sorted(apk_native_abis(apk_path))) or 'unknown'
            except Exception:
                apk_abis = 'unknown'
            _, abilist, _ = adb('shell', 'getprop', 'ro.product.cpu.abilist')
            raise RuntimeError(
                f"This APK cannot run on the current emulator (CPU mismatch). "
                f"APK native libraries: [{apk_abis}]. Emulator supports: [{abilist.strip()}]. "
                f"Use an APK without ARM-only native code, or an emulator image with ARM translation."
            )
        raise RuntimeError(f"adb install failed: {out}\n{err}")


def _resolve_launch_component(package_name):
    """Return 'pkg/activity' for the launcher activity if one exists, else None."""
    code, out, _ = adb('shell', 'cmd', 'package', 'resolve-activity', '--brief', package_name)
    for line in out.splitlines():
        line = line.strip()
        if '/' in line and line.startswith(package_name):
            return line
    return None


def _dismiss_blocking_dialogs():
    """
    If Android is showing a first-launch ReviewPermissionsActivity or legacy
    targetSdk warning dialog, tap Continue/OK via uiautomator so the app
    process is allowed to start on subsequent Frida spawn/attach.
    """
    _, acts, _ = adb('shell', 'dumpsys', 'activity', 'activities')
    blocking = any(
        marker in acts
        for marker in ('ReviewPermissionsActivity', 'GrantPermissionsActivity')
    )
    # Also check via uiautomator if any system dialog ('Continue' / 'OK') is foregrounded
    adb('shell', 'uiautomator', 'dump', '/sdcard/mprss_ui.xml')
    code, xml, _ = adb('shell', 'cat', '/sdcard/mprss_ui.xml')
    if code != 0 or not xml:
        return False
    buttons = re.findall(
        r'text="([^"]*)"[^>]*bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', xml
    )
    if blocking or any(t.lower() in ('continue', 'ok') for t, *_ in buttons):
        for txt, x1, y1, x2, y2 in buttons:
            if txt.lower() in ('continue', 'ok', 'allow'):
                cx, cy = (int(x1) + int(x2)) // 2, (int(y1) + int(y2)) // 2
                adb('shell', 'input', 'tap', str(cx), str(cy))
                time.sleep(1.5)
                return True
    return False


def clear_first_launch_gates(package_name):
    """
    Apps targeting Android < API 23 trigger ReviewPermissionsActivity on first
    launch on Android 10+, which prevents the app process from starting and
    causes Frida's spawn() to time out. Pre-launch once and tap through any
    permission-review / compatibility dialog, then force-stop for a clean run.
    """
    _, pkg_dump, _ = adb('shell', 'dumpsys', 'package', package_name)
    if 'REVIEW_REQUIRED' not in pkg_dump:
        return
    print(f"[frida] {package_name} has REVIEW_REQUIRED flags; clearing first-launch permission dialog...")
    comp = _resolve_launch_component(package_name)
    if comp:
        adb('shell', 'am', 'start', '-n', comp)
    else:
        adb('shell', 'monkey', '-p', package_name, '-c', 'android.intent.category.LAUNCHER', '1')
    time.sleep(2.0)
    for _ in range(3):
        if not _dismiss_blocking_dialogs():
            break
    adb('shell', 'am', 'force-stop', package_name)
    time.sleep(0.5)


def collect_message(message, events, hook_status):
    """Sort what the Frida agent sends: the one-off hook_status report vs ordinary behavior events."""
    if message.get('type') == 'log':
        print(f"[frida] {message.get('payload')}")      # hook report / debug output from the agent
        return
    if message.get('type') != 'send':
        return
    payload = message.get('payload')
    if isinstance(payload, dict) and payload.get('type') == 'hook_status':
        hook_status.update(payload)
    else:
        events.append(payload)


def start_monkey(package_name):
    """Random taps inside the app, so it exercises its code the way the training traces did."""
    try:
        return subprocess.Popen(
            [ADB_PATH, 'shell', 'monkey', '-p', package_name, '--throttle', str(MONKEY_THROTTLE_MS),
             '--pct-syskeys', '0', '--ignore-crashes', '--ignore-timeouts', '--ignore-security-exceptions',
             '-s', '42', str(MONKEY_EVENTS)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        print(f"[monkey] could not start (continuing without it): {e}")
        return None


def stop_monkey(proc):
    if proc is not None:
        try:
            proc.terminate()
        except Exception:
            pass
    adb('shell', 'pkill', '-f', 'monkey')      # Monkey runs ON the device; make sure it really stops


def run_without_frida(package_name, seconds):
    """Frida could not start the app. Still open it and tap around, so the network capture
    that is running in parallel contains real traffic and the anomaly score can be computed."""
    adb('shell', 'monkey', '-p', package_name, '-c', 'android.intent.category.LAUNCHER', '1')
    if USE_MONKEY:
        time.sleep(MONKEY_WARMUP_SECONDS)
        proc = start_monkey(package_name)
        time.sleep(max(seconds - MONKEY_WARMUP_SECONDS, 0))
        stop_monkey(proc)
    else:
        time.sleep(seconds)



def run_behavioral_capture(package_name, duration):
    """
    Spawn the app fresh (paused), attach Frida, load the hook script,
    resume, monitor for `duration` seconds, collect all reported events.
    Mirrors frida_behavior_logger.py's proven approach.

    Returns (events: list[dict], run_start_epoch: float, run_end_epoch: float)
    """
    if not os.path.exists(HOOK_SCRIPT_PATH):
        raise FileNotFoundError(
            f"Hook script not found at '{HOOK_SCRIPT_PATH}'. Run "
            f"'npx frida-compile behavior_hooks.js -o behavior_hooks_compiled.js' first."
        )

    _FridaTimeout = getattr(frida, "TimedOutError", TimeoutError)
    try:
        device = frida.get_usb_device(timeout=10)
    except _FridaTimeout:
        raise RuntimeError(
            "Frida timed out finding the emulator. Check that frida-server is running, adb is root, "
            "SELinux is Permissive, and the frida versions on PC and emulator match."
        )

    events = []
    hook_status = {}

    def on_message(message, data):
        collect_message(message, events, hook_status)

    pid = session = None
    last_error = None
    for attempt in (1, 2):
        try:
            adb('shell', 'am', 'force-stop', package_name)     # clear a leftover from an earlier run
            pid = device.spawn([package_name])
            session = device.attach(pid)
            break
        except Exception as e:     # Frida raises several kinds here (timeout, server gone, process not found)
            last_error = e
            pid = session = None
            if attempt == 1:
                print(f"[frida] spawn/attach failed ({e.__class__.__name__}: {e}); "
                      f"restarting frida-server and trying once more")
                try:
                    restart_frida_server()
                    device = frida.get_usb_device(timeout=10)
                except Exception as e2:
                    last_error = e2
                    break
    spawned = session is not None
    if session is None:
        # Fallback: spawn timed out (common when the app is slow to start or spawn gating fails).
        # Launch the app normally, dismiss any system dialog, then ATTACH to the running process.
        print("[frida] spawn failed twice; falling back to launch + attach")
        try:
            adb('shell', 'am', 'force-stop', package_name)
            comp = _resolve_launch_component(package_name)
            if comp:
                adb('shell', 'am', 'start', '-n', comp)
            else:
                adb('shell', 'monkey', '-p', package_name, '-c', 'android.intent.category.LAUNCHER', '1')
            for i in range(12):
                time.sleep(1)
                if i in (2, 5):
                    _dismiss_blocking_dialogs()
                code, out, err = adb('shell', 'pidof', package_name)
                if code == 0 and out.strip():
                    pid = int(out.strip().split()[0])
                    break
            if pid is None:
                raise RuntimeError("app process did not appear after launch (it may crash on start)")
            session = device.attach(pid)
        except Exception as e:
            last_error = e
            session = None
    if session is None:
        raise RuntimeError(
            f"Frida could not start the app after 2 attempts ({last_error.__class__.__name__}: {last_error}). "
            f"The app may crash on start on this Android version, or frida-server and the frida package "
            f"on this PC may be different versions."
        )

    with open(HOOK_SCRIPT_PATH, 'r', encoding='utf-8') as f:
        script_source = f.read()

    script = session.create_script(script_source, runtime='v8')
    script.on('message', on_message)
    script.load()

    run_start = time.time()
    if spawned:
        device.resume(pid)

    monkey_proc = None
    if USE_MONKEY:
        time.sleep(MONKEY_WARMUP_SECONDS)
        monkey_proc = start_monkey(package_name)
        time.sleep(max(duration - MONKEY_WARMUP_SECONDS, 0))
    else:
        time.sleep(duration)

    run_end = time.time()
    if USE_MONKEY:
        stop_monkey(monkey_proc)
    session.detach()

    return events, run_start, run_end, hook_status


def get_wifi_interface_index():
    """Look up the current Wi-Fi interface number from tshark -D output,
    since Windows can reassign interface indices across reboots."""
    result = subprocess.run([TSHARK_PATH, "-D"], capture_output=True, text=True)
    for line in result.stdout.splitlines():
        if "(Wi-Fi)" in line:
            return line.split(".")[0].strip()
    raise RuntimeError("Could not find Wi-Fi interface in tshark -D output")


def check_captures_dir():
    """Make sure the capture folder exists and can be written to. Returns an error text, or None if fine."""
    try:
        os.makedirs(CAPTURES_DIR, exist_ok=True)
        probe = os.path.join(CAPTURES_DIR, '.write_test')
        with open(probe, 'w') as f:
            f.write('ok')
        os.remove(probe)
        return None
    except Exception as e:
        return (f"Cannot write to the capture folder '{CAPTURES_DIR}' ({e.__class__.__name__}: {e}). "
                f"Set CAPTURES_DIR_OVERRIDE near the top of module7_orchestrator.py to a folder you can write to, "
                f"for example r\"C:\\MPRSS_captures\".")


def capture_traffic_live(duration, output_path):
    """
    Capture traffic directly via tshark for the duration of the run, instead of relying on the
    emulator's -tcpdump flag. Looks up the Wi-Fi interface fresh each call, since Windows can
    reassign interface index numbers across reboots.

    Then CHECKS that tshark really started and created the file. Before, a tshark that could not
    write to the folder quit at once, and the analysis went on with no capture and no error.
    tshark's own messages are kept next to the capture in '<name>.pcap.log'.
    """
    problem = check_captures_dir()
    if problem:
        raise RuntimeError(problem)
    if not os.path.exists(TSHARK_PATH):
        raise RuntimeError(f"tshark was not found at '{TSHARK_PATH}'. Install Wireshark, or fix TSHARK_PATH.")

    iface = get_wifi_interface_index()
    log_path = output_path + '.log'
    log_file = open(log_path, 'w')
    # No capture filter here: a BPF filter made tshark delay creating the file, which tripped the
    # "capture did not start" check. Host discovery noise (mDNS/SSDP/NetBIOS/multicast) is removed
    # afterwards in Module 3's extract_flows_from_pcap() instead.
    proc = subprocess.Popen(
        [TSHARK_PATH, "-i", iface, "-a", f"duration:{duration}", "-w", output_path],
        stdin=subprocess.DEVNULL, stdout=log_file, stderr=subprocess.STDOUT)
    log_file.close()           # the child keeps its own handle

    for _ in range(10):        # up to ~5 s for the capture file to appear
        time.sleep(0.5)
        if proc.poll() is not None:
            break
        if os.path.exists(output_path):
            return proc
    try:
        with open(log_path, 'r', errors='replace') as f:
            tail = f.read().strip()[-400:]
    except Exception:
        tail = ''
    if proc.poll() is None:
        proc.terminate()
        why = "tshark is running but did not create the capture file"
    else:
        why = f"tshark stopped immediately (exit code {proc.returncode})"
    raise RuntimeError(f"Network capture did not start: {why}. tshark said: {tail or '(nothing)'}")


def slice_capture_by_time(run_start, run_end, output_path, padding_seconds=2):
    """
    Extract only the packets that fall within [run_start, run_end] (with a
    small padding buffer) from the emulator's continuous tcpdump capture.
    This avoids needing to restart the emulator (and lose installed apps /
    frida-server state) for every single APK analyzed.
    """
    if not os.path.exists(CONTINUOUS_CAPTURE_PATH):
        raise FileNotFoundError(
            f"Continuous capture file not found at '{CONTINUOUS_CAPTURE_PATH}'. "
            f"Make sure the emulator was launched with -tcpdump pointing here."
        )

    lo = run_start - padding_seconds
    hi = run_end + padding_seconds

    writer = PcapWriter(output_path, append=False, sync=True)
    matched = 0
    with PcapReader(CONTINUOUS_CAPTURE_PATH) as reader:
        for pkt in reader:
            if hasattr(pkt, 'time') and lo <= float(pkt.time) <= hi:
                writer.write(pkt)
                matched += 1
    writer.close()

    return matched


def score_static(apk_path):
    """Delegate to Module 2's existing Flask API."""
    with open(apk_path, 'rb') as f:
        resp = requests.post(MODULE2_URL, files={'apk': f}, timeout=360)
    if resp.status_code != 200:
        return {'error': f'Module 2 returned {resp.status_code}: {resp.text}'}
    return resp.json()


def score_flow(pcap_path):
    """Delegate to Module 3's existing Flask API."""
    if not os.path.exists(pcap_path) or os.path.getsize(pcap_path) == 0:
        return {'anomaly_score': None, 'note': 'No packets captured for this run'}
    with open(pcap_path, 'rb') as f:
        resp = requests.post(MODULE3_URL, files={'pcap': f}, timeout=60)
    if resp.status_code != 200:
        return {'error': f'Module 3 returned {resp.status_code}: {resp.text}'}
    return resp.json()


def summarize_behavior(events):
    """Simple aggregate summary of the behavioral log for the response."""
    by_category = {}
    for e in events:
        cat = e.get('category', 'unknown')
        by_category[cat] = by_category.get(cat, 0) + 1
    return {
        'total_events': len(events),
        'events_by_category': by_category,
    }


def score_behavior(events):
    """Delegate to Module 1's service. It must never break the whole analysis."""
    try:
        resp = requests.post(MODULE1_URL, json={'events': events}, timeout=30)
        if resp.status_code != 200:
            return {'behavioral_score': None, 'note': f'Module 1 returned {resp.status_code}: {resp.text[:200]}'}
        return resp.json()
    except requests.exceptions.RequestException as e:
        return {'behavioral_score': None,
                'note': f'Module 1 service not reachable on port 5003 ({e.__class__.__name__}). Start behavior_service.py.'}


def score_xai(active_features, events, flow_features):
    """
    Module 4 (port 5004): ask for an explanation of each score (Shapley values).
    It must NEVER break the analysis: if the service is down or fails, return a small
    {'error': ...} object and the dashboard shows 'explanation not available'.
    A part is only sent when its input exists, so the service never explains data we do not have.
    """
    body = {}
    if isinstance(active_features, list):
        body['static'] = {'active_features': active_features}
    if isinstance(events, list):
        body['behavioral'] = {'events': events}
    if isinstance(flow_features, list):
        body['anomaly'] = {'flow_features': flow_features}
    if not body:
        return {'error': 'Nothing to explain: no static features, events or flows were produced.'}
    try:
        resp = requests.post(XAI_URL, json=body, timeout=XAI_TIMEOUT_SECONDS)
        if resp.status_code != 200:
            return {'error': f'Module 4 returned {resp.status_code}: {resp.text[:200]}'}
        return resp.json()
    except requests.exceptions.RequestException as e:
        return {'error': f'Module 4 (XAI) service not reachable on port 5004 ({e.__class__.__name__}). '
                         f'Start xai_service.py.'}


def summarize_hooks(hook_status):
    """Short report of what the Frida agent managed to hook, so silent hook failures become visible."""
    if not hook_status:
        return {'reported': False,
                'note': 'The hook agent sent no hook_status report (old hook script, or it never started).'}
    return {
        'reported': True,
        'model_apis_hooked': len(hook_status.get('installed', [])),
        'alert_apis_hooked': len(hook_status.get('alerts_installed', [])),
        'failed': [f.get('token') for f in hook_status.get('failed', [])],
        'partial': [p.get('token') for p in hook_status.get('partial', [])],
        'caller_filter': hook_status.get('caller_filter'),
    }



# ---------------------------------------------------------------------------
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/api/analyze/full', methods=['POST'])
def analyze_full():
    """
    Full orchestrated analysis: upload an APK, get back static score,
    anomaly score, and behavioral event summary in one response.

    Request: multipart/form-data with a file field named 'apk'
    """
    if 'apk' not in request.files:
        return jsonify({'error': "Request must include a file field named 'apk'"}), 400

    file = request.files['apk']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    tmp_apk = None
    tmp_pcap = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.apk') as tmp:
            file.save(tmp.name)
            tmp_apk = tmp.name

        # Step 0: make sure the emulator + frida-server are really ready (fail fast, clear message)
        preflight_check()

        # Step 1: extract package name
        package_name = extract_package_name(tmp_apk)

        # Step 2: install and clear any legacy ReviewPermissionsActivity first-launch block
        install_apk(tmp_apk)
        clear_first_launch_gates(package_name)

        # Step 3+4: prefer emulator -tcpdump capture if actively updated; otherwise run filtered host tshark
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        tmp_pcap = os.path.join(CAPTURES_DIR, f'{package_name}_{timestamp}.pcap')  # kept permanently
        capture_started = time.time()
        capture_error = None
        use_emulator_tcpdump = (
            os.path.exists(CONTINUOUS_CAPTURE_PATH)
            and (time.time() - os.path.getmtime(CONTINUOUS_CAPTURE_PATH)) < 300
        )
        tshark_proc = None
        if not use_emulator_tcpdump:
            try:
                tshark_proc = capture_traffic_live(RUN_DURATION_SECONDS, tmp_pcap)
            except Exception as e:
                tshark_proc = None
                capture_error = str(e)
                print(f"[capture] {capture_error}")
        behavior_error = None
        run_start = capture_started
        run_end = capture_started + RUN_DURATION_SECONDS
        try:
            events, run_start, run_end, hook_status = run_behavioral_capture(package_name, RUN_DURATION_SECONDS)
        except Exception as e:
            # Runtime monitoring is only one of the three evidence sources. If Frida cannot start the app,
            # keep going: run the app without hooks so the traffic capture is still real, and score the
            # other two parts. The risk score is then built from static + anomaly only.
            behavior_error = str(e)
            print(f"[behavioral] monitoring failed, continuing without it: {behavior_error}")
            events, hook_status = [], {}
            remaining = RUN_DURATION_SECONDS - (time.time() - capture_started)
            run_without_frida(package_name, max(remaining, 10))
            run_end = time.time()
        if use_emulator_tcpdump:
            try:
                check_captures_dir()
                slice_capture_by_time(run_start, run_end, tmp_pcap)
            except Exception as e:
                capture_error = str(e)
                print(f"[capture slice] {capture_error}")
        elif tshark_proc is not None:
            tshark_proc.wait(timeout=30)
        packet_count = None  # scored directly by Module 3 from the file instead

        # Step 5: score static (Module 2) and flow (Module 3) in parallel-ish (sequential is fine here)
        static_result = score_static(tmp_apk)
        if capture_error:
            flow_result = {'anomaly_score': None, 'note': capture_error}
        else:
            flow_result = score_flow(tmp_pcap)
        behavior_summary = summarize_behavior(events)
        if behavior_error:
            behavior_result = {'behavioral_score': None,
                               'note': f'Runtime monitoring did not run: {behavior_error}'}
            hook_summary = {'reported': False, 'note': f'Runtime monitoring did not start: {behavior_error}'}
        else:
            behavior_result = score_behavior(events)      # Module 1 (LSTM) via its own service, port 5003
            hook_summary = summarize_hooks(hook_status)

        # Step 6: Module 5 family classification - runs entirely in-process
        # (no HTTP call, unlike Module 2/3), using the models loaded once at
        # startup. Depends on Module 2's response including 'active_features'
        # (the list apk_static_parser.py produces) and Module 3's response
        # including 'flow_features' (added above in app.py) - if either key
        # is absent, this degrades gracefully to an empty/unclassified result
        # rather than failing the whole analysis.
        family_static = family_predictor.predict_static_family(
            static_result.get('active_features', [])
        )
        family_flow = family_predictor.predict_flow_family(
            flow_result.get('flow_features', [])
        )

        combined_risk = compute_combined_risk(
            static_score=static_result.get('static_score'),
            anomaly_score=flow_result.get('anomaly_score'),
            behavioral_score=behavior_result.get('behavioral_score'),  # None = too few monitored calls, or service down
            static_confidence=static_result.get('confidence'),
        )

        # Gate malware family assignment when the app itself is Low Risk / Safe
        is_low_risk = combined_risk.get('risk_level') == 'Low'
        if is_low_risk:
            family_static = {
                'cluster_id': None,
                'name': 'Benign / Low Risk',
                'description': (
                    'App scored Low Risk, so no malware family is assigned. '
                    f"(Closest static archetype for reference: {family_static.get('name')})"
                ),
                'confidence': None,
                'gated': True,
            }
            if family_flow.get('cluster_id') is not None:
                family_flow = {
                    'cluster_id': None,
                    'name': 'Benign / Normal Traffic',
                    'description': (
                        'App scored Low Risk, so no malware traffic family is assigned. '
                        f"(Closest flow archetype for reference: {family_flow.get('name')})"
                    ),
                    'confidence': None,
                    'flows_analyzed': family_flow.get('flows_analyzed', 0),
                    'gated': True,
                }

        # Step 7: Module 4 - explanations of the three scores (never breaks the analysis)
        xai_result = score_xai(
            static_result.get('active_features'),
            None if behavior_error else events,
            flow_result.get('flow_features'),
        )

        return jsonify({
            'package_name': package_name,
            'run_duration_seconds': RUN_DURATION_SECONDS,
            'packets_captured': packet_count,
            'pcap_saved_path': None if capture_error else tmp_pcap,
            'combined_risk': combined_risk,
            'static_analysis': static_result,
            'anomaly_analysis': flow_result,
            'behavioral_summary': behavior_summary,
            'behavioral_events': events,
            'behavior_analysis': behavior_result,
            'hook_status': hook_summary,
            'xai': xai_result,
            'warnings': ([f'Runtime monitoring failed: {behavior_error}'] if behavior_error else [])
                        + ([capture_error] if capture_error else []),
            'family_classification': {
                'static': family_static,
                'flow': family_flow,
            },
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

    finally:
        for path in (tmp_apk,):  # pcap is intentionally kept in CAPTURES_DIR
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except PermissionError:
                    pass  # Windows sometimes briefly locks files after a subprocess closes them; not fatal


if __name__ == '__main__':
    print("MPRSS Module 7 Orchestrator starting on port 5002...")
    print(f"Capture files are saved to: {CAPTURES_DIR}")
    _problem = check_captures_dir()
    if _problem:
        print(f"WARNING: {_problem}")
    for _label, _path in (("adb", ADB_PATH), ("tshark", TSHARK_PATH)):
        if not os.path.exists(_path):
            print(f"WARNING: {_label} not found at {_path}")
    print(f"Hook script: {HOOK_SCRIPT_PATH}")
    print(f"Module 4 (XAI) service expected at: {XAI_URL}")
    print("adb root, SELinux Permissive and frida-server are now prepared automatically before each analysis.")
    family_predictor.load_family_models(MODELS_DIR)  # Module 5 - static+flow K-Means artifacts
    app.run(debug=True, port=5002)