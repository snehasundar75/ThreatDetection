from flask import Flask, render_template_string, send_file
import datetime
import os
import glob
import time
import logging

app = Flask(__name__)
log = logging.getLogger("werkzeug")
log.setLevel(logging.ERROR)

# ── Watch these folders (saved by DNN PIR code) ──
THREAT_DIR  = "/home/suraj_ec/Desktop/face_rec/threat_persons"
UNKNOWN_DIR = "/home/suraj_ec/Desktop/face_rec/unknown_persons"

# ── Auto-refresh every N seconds ──
REFRESH_SECONDS = 5

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Pi Security Monitor</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="refresh" content="{{ refresh }}">
    <style>
        body { font-family: sans-serif; background: #0f0f0f; color: white; margin: 0; padding: 20px; }
        h1 { color: #ff4444; text-align: center; margin-bottom: 5px; }
        .subtitle { text-align: center; color: #888; font-size: 0.85em; margin-bottom: 20px; }
        .section { margin-bottom: 30px; }
        .section-title { font-size: 1em; font-weight: bold; margin-bottom: 10px;
                         padding: 8px 14px; border-radius: 8px; display: inline-block; }
        .threat-title  { background: #3a0000; color: #ff4444; }
        .unknown-title { background: #3a2000; color: #ff9900; }
        .status-title  { background: #003a00; color: #44bb44; }
        .img-row { display: flex; gap: 15px; flex-wrap: wrap; }
        .img-card { background: #1e1e1e; border-radius: 10px; padding: 12px;
                    flex: 1; min-width: 200px; max-width: 320px;
                    box-shadow: 0 4px 10px rgba(0,0,0,0.4); }
        .img-card.threat  { border: 2px solid #ff4444; }
        .img-card.unknown { border: 2px solid #ff9900; }
        .img-card img { width: 100%; border-radius: 6px; display: block; }
        .badge { font-size: 0.7em; padding: 2px 8px; border-radius: 20px;
                 display: inline-block; margin-bottom: 6px; }
        .badge-1  { background: #ff4444; color: white; }
        .badge-2  { background: #992222; color: white; }
        .badge-u1 { background: #ff9900; color: white; }
        .badge-u2 { background: #995500; color: white; }
        .label { font-size: 0.72em; color: #888; margin-top: 6px; }
        .empty { color: #44bb44; font-size: 0.9em; padding: 10px 0; }
        .status-row { display: flex; gap: 20px; flex-wrap: wrap; }
        .status-card { background: #1e1e1e; border: 2px solid #44bb44;
                       border-radius: 10px; padding: 14px 20px; min-width: 200px; }
        .stat-label { font-size: 0.75em; color: #888; margin: 0; }
        .stat-val   { font-size: 1.1em; font-weight: bold; margin: 2px 0 10px 0; }
        .refresh-note { text-align: center; color: #444; font-size: 0.75em; margin-top: 20px; }
    </style>

    <script>
    // ── ALERT LOGIC ──────────────────────────────────────────
    // Plays a beep + vibrates phone when new threat/unknown appears
    // Uses Web Audio API — no extra libraries needed

    var threatNew  = {{ 'true' if threat_new  else 'false' }};
    var unknownNew = {{ 'true' if unknown_new else 'false' }};

    function playBeep(frequency, duration, volume) {
        try {
            var ctx = new (window.AudioContext || window.webkitAudioContext)();
            var osc = ctx.createOscillator();
            var gain = ctx.createGain();
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.type = 'square';
            osc.frequency.value = frequency;
            gain.gain.value = volume;
            osc.start();
            osc.stop(ctx.currentTime + duration);
        } catch(e) {}
    }

    function vibratePhone(pattern) {
        if (navigator.vibrate) {
            navigator.vibrate(pattern);
        }
    }

    window.onload = function() {
        if (threatNew) {
            // THREAT — loud alarm beep + long vibrate
            playBeep(880, 0.3, 0.8);
            setTimeout(function(){ playBeep(880, 0.3, 0.8); }, 400);
            setTimeout(function(){ playBeep(880, 0.3, 0.8); }, 800);
            vibratePhone([300, 100, 300, 100, 300]);
        } else if (unknownNew) {
            // UNKNOWN — single short beep + short vibrate
            playBeep(660, 0.2, 0.5);
            vibratePhone([200, 100, 200]);
        }
    };
    </script>
</head>
<body>
    <h1>Pi Security Monitor</h1>
    <p class="subtitle">Auto-refreshes every {{ refresh }}s &nbsp;|&nbsp; {{ now }}</p>

    <!-- THREAT SECTION -->
    <div class="section">
        <div class="section-title threat-title">THREAT DETECTIONS</div>
        {% if threats %}
        <div class="img-row">
            {% for t in threats %}
            <div class="img-card threat">
                <span class="badge {{ 'badge-1' if loop.index == 1 else 'badge-2' }}">
                    {{ 'LATEST' if loop.index == 1 else 'PREVIOUS' }}
                </span>
                <img src="/image/threat/{{ loop.index0 }}" alt="Threat {{ loop.index }}">
                <p class="label">{{ t.name }}</p>
                <p class="label">{{ t.time }}</p>
            </div>
            {% endfor %}
        </div>
        {% else %}
        <p class="empty">No threats detected yet</p>
        {% endif %}
    </div>

    <!-- UNKNOWN SECTION -->
    <div class="section">
        <div class="section-title unknown-title">UNKNOWN PERSONS</div>
        {% if unknowns %}
        <div class="img-row">
            {% for u in unknowns %}
            <div class="img-card unknown">
                <span class="badge {{ 'badge-u1' if loop.index == 1 else 'badge-u2' }}">
                    {{ 'LATEST' if loop.index == 1 else 'PREVIOUS' }}
                </span>
                <img src="/image/unknown/{{ loop.index0 }}" alt="Unknown {{ loop.index }}">
                <p class="label">{{ u.name }}</p>
                <p class="label">{{ u.time }}</p>
            </div>
            {% endfor %}
        </div>
        {% else %}
        <p class="empty">No unknown persons detected yet</p>
        {% endif %}
    </div>

    <!-- STATUS SECTION -->
    <div class="section">
        <div class="section-title status-title">SYSTEM STATUS</div>
        <div class="status-row">
            <div class="status-card">
                <p class="stat-label">Total Threat Photos</p>
                <p class="stat-val" style="color:#ff4444">{{ threat_count }}</p>
                <p class="stat-label">Total Unknown Photos</p>
                <p class="stat-val" style="color:#ff9900">{{ unknown_count }}</p>
            </div>
            <div class="status-card">
                <p class="stat-label">Monitor Running Since</p>
                <p class="stat-val" style="color:#44bb44; font-size:0.85em">{{ start_time }}</p>
            </div>
        </div>
    </div>

    <p class="refresh-note">
        Refreshes every {{ refresh }}s &nbsp;|&nbsp;
        <a href="/" style="color:#555;">Refresh now</a>
    </p>
</body>
</html>
"""

START_TIME     = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
_threat_files  = []
_unknown_files = []


def get_latest_files(folder, count=2):
    """Return the N most recently saved files."""
    files = glob.glob(os.path.join(folder, "*.jpg"))
    if not files:
        return []
    files.sort(key=os.path.getmtime, reverse=True)
    return files[:count]


def build_file_list(files):
    """Convert file paths to list of dicts for template."""
    result = []
    for f in files:
        name  = os.path.basename(f)
        mtime = os.path.getmtime(f)
        tstr  = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
        result.append({"name": name, "time": tstr})
    return result


def count_files(folder):
    return len(glob.glob(os.path.join(folder, "*.jpg")))


@app.route('/')
def index():
    global _threat_files, _unknown_files
    _threat_files  = get_latest_files(THREAT_DIR,  count=2)
    _unknown_files = get_latest_files(UNKNOWN_DIR, count=2)
    # Check if there is a NEW threat since last page load
    threat_new  = bool(_threat_files) and (
        time.time() - os.path.getmtime(_threat_files[0]) < REFRESH_SECONDS + 2
    )
    unknown_new = bool(_unknown_files) and (
        time.time() - os.path.getmtime(_unknown_files[0]) < REFRESH_SECONDS + 2
    )

    return render_template_string(
        HTML_TEMPLATE,
        refresh       = REFRESH_SECONDS,
        now           = datetime.datetime.now().strftime("%H:%M:%S"),
        start_time    = START_TIME,
        threats       = build_file_list(_threat_files),
        unknowns      = build_file_list(_unknown_files),
        threat_count  = count_files(THREAT_DIR),
        unknown_count = count_files(UNKNOWN_DIR),
        threat_new    = threat_new,
        unknown_new   = unknown_new,
    )


@app.route('/image/threat/<int:idx>')
def serve_threat(idx):
    global _threat_files
    if not _threat_files:
        _threat_files = get_latest_files(THREAT_DIR, count=2)
    if idx < len(_threat_files):
        return send_file(_threat_files[idx], mimetype='image/jpeg')
    return "No image", 404


@app.route('/image/unknown/<int:idx>')
def serve_unknown(idx):
    global _unknown_files
    if not _unknown_files:
        _unknown_files = get_latest_files(UNKNOWN_DIR, count=2)
    if idx < len(_unknown_files):
        return send_file(_unknown_files[idx], mimetype='image/jpeg')
    return "No image", 404


if __name__ == '__main__':
    print("\n" + "="*50)
    print("  Pi Security Monitor — Flask Server")
    print("="*50)
    print(f"  Watching : {THREAT_DIR}")
    print(f"  Watching : {UNKNOWN_DIR}")
    print(f"  Showing  : last 2 images per category")
    print(f"  Refresh  : every {REFRESH_SECONDS}s")
    print("="*50)
    print("\n  Open on your phone:")
    os.system("hostname -I | awk '{print \"  http://\" $1 \":5000\"}'")
    print("\n  Press Ctrl+C to stop\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
