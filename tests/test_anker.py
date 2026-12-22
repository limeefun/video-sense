# -*- coding: utf-8 -*-
"""Test fuer anker.py mit synthetischem Video bekannter Wahrheit (ohne pytest lauffaehig)."""
import os
import sys
import json
import wave
import subprocess
import tempfile
from unittest.mock import patch

import cv2
import numpy as np
import cv2

HIER = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HIER)
sys.path.insert(0, PROJ)
import anker  # noqa: E402
from scripts.make_examples import demo_clip  # noqa: E402

AUS = os.path.join(PROJ, "ausgabe", "_test_anker")
W, H, FPS = 480, 270, 30
ergebnisse = []


def pruefe(name, bedingung, detail=""):
    ergebnisse.append((name, bool(bedingung)))
    print(("OK    " if bedingung else "FEHLER"), name, detail)


def baue_frames():
    rng = np.random.RandomState(1)
    hintergruende = []
    for farbe in ((60, 40, 30), (30, 90, 60), (90, 60, 120)):
        bg = np.zeros((H, W, 3), np.float32) + np.array(farbe, np.float32)
        bg += rng.randint(0, 40, (H, W, 1)).astype(np.float32)
        bg = np.clip(bg, 0, 255).astype(np.uint8)
        hintergruende.append(bg)
    frames = []
    for i in range(int(6 * FPS)):
        t = i / FPS
        if t < 2.0:
            bg = hintergruende[0].copy()
            x = int(20 + (t / 2.0) * 360)       # gleichmaessig
            bg[100:160, x:x + 60] = (40, 200, 255)
        elif t < 4.0:
            bg = hintergruende[1].copy()          # Standbild
        else:
            bg = hintergruende[2].copy()
            u = min(1.0, (t - 4.0) / 0.5)         # 0,5 s schnell, dann Stand
            x = int(20 + u * 380)
            bg[100:160, x:x + 60] = (255, 220, 40)
        frames.append(bg)
    return frames


def schreibe_video(pfad, mit_ton):
    frames = baue_frames()
    wav_pfad = pfad + ".wav"
    if mit_ton:
        sr = 22050
        y = np.zeros(int(6 * sr), np.float32)
        klick = (np.sin(2 * np.pi * 1000 * np.arange(int(0.03 * sr)) / sr) * np.hanning(int(0.03 * sr))).astype(np.float32)
        for k in range(12):                       # 120 BPM -> alle 0,5 s
            a = int(k * 0.5 * sr)
            y[a:a + len(klick)] += 0.8 * klick
        with wave.open(wav_pfad, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (W, H),
           "-r", str(FPS), "-i", "-"]
    if mit_ton:
        cmd += ["-i", wav_pfad, "-c:a", "aac", "-shortest"]
    else:
        cmd += ["-an"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", pfad]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0, "ffmpeg fehlgeschlagen"
    if mit_ton and os.path.exists(wav_pfad):
        os.remove(wav_pfad)


# ---- Videos fuer die Passung von Bild und Ton: weisse Blitze (2 Bilder) und Klick-Toene
DAUER_BT = 8.0
KLICKS_A = [0.60, 1.10, 1.45, 2.20, 2.60, 3.40, 3.75, 4.50, 5.20, 5.55, 6.30, 6.90, 7.40]    # unregelmaessig
BLITZE_B = [0.85, 1.30, 2.00, 2.45, 3.10, 3.95, 4.30, 5.00, 5.85, 6.55, 7.10]               # nicht auf den Klicks
KLICKS_120 = [0.5 * k for k in range(1, 15)]


def schreibe_blitzvideo(pfad, blitze, klicks, ton_versatz=0.0, stumm_spur=False, ohne_ton=False):
    rng = np.random.RandomState(7)
    bg = np.clip(np.zeros((H, W, 3), np.float32) + 50 + rng.randint(0, 40, (H, W, 1)), 0, 255).astype(np.uint8)
    n = int(DAUER_BT * FPS)
    weiss = set()
    for t in blitze:
        weiss.update([int(round(t * FPS)), int(round(t * FPS)) + 1])
    wav_pfad = pfad + ".wav"
    sr = 22050
    y = np.zeros(int(DAUER_BT * sr), np.float32)
    if not stumm_spur:
        klick = (np.sin(2 * np.pi * 1000 * np.arange(int(0.03 * sr)) / sr) * np.hanning(int(0.03 * sr))).astype(np.float32)
        for t in klicks:
            a = int((t + ton_versatz) * sr)
            if 0 <= a and a + len(klick) < len(y):
                y[a:a + len(klick)] += 0.8 * klick
    with wave.open(wav_pfad, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-"]
    cmd += ["-an"] if ohne_ton else ["-i", wav_pfad, "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", pfad]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        f = bg.copy()
        x = int(10 + (i / n) * 300)
        f[200:230, x:x + 20] = (40, 120, 200)          # kleiner wandernder Balken: Grundbewegung
        if i in weiss:
            f[:] = 255
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0, "ffmpeg fehlgeschlagen"
    os.remove(wav_pfad)


def pruefe_vertrag(d):
    for k in ("video", "schnitte", "szenen", "schnittrhythmus", "bewegung", "pro_szene", "ton"):
        assert k in d, "Schluessel fehlt: " + k
    for k in ("pfad", "dauer", "breite", "hoehe", "fps", "hat_ton"):
        assert k in d["video"]
    for s in d["szenen"]:
        assert set(s) >= {"nr", "start", "ende", "dauer"}
    assert abs(d["szenen"][0]["start"]) < 1e-6 and abs(d["szenen"][-1]["ende"] - d["video"]["dauer"]) < 0.05
    for a, b in zip(d["szenen"], d["szenen"][1:]):
        assert abs(a["ende"] - b["start"]) < 1e-6, "Szenen nicht lueckenlos"
    assert set(d["schnittrhythmus"]) >= {"anzahl", "szenen_pro_10s", "median_dauer", "kuerzeste", "laengste", "einschaetzung"}
    assert d["bewegung"]["hz"] == 10 and all(0 <= v <= 1 for v in d["bewegung"]["energie"])
    for k in d["bewegung"]["kamera"]:
        assert set(k) >= {"start", "ende", "art", "richtung", "staerke"}
        assert k["art"] in ("stand", "schwenk", "zoom", "wackeln")
    for p in d["pro_szene"]:
        assert set(p) >= {"nr", "bewegung_mittel", "bewegung_spitze", "bewegung_spitze_zeit", "verlauf", "kamera",
                          "palette", "helligkeit", "saettigung"}
        assert len(p["palette"]) == 5 and all(c.startswith("#") and len(c) == 7 for c in p["palette"])
        assert p["verlauf"] in ("ruhig", "gleichmaessig", "anschwellend", "abklingend", "stoss_dann_ruhe", "unruhig")
    if d["ton"] is not None:
        t = d["ton"]
        assert set(t) >= {"tempo_bpm", "beats", "lautstaerke", "schnitte_auf_beat", "energie_verlauf", "sprache",
                          "sprache_sprache"}
        assert t["lautstaerke"]["hz"] == 10 and all(0 <= v <= 1 for v in t["lautstaerke"]["wert"])


def bilder_pruefen(ordner, d):
    fehlend = []
    if not os.path.isfile(os.path.join(ordner, "zeitachse.png")):
        fehlend.append("zeitachse.png")
    for s in d["szenen"]:
        p = os.path.join(ordner, "streifen", "szene_%02d.jpg" % s["nr"])
        if not os.path.isfile(p):
            fehlend.append(p)
        if s["dauer"] >= 0.5 and not os.path.isfile(os.path.join(ordner, "spuren", "szene_%02d.jpg" % s["nr"])):
            fehlend.append("spur %d" % s["nr"])
    for j in range(1, len(d["schnitte"]) + 1):
        p = os.path.join(ordner, "uebergaenge", "schnitt_%02d.jpg" % j)
        if not os.path.isfile(p):
            fehlend.append(p)
    return fehlend


def pruefe_kamerafluss():
    # The demo has moving objects and hard cuts but no camera motion.
    pfad = os.path.join(AUS, "demo_kamera.mp4")
    demo_clip(pfad)
    bilder, fps, _, _ = anker.lies_klein(pfad, None)
    schnitte, _ = anker.erkenne_schnitte(bilder, fps)
    grenzen = [0, *schnitte, len(bilder)]
    bew = anker.berechne_bewegung(bilder, fps, list(zip(grenzen, grenzen[1:])))
    arten, _ = anker.bestimme_kamera(bew)
    pruefe("Beispielgrafik: Bewegung ohne Kamerafahrt",
           set(arten) == {"stand"} and max(bew["energie"]) > 0, str(set(arten)))

    # A real full-frame zoom must still be measured, in either direction.
    rng = np.random.default_rng(7)
    h, b = 72, 128
    textur = rng.integers(0, 256, (h, b, 3), dtype=np.uint8)
    for rate, richtung in [(0.012, "ein"), (-0.009, "aus")]:
        frames = []
        for i in range(30):
            matrix = cv2.getRotationMatrix2D((b / 2, h / 2), 0, 1 + i * rate)
            frames.append(cv2.warpAffine(textur, matrix, (b, h), borderMode=cv2.BORDER_REFLECT))
        bew = anker.berechne_bewegung(np.stack(frames), 30, [(0, len(frames))])
        arten, _ = anker.bestimme_kamera(bew)
        pruefe("Ganzbild-Zoom: " + richtung,
               set(arten) == {"zoom"} and np.all(np.sign(bew["zoom"]) == np.sign(rate)))


def pruefe_werkzeuge(video):
    for fehlend in ("ffmpeg", "ffprobe", "both"):
        def which(name):
            return None if fehlend in (name, "both") else name

        with patch("shutil.which", side_effect=which):
            try:
                anker.pruefe_werkzeuge()
            except FileNotFoundError as e:
                namen = ("ffmpeg", "ffprobe") if fehlend == "both" else (fehlend,)
                pruefe("Fehlende Werkzeuge: " + fehlend,
                       str(e).startswith("Nicht gefunden: " + ", ".join(namen) + ".")
                       and "install" in str(e))
            else:
                pruefe("Fehlende Werkzeuge: " + fehlend, False)
    with patch("shutil.which", side_effect=lambda name: name):
        anker.pruefe_werkzeuge()
        pruefe("Werkzeuge vorhanden", True)

    # Exercise both real CLI entry points with a valid video but an empty PATH.
    for script, flags in (
        ("anker.py", []),
        ("erleben.py", ["--nur-anker", "--ohne-verborgen"]),
    ):
        with tempfile.TemporaryDirectory() as tmp:
            aus = os.path.join(tmp, "bericht")
            env = dict(os.environ, PATH=tmp, VIDEO_SENSE_OUT=os.path.join(tmp, "default"))
            args = [sys.executable, os.path.join(PROJ, script), video]
            args += [aus] if script == "anker.py" else ["--ausgabe", aus]
            args += flags + ["--ohne-sprache", "--ohne-klang", "--ohne-musik"]
            result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=120)
            pruefe(script + ": kein Bericht ohne ffmpeg/ffprobe",
                   result.returncode != 0 and "ffmpeg" in result.stderr
                   and "ffprobe" in result.stderr and not os.path.exists(aus)
                   and not os.path.exists(env["VIDEO_SENSE_OUT"]), result.stderr.strip())


def main():
    os.makedirs(AUS, exist_ok=True)
    pruefe_kamerafluss()
    mit = os.path.join(AUS, "synth_mit_ton.mp4")
    ohne = os.path.join(AUS, "synth_ohne_ton.mp4")
    schreibe_video(mit, True)
    schreibe_video(ohne, False)
    pruefe_werkzeuge(mit)

    out1 = os.path.join(AUS, "synth_mit_ton")
    d = anker.analysiere(mit, out1, sprache=False, klang=False)
    try:
        pruefe_vertrag(d)
        pruefe("JSON entspricht Vertrag", True)
    except AssertionError as e:
        pruefe("JSON entspricht Vertrag", False, str(e))
    with open(os.path.join(out1, "anker.json"), encoding="utf-8") as fh:
        j = json.load(fh)
    pruefe("anker.json lesbar, gleiche Schnitte", j["schnitte"] == d["schnitte"])

    sc = d["schnitte"]
    pruefe("genau 2 Schnitte", len(sc) == 2, str(sc))
    if len(sc) == 2:
        pruefe("Schnitt 1 bei 2,0 s (+-0,1)", abs(sc[0] - 2.0) <= 0.1, str(sc[0]))
        pruefe("Schnitt 2 bei 4,0 s (+-0,1)", abs(sc[1] - 4.0) <= 0.1, str(sc[1]))
    pruefe("3 Szenen", len(d["szenen"]) == 3)
    if len(d["pro_szene"]) == 3:
        m = [p["bewegung_mittel"] for p in d["pro_szene"]]
        pruefe("Szene 2 hat niedrigste Bewegung", m[1] < m[0] and m[1] < m[2], str(m))
        pruefe("Szene 3 Verlauf = stoss_dann_ruhe", d["pro_szene"][2]["verlauf"] == "stoss_dann_ruhe",
               d["pro_szene"][2]["verlauf"])
        pruefe("Szene 1 Verlauf = gleichmaessig", d["pro_szene"][0]["verlauf"] == "gleichmaessig",
               d["pro_szene"][0]["verlauf"])
        pruefe("Szene 2 Verlauf = ruhig", d["pro_szene"][1]["verlauf"] == "ruhig", d["pro_szene"][1]["verlauf"])
        st = d["pro_szene"][2]["bewegung_spitze_zeit"]
        pruefe("Szene 3 Spitze in den ersten 0,6 s", 4.0 <= st <= 4.6, str(st))
    ton = d["ton"]
    pruefe("Ton vorhanden", ton is not None)
    if ton:
        bpm = ton["tempo_bpm"]
        ok = bpm is not None and (abs(bpm - 120) <= 4)
        halb_doppelt = bpm is not None and (abs(bpm - 60) <= 2 or abs(bpm - 240) <= 8)
        pruefe("Tempo 120 +-4 BPM", ok or halb_doppelt, "%s (%s)" % (bpm, "direkt" if ok else "Halb-/Doppeltempo"))
    fehl = bilder_pruefen(out1, d)
    pruefe("alle Bilddateien vorhanden", not fehl, str(fehl))

    out2 = os.path.join(AUS, "synth_ohne_ton")
    d2 = anker.analysiere(ohne, out2, sprache=True, klang=False)
    pruefe("ohne Tonspur: ton ist null", d2["ton"] is None and d2["video"]["hat_ton"] is False)
    pruefe("ohne Tonspur: Vertrag", (lambda: (pruefe_vertrag(d2), True)[1])())

    try:
        anker.analysiere(os.path.join(AUS, "gibt_es_nicht.mp4"), os.path.join(AUS, "x"))
        pruefe("fehlende Datei -> FileNotFoundError", False)
    except FileNotFoundError:
        pruefe("fehlende Datei -> FileNotFoundError", True)

    # ---- Kleine Vordergrundwechsel bei gleichbleibendem dunklem Hintergrund
    from scripts.make_examples import demo_clip
    dunkel = os.path.join(AUS, "synth_dunkel.mp4")
    demo_clip(dunkel, backgrounds=[(18, 18, 18)] * 4)
    klein, fps, _, _ = anker.lies_klein(dunkel, None)
    cuts, _ = anker.erkenne_schnitte(klein, fps)
    zeiten = [c / fps for c in cuts]
    pruefe("Dunkler Hintergrund: genau 3 Schnitte bei 3, 6, 9 s",
           len(zeiten) == 3 and all(abs(a - b) <= 0.1 for a, b in zip(zeiten, (3, 6, 9))),
           str(zeiten))

    # ---- Text and graphic overlays on a constant background are not cuts.
    # Work directly on the reduced frames used by the detector to isolate the
    # relaxed threshold; the encoded dark demo above exercises the full path.
    first = np.full((72, 128, 3), (0, 90, 0), np.uint8)
    cv2.putText(first, "FIRST", (4, 26), cv2.FONT_HERSHEY_DUPLEX, .65,
                (238, 238, 238), 1, cv2.LINE_AA)
    second = first.copy()
    cv2.putText(second, "SECOND", (4, 56), cv2.FONT_HERSHEY_DUPLEX, .7,
                (140, 140, 140), 1, cv2.LINE_AA)

    blank = np.zeros_like(first)
    title = blank.copy()
    cv2.putText(title, "SECOND", (4, 56), cv2.FONT_HERSHEY_DUPLEX, .65,
                (140, 140, 140), 1, cv2.LINE_AA)

    sliding = np.full_like(first, (25, 110, 210))
    cv2.putText(sliding, "FIRST", (4, 26), cv2.FONT_HERSHEY_DUPLEX, .65,
                (238, 238, 238), 1, cv2.LINE_AA)
    bars = np.full_like(sliding, (25, 110, 210))
    cv2.putText(bars, "FIRST", (3, 26), cv2.FONT_HERSHEY_DUPLEX, .65,
                (238, 238, 238), 1, cv2.LINE_AA)
    cv2.rectangle(bars, (4, 40), (65, 45), (60, 200, 30), -1)
    cv2.rectangle(bars, (4, 50), (50, 55), (60, 200, 30), -1)

    # Unlike an overlay, this small foreground is really replaced.
    square = np.full_like(first, (18, 18, 18))
    cv2.rectangle(square, (5, 16), (26, 43), (40, 40, 230), -1)
    circle = np.full_like(first, (18, 18, 18))
    cv2.circle(circle, (70, 32), 9, (230, 160, 30), -1)

    for name, a, b, expected in (
        ("Zweite Textzeile", first, second, []),
        ("Text auf leerem Hintergrund", blank, title, []),
        ("Textbewegung und neue Balken", sliding, bars, []),
        ("Vordergrund wirklich ausgetauscht", square, circle, [FPS]),
    ):
        frames = np.repeat(np.stack([a, b]), FPS, axis=0)
        cuts, _ = anker.erkenne_schnitte(frames, FPS)
        pruefe(name, cuts == expected, str(cuts))

    # ---- Passung von Bild und Ton
    def bt(name, blitze, klicks, versatz=0.0, **kw):
        pf = os.path.join(AUS, name + ".mp4")
        schreibe_blitzvideo(pf, blitze, klicks, versatz, **kw)
        return anker.analysiere(pf, os.path.join(AUS, name), sprache=False, klang=False)

    dA = bt("bt_A", KLICKS_A, KLICKS_A)
    b = (dA["ton"] or {}).get("bild_ton")
    pruefe("Passung A: Feld vorhanden", b is not None)
    if b:
        pruefe("Passung A: treffer_anteil >= 0,8", b["treffer_anteil"] >= 0.8, str(b["treffer_anteil"]))
        pruefe("Passung A: z > 3", b["z"] > 3, str(b["z"]))
        pruefe("Passung A: eng", b["einschaetzung"] == "eng", b["einschaetzung"])
        pruefe("Passung A: Versatz nahe 0 (+-35 ms)", abs(b["versatz_ms"]) <= 35, str(b["versatz_ms"]))
        pruefe("Passung A: Felder vollstaendig", set(b) >= {"bild_ereignisse", "ton_ereignisse", "treffer_anteil",
               "zufall_anteil", "z", "versatz_ms", "korrelation", "einschaetzung", "ereignisse"} and
               all(set(e) == {"t", "treffer"} for e in b["ereignisse"]), "")
        pruefe("Passung A: Bild-Ereignisse ~ 13", 11 <= b["bild_ereignisse"] <= 15, str(b["bild_ereignisse"]))
    pruefe("zeitachse.png mit Marken geschrieben", os.path.getsize(os.path.join(AUS, "bt_A", "zeitachse.png")) > 5000)

    dB = bt("bt_B", BLITZE_B, KLICKS_A)
    b = (dB["ton"] or {}).get("bild_ton")
    pruefe("Passung B: nicht eng", b is not None and b["einschaetzung"] != "eng", str(b and b["einschaetzung"]))
    pruefe("Passung B: z klein (< 2)", b is not None and b["z"] < 2, str(b and b["z"]))

    dV = bt("bt_A100", KLICKS_A, KLICKS_A, 0.1)
    b = (dV["ton"] or {}).get("bild_ton")
    pruefe("Ton um 100 ms spaeter: Versatz 100 +-35 ms", b is not None and abs(b["versatz_ms"] - 100) <= 35,
           str(b and b["versatz_ms"]))
    pruefe("Ton um 100 ms spaeter: bleibt eng", b is not None and b["einschaetzung"] == "eng", str(b and b["einschaetzung"]))

    dS = bt("bt_stumm", KLICKS_A, KLICKS_A, stumm_spur=True)
    pruefe("Stumme Tonspur: bild_ton ist null, kein Absturz", dS["ton"] is None or dS["ton"].get("bild_ton") is None)
    dO = bt("bt_ohne", KLICKS_A, KLICKS_A, ohne_ton=True)
    pruefe("Ohne Tonspur: ton null (kein bild_ton)", dO["ton"] is None)

    wenig = bt("bt_wenig", [2.0, 5.0], KLICKS_A)
    b = (wenig["ton"] or {}).get("bild_ton")
    pruefe("Unter 6 Bild-Ereignissen: zu wenig Ereignisse", b is not None and b["einschaetzung"] == "zu wenig Ereignisse",
           str(b and b["einschaetzung"]))

    # ---- Klang (Messwerte immer, Stichworte nur wenn das Modell ladbar ist)
    dK = anker.analysiere(os.path.join(AUS, "bt_A.mp4"), os.path.join(AUS, "bt_A_klang"), sprache=False, klang=True)
    kl = (dK["ton"] or {}).get("klang")
    pruefe("Klang: Messwerte vorhanden", bool(kl) and set(kl["messwerte"]) >= {"helligkeit", "helligkeit_hz", "bass_anteil",
           "perkussiv_anteil", "ereignisse_pro_s", "dynamik_db"}, str(kl and kl["messwerte"]))
    if kl:
        print("      Gehoert:", kl.get("gehoert"), kl["modell"])
        pruefe("Klang: Feld gehoert vorhanden (Text oder None)", "gehoert" in kl and (kl["gehoert"] is None
               or (isinstance(kl["gehoert"], str) and kl["modell"])))
    dK2 = anker.analysiere(os.path.join(AUS, "bt_A.mp4"), os.path.join(AUS, "bt_A_klang"), sprache=False, klang=False)
    pruefe("--ohne-klang: nur Messwerte", dK2["ton"]["klang"]["modell"] is None and dK2["ton"]["klang"]["gehoert"] is None)
    pruefe("woerter-Feld vorhanden (Liste)", isinstance(dK["ton"].get("woerter"), list))

    schlecht = [n for n, ok in ergebnisse if not ok]
    print("\n%d Pruefungen, %d fehlgeschlagen" % (len(ergebnisse), len(schlecht)))
    return 1 if schlecht else 0


if __name__ == "__main__":
    sys.exit(main())
