# -*- coding: utf-8 -*-
"""anker.py - gemessene Fakten (Anker) und Bilder zu einem Video.

Aufruf:  python anker.py <video> <ausgabeordner> [--ohne-sprache] [--ohne-klang] [--ohne-musik|--no-music]
Import:  from anker import analysiere; d = analysiere(video, ausgabeordner, sprache=True, klang=True, musik=True)

Schreibt anker.json, zeitachse.png, streifen/, uebergaenge/, spuren/ in den Ausgabeordner.
"""
import os
import sys
import json
import math
import time
import shutil
import subprocess
import tempfile

import numpy as np
import cv2

HZ = 10                  # Abtastrate der Kurven
KLEIN = 128              # lange Seite der Analysebilder
MITTEL = 320             # lange Seite der Bilder fuer die Ausgabe
MIN_SCHNITT_ABSTAND = 0.15
AUSGABE_MAX = 2000       # lange Seite der Streifen-/Uebergangsbilder


# ----------------------------------------------------------------------------
# Hilfen
# ----------------------------------------------------------------------------
def r(x, n=3):
    if x is None:
        return None
    return round(float(x), n)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(str(type(o)))


def pruefe_werkzeuge():
    """Raise a clear error if required external media tools are missing."""
    fehlend = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    if fehlend:
        raise FileNotFoundError(
            "Nicht gefunden: " + ", ".join(fehlend) + ". "
            "Bitte FFmpeg installieren (install FFmpeg) und zum PATH hinzufuegen.\n"
            "Windows: winget install Gyan.FFmpeg   macOS: brew install ffmpeg   "
            "Linux: sudo apt install ffmpeg")


def sonde(video):
    """ffprobe: fps, Dauer, Tonspur."""
    info = {"fps": None, "dauer": None, "hat_ton": False}
    try:
        p = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", video],
            capture_output=True, text=True, timeout=60)
        j = json.loads(p.stdout or "{}")
        for s in j.get("streams", []):
            if s.get("codec_type") == "video" and info["fps"] is None:
                a = s.get("avg_frame_rate", "0/1")
                try:
                    zaehler, nenner = a.split("/")
                    if float(nenner) != 0 and float(zaehler) > 0:
                        info["fps"] = float(zaehler) / float(nenner)
                except Exception:
                    pass
            if s.get("codec_type") == "audio":
                info["hat_ton"] = True
        try:
            info["dauer"] = float(j.get("format", {}).get("duration"))
        except Exception:
            pass
    except Exception:
        pass
    return info


def lies_klein(video, fps_vorgabe):
    """Erster Durchlauf: alle Bilder verkleinert (BGR)."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError("Video konnte nicht geoeffnet werden: " + video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1 or fps > 240:
        fps = fps_vorgabe or 25.0
    klein = []
    b = h = None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if b is None:
            h, b = fr.shape[:2]
            f = KLEIN / float(max(h, b))
            kw, kh = max(8, int(round(b * f))), max(8, int(round(h * f)))
        klein.append(cv2.resize(fr, (kw, kh), interpolation=cv2.INTER_AREA))
    cap.release()
    if not klein:
        raise RuntimeError("Video enthaelt keine lesbaren Bilder: " + video)
    return np.stack(klein), float(fps), int(b), int(h)


# ----------------------------------------------------------------------------
# Schnitte
# ----------------------------------------------------------------------------
def _foreground_replaced(before, after):
    """Evidence for a cut on a dominant shared background, not an added overlay."""
    a = before.astype(np.int16)
    b = after.astype(np.int16)
    bg = np.median(a.reshape(-1, 3), axis=0).astype(np.int16)
    old_fg = np.max(np.abs(a - bg), axis=2) > 24
    new_fg = np.max(np.abs(b - bg), axis=2) > 24
    # Restrict the relaxed detector to an actual shared, dominant background.
    if old_fg.mean() > 0.5 or new_fg.mean() > 0.5 or old_fg.mean() < 0.005:
        return False

    # A little translation or codec ringing should not count as replacement.
    # Match old foreground colours within one pixel in the new small frame.
    h, w = old_fg.shape
    padded = np.pad(b, ((1, 1), (1, 1), (0, 0)), mode="edge")
    match = np.zeros_like(old_fg)
    for dy in range(3):
        for dx in range(3):
            diff = np.max(np.abs(a - padded[dy:dy + h, dx:dx + w]), axis=2)
            match |= diff <= 24

    # Most of the previous foreground must disappear or change its colour.
    return np.count_nonzero(old_fg & ~match) > 0.6 * np.count_nonzero(old_fg)


def erkenne_schnitte(klein, fps):
    """Gibt (Schnitt-Bildindizes, d) zurueck; Index = erstes Bild der neuen Szene."""
    n = len(klein)
    d = np.zeros(n, dtype=np.float32)
    hd = np.zeros(n, dtype=np.float32)
    if n < 2:
        return [], d
    hist_alt = None
    for i in range(n):
        hs = []
        for c in range(3):
            hh = cv2.calcHist([klein[i]], [c], None, [16], [0, 256]).ravel()
            hs.append(hh / hh.sum())
        hist = np.concatenate(hs)
        if i > 0:
            d[i] = np.abs(klein[i].astype(np.int16) - klein[i - 1].astype(np.int16)).mean()
            hd[i] = 0.5 * np.abs(hist - hist_alt).sum() / 3.0
        hist_alt = hist
    kand = []
    for i in range(1, n):
        lo, hi = max(1, i - 8), min(n, i + 9)
        fenster = np.concatenate([d[lo:i], d[i + 1:hi]])
        ref = float(np.median(fenster)) if len(fenster) else 0.0
        normal = d[i] >= max(10.0, 3.0 * ref + 4.0) and (hd[i] >= 0.10 or d[i] >= 30.0)
        # A shared background dilutes both whole-frame scores. Allow a
        # smaller jump only when the histogram changes AND it stands out
        # more strongly from the surrounding motion.
        foreground = hd[i] >= 0.06 and d[i] >= max(6.0, 3.5 * ref + 2.0)
        if normal or (foreground and _foreground_replaced(klein[i - 1], klein[i])):
            kand.append(i)
    kand.sort(key=lambda i: -d[i])
    abstand = int(math.ceil(MIN_SCHNITT_ABSTAND * fps))
    gewaehlt = []
    for i in kand:
        if all(abs(i - j) >= abstand for j in gewaehlt):
            gewaehlt.append(i)
    gewaehlt.sort()
    return gewaehlt, d


# ----------------------------------------------------------------------------
# Bewegung
# ----------------------------------------------------------------------------
def berechne_bewegung(klein, fps, szenen_fr):
    """Optischer Fluss 10x pro Sekunde. Gibt Dict mit Reihen pro Abtastwert zurueck."""
    n = len(klein)
    dauer = n / fps
    nb = max(1, int(math.ceil(dauer * HZ - 1e-6)))
    s = max(1, int(round(fps / 20.0)))
    dt = s / fps
    grau = None
    lang = float(max(klein.shape[1], klein.shape[2]))
    energie = np.zeros(nb)
    tx = np.zeros(nb)
    ty = np.zeros(nb)
    zoom = np.zeros(nb)
    gueltig = np.zeros(nb, dtype=bool)
    szene_von_bin = np.zeros(nb, dtype=int)
    starts = [a for a, _ in szenen_fr]
    h, b = klein.shape[1:3]
    yy, xx = np.mgrid[0:h:2, 0:b:2]
    xc = (xx - b / 2.0).astype(np.float32).ravel() / lang
    yc = (yy - h / 2.0).astype(np.float32).ravel() / lang
    radius2 = xc ** 2 + yc ** 2
    radius2[radius2 == 0] = 1.0  # At the image centre the radial projection is zero.
    cache = {}

    def g(i):
        if i not in cache:
            cache[i] = cv2.cvtColor(klein[i], cv2.COLOR_BGR2GRAY)
            if len(cache) > 12:
                cache.pop(next(iter(cache)))
        return cache[i]

    for k in range(nb):
        tc = (k + 0.5) / HZ
        fc = min(n - 1, int(tc * fps))
        m = max(i for i, st in enumerate(starts) if st <= fc)
        szene_von_bin[k] = m
        ss, se = szenen_fr[m]
        fi = int(round(tc * fps - s / 2.0))
        fi = max(fi, ss)
        fj = fi + s
        if fj > se - 1:
            fj = se - 1
            fi = fj - s
        if fi < ss:
            continue
        fl = cv2.calcOpticalFlowFarneback(g(fi), g(fj), None, 0.5, 3, 15, 3, 5, 1.2, 0)
        u = fl[..., 0]
        v = fl[..., 1]
        mag = np.sqrt(u * u + v * v)
        flach = np.sort(mag.ravel())
        top = flach[int(len(flach) * 0.95):]
        roh = 0.5 * (float(mag.mean()) + float(top.mean() if len(top) else 0.0))
        speed = roh / lang / dt
        energie[k] = 1.0 - math.exp(-speed / 0.35)
        mu, mv = float(np.median(u)), float(np.median(v))
        tx[k] = mu / lang / dt
        ty[k] = mv / lang / dt
        uu = (u[::2, ::2].ravel() - mu) / lang
        vv = (v[::2, ::2].ravel() - mv) / lang
        # A zoom expands or contracts the whole frame. Local foreground flow can
        # dominate a sum (especially near the edges), but not the median radial rate.
        zoom[k] = float(np.median((uu * xc + vv * yc) / radius2)) / dt
        gueltig[k] = True
    return {"energie": energie, "tx": tx, "ty": ty, "zoom": zoom, "gueltig": gueltig,
            "szene_von_bin": szene_von_bin, "nb": nb}


def fuelle_ungueltige(bew):
    """Ungueltige Abtastwerte (z. B. sehr kurze Szenen) mit Nachbarwert derselben Szene fuellen, sonst 0."""
    nb = bew["nb"]
    for k in range(nb):
        if bew["gueltig"][k]:
            continue
        m = bew["szene_von_bin"][k]
        for dist in range(1, nb):
            for kk in (k - dist, k + dist):
                if 0 <= kk < nb and bew["gueltig"][kk] and bew["szene_von_bin"][kk] == m:
                    for key in ("energie", "tx", "ty", "zoom"):
                        bew[key][k] = bew[key][kk]
                    break
            else:
                continue
            break


def bestimme_kamera(bew):
    """Pro Abtastwert Kamerabewegung benennen, dann zu Abschnitten zusammenfassen."""
    nb = bew["nb"]
    tx, ty, zoom = bew["tx"], bew["ty"], bew["zoom"]
    tsp = np.sqrt(tx ** 2 + ty ** 2)
    art = []
    for k in range(nb):
        z = abs(zoom[k]) > 0.12
        t = tsp[k] > 0.06
        if z and t:
            if abs(zoom[k]) * 0.5 > tsp[k]:
                t = False
            else:
                z = False
        art.append("zoom" if z else ("schwenk" if t else "stand"))
    # Wackeln: viel Weg, aber kaum Netto-Verschiebung im 0,5-s-Fenster
    for k in range(nb):
        lo, hi = max(0, k - 2), min(nb, k + 3)
        if hi - lo < 4:
            continue
        sa = float(tsp[lo:hi].sum())
        netto = float(np.hypot(tx[lo:hi].sum(), ty[lo:hi].sum()))
        if sa / (hi - lo) > 0.04 and netto < 0.4 * sa and art[k] != "zoom":
            art[k] = "wackeln"
    # Mehrheitsfilter ueber 3 (ohne Szenengrenzen zu beachten ist unkritisch)
    glatt = list(art)
    for k in range(1, nb - 1):
        if art[k - 1] == art[k + 1] and art[k] != art[k - 1]:
            glatt[k] = art[k - 1]
    art = glatt
    return art, tsp


def richtung_text(art, tx, ty, zoom):
    if art == "zoom":
        return "ein" if zoom > 0 else "aus"
    if art == "schwenk":
        # Inhalt bewegt sich nach rechts -> Kamera schwenkt nach links
        teile = []
        ax, ay = abs(tx), abs(ty)
        if ax >= 0.5 * ay:
            teile.append("links" if tx > 0 else "rechts")
        if ay >= 0.5 * ax:
            teile.append("oben" if ty > 0 else "unten")
        return "_".join(teile)
    return None


def kamera_abschnitte(bew, art, tsp, szenen_zeit):
    """Abschnitte (start, ende, art, richtung, staerke); an Szenengrenzen getrennt."""
    nb = bew["nb"]
    abschn = []
    k = 0
    dauer = szenen_zeit[-1][1]
    while k < nb:
        m = bew["szene_von_bin"][k]
        j = k
        while j + 1 < nb and art[j + 1] == art[k] and bew["szene_von_bin"][j + 1] == m:
            j += 1
        a = art[k]
        sl = slice(k, j + 1)
        sx, sy, sz = float(bew["tx"][sl].mean()), float(bew["ty"][sl].mean()), float(bew["zoom"][sl].mean())
        if a == "stand":
            st = 0.0
        else:
            st = float(np.mean(np.maximum(tsp[sl], 0.5 * np.abs(bew["zoom"][sl])))) / 0.5
        start = max(k / HZ, szenen_zeit[m][0])
        ende = min((j + 1) / HZ, szenen_zeit[m][1], dauer)
        if ende > start:
            abschn.append({"start": r(start), "ende": r(ende), "art": a,
                           "richtung": richtung_text(a, sx, sy, sz), "staerke": r(min(1.0, st))})
        k = j + 1
    return abschn


def klassifiziere_verlauf(s):
    s = np.asarray(s, dtype=float)
    n = len(s)
    if n == 0:
        return "ruhig"
    m = float(s.mean())
    mx = float(s.max())
    # Nur wirklich stille Szenen sind "ruhig": die Energie ist auf das ganze Video normiert,
    # schwache, aber deutliche Bewegung (z. B. wachsende Linien) liegt oft unter 0.1.
    if mx < 0.03:
        return "ruhig"
    if n < 4:
        return "gleichmaessig" if m > 0.04 else "ruhig"
    aktiv = np.where(s >= 0.35 * mx)[0]
    erst, letzt = int(aktiv[0]), int(aktiv[-1])
    rest = max(1, int(round(n * 0.35)))
    schwanz = float(s[-rest:].mean())
    peak_pos = int(np.argmax(s))
    if schwanz < 0.15 * mx and peak_pos / n <= 0.45 and (letzt + 1) / n <= 0.65:
        # Abfall bestimmen: von letztem Wert >= 0.6*max bis erstem Wert < 0.2*max danach
        hoch = np.where(s >= 0.6 * mx)[0]
        l_hoch = int(hoch[hoch >= peak_pos].max()) if len(hoch) else peak_pos
        nach = np.where(s[l_hoch:] < 0.2 * mx)[0]
        abfall = int(nach[0]) if len(nach) else n
        if abfall <= 3:
            return "stoss_dann_ruhe"
        # laengere Bewegung, die dann ganz zum Stillstand kommt
        return "bewegung_dann_stillstand" if schwanz < 0.05 * mx else "abklingend"
    cv = float(s.std()) / (m + 1e-9)
    x = np.arange(n) - (n - 1) / 2.0
    steigung = float((x * (s - m)).sum() / (x * x).sum()) * n / (m + 1e-9)
    if steigung > 0.8:
        return "anschwellend"
    if steigung < -0.8:
        return "abklingend"
    if cv < 0.45:
        return "gleichmaessig"
    return "unruhig"


# ----------------------------------------------------------------------------
# Farben
# ----------------------------------------------------------------------------
def farben_szene(klein, a, b):
    idx = np.unique(np.linspace(a, b - 1, min(8, max(1, b - a))).round().astype(int))
    pix = np.concatenate([klein[i].reshape(-1, 3) for i in idx])
    hsv = np.concatenate([cv2.cvtColor(klein[i], cv2.COLOR_BGR2HSV).reshape(-1, 3) for i in idx]).astype(np.float32)
    helligkeit = float(hsv[:, 2].mean()) / 255.0
    saett = float(hsv[:, 1].mean()) / 255.0
    if len(pix) > 6000:
        pix = pix[np.linspace(0, len(pix) - 1, 6000).astype(int)]
    daten = pix.astype(np.float32)
    k = 5
    if len(np.unique(daten, axis=0)) < k:
        zentren = np.unique(daten, axis=0)
        zaehl = np.ones(len(zentren))
    else:
        cv2.setRNGSeed(0)
        _, lab, zentren = cv2.kmeans(daten, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                     1, cv2.KMEANS_PP_CENTERS)
        zaehl = np.bincount(lab.ravel(), minlength=len(zentren))
    ordnung = np.argsort(-zaehl)
    pal = []
    for i in ordnung:
        bb, gg, rr = [int(round(v)) for v in zentren[i]]
        pal.append("#%02x%02x%02x" % (rr, gg, bb))
    while len(pal) < 5:
        pal.append(pal[-1])
    return pal[:5], helligkeit, saett


# ----------------------------------------------------------------------------
# Ton
# ----------------------------------------------------------------------------
def analysiere_ton(video, schnitte, dauer, sprache, zeitgeber, bild=None, klang=True, bewegung=None, musik=True):
    import librosa
    tmp = tempfile.mkdtemp(prefix="anker_")
    wav = os.path.join(tmp, "ton.wav")
    try:
        p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "22050",
                            "-c:a", "pcm_s16le", wav], capture_output=True, text=True, timeout=300)
        if p.returncode != 0 or not os.path.exists(wav) or os.path.getsize(wav) < 100:
            return None
        sr = 22050
        y, _ = librosa.load(wav, sr=sr, mono=True)
        if len(y) < sr // 5:
            return None
        env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo, beat_fr = librosa.beat.beat_track(onset_envelope=env, sr=sr)
        beats = librosa.frames_to_time(beat_fr, sr=sr)
        tempo = float(np.atleast_1d(tempo)[0])
        if not np.isfinite(tempo) or tempo <= 0 or len(beats) < 2:
            tempo, beats = None, np.array([])
        hop = sr // HZ
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
        mx = float(rms.max()) if len(rms) else 0.0
        wert = rms / mx if mx > 1e-6 else np.zeros_like(rms)
        tol = 0.08
        if len(schnitte) and len(beats):
            tr = sum(1 for t in schnitte if float(np.min(np.abs(beats - t))) <= tol)
            anteil = tr / len(schnitte)
        else:
            anteil = None
        sprache_liste, sprache_sprache, woerter = [], None, []
        if sprache:
            sprache_liste, sprache_sprache, woerter = erkenne_sprache_woerter(wav)
        # Passung von Bild und Ton (tonbild.py) und Klang (klang.py); beides darf die Analyse nie abbrechen
        bild_ton, klang_feld = None, None
        ton_ev = None
        try:
            import tonbild
            ton_ev = tonbild.ton_ereignisse(y, sr)
            if bild is not None:
                bild_ton = tonbild.passung(bild, ton_ev, dauer)
        except Exception as e:
            print("Warnung: Passung von Bild und Ton fehlgeschlagen: %s" % e, file=sys.stderr)
        try:
            import klang as klang_modul
            nz = len(ton_ev["zeiten"]) if ton_ev else None
            klang_feld = klang_modul.beschreibe(y, sr, nz, dauer, mit_modell=klang)
        except Exception as e:
            print("Warnung: Klangbeschreibung fehlgeschlagen: %s" % e, file=sys.stderr)
        # Musik (musik.py, Analyse-Kern aus hoerbild/) und Vergleich mit Schnitten und Bewegung; bricht nie ab
        musik_feld, musik_hinweis = None, "aus (--ohne-musik)"
        if musik:
            try:
                import musik as musik_modul
                musik_feld, musik_hinweis = musik_modul.analysiere(
                    wav, schnitte, bewegung, HZ, dauer, sprache_liste if sprache else None)
            except Exception as e:
                print("Warnung: Musikanalyse fehlgeschlagen: %s" % e, file=sys.stderr)
                musik_feld, musik_hinweis = None, "Musikanalyse fehlgeschlagen"
        return {
            "tempo_bpm": r(tempo, 1) if tempo else None,
            "beats": [r(t, 2) for t in beats],
            "lautstaerke": {"hz": HZ, "wert": [r(v, 3) for v in wert]},
            "schnitte_auf_beat": {"anteil": r(anteil, 3) if anteil is not None else None, "toleranz_s": tol},
            "energie_verlauf": verlauf_satz(wert),
            "sprache": sprache_liste,
            "sprache_sprache": sprache_sprache,
            "woerter": woerter,
            "bild_ton": bild_ton,
            "klang": klang_feld,
            "musik": musik_feld,
            "musik_hinweis": musik_hinweis,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def verlauf_satz(w):
    w = np.asarray(w, dtype=float)
    if len(w) < 3 or float(w.max()) < 0.02:
        return "Praktisch kein Ton."
    d = np.array_split(w, 3)
    a, b, c = [float(x.mean()) for x in d]
    if max(a, b, c) < 0.08:
        return "Sehr leise durchgehend."
    if c > 1.3 * a and c >= b:
        return "Wird zum Ende hin lauter."
    if a > 1.3 * c and a >= b:
        return "Beginnt laut und wird zum Ende hin leiser."
    if b > 1.3 * a and b > 1.3 * c:
        return "Hoehepunkt in der Mitte."
    if min(a, b, c) > 0 and max(a, b, c) / min(a, b, c) < 1.3:
        return "Gleichbleibende Lautstaerke."
    return "Schwankende Lautstaerke."


_WHISPER = {}


def erkenne_sprache_woerter(wav):
    """Gibt (segmente, sprache, woerter): woerter = [{start, ende, wort}] mit Wortzeiten."""
    try:
        from faster_whisper import WhisperModel
        if "m" not in _WHISPER:
            _WHISPER["m"] = WhisperModel("small", device="cpu", compute_type="int8")
        segs, info = _WHISPER["m"].transcribe(wav, vad_filter=True, beam_size=1, word_timestamps=True)
        liste, woerter = [], []
        for sg in segs:
            t = sg.text.strip()
            if t:
                liste.append({"start": r(sg.start, 2), "ende": r(sg.end, 2), "text": t})
                for w in (sg.words or []):
                    wt = (w.word or "").strip()
                    if wt:
                        woerter.append({"start": r(w.start, 2), "ende": r(w.end, 2), "wort": wt})
        return liste, (info.language if liste else None), woerter
    except Exception as e:
        print("Warnung: Spracherkennung nicht moeglich: %s" % e, file=sys.stderr)
        return [], None, []


def erkenne_sprache(wav):
    liste, sprache, _woerter = erkenne_sprache_woerter(wav)
    return liste, sprache


# ----------------------------------------------------------------------------
# Bilder
# ----------------------------------------------------------------------------
def text_auf(img, txt, org, skala, farbe=(255, 255, 255), dicke=1):
    (tw, th), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, skala, dicke)
    x, y = org
    cv2.rectangle(img, (x - 2, y - th - 3), (x + tw + 2, y + bl), (0, 0, 0), -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, skala, farbe, dicke, cv2.LINE_AA)


def raster(kacheln, labels, kopf, spalten=None, markiert=(), maxlang=AUSGABE_MAX):
    """Kacheln (BGR) als Raster mit Zeitstempel je Bild und Kopfzeile."""
    n = len(kacheln)
    th, tw = kacheln[0].shape[:2]
    if spalten is None:
        spalten = max(1, int(round(math.sqrt(n * th / float(tw)))))
    spalten = min(spalten, n)
    zeilen = int(math.ceil(n / float(spalten)))
    kopf_h = 30
    W, H = spalten * tw, zeilen * th + kopf_h
    f = min(1.0, maxlang / float(max(W, H)))
    ntw, nth = max(8, int(tw * f)), max(8, int(th * f))
    kh = int(kopf_h)
    bild = np.zeros((zeilen * nth + kh, spalten * ntw, 3), np.uint8)
    skala = min(0.8, max(0.4, ntw / 420.0))
    for i, k in enumerate(kacheln):
        k2 = cv2.resize(k, (ntw, nth), interpolation=cv2.INTER_AREA)
        if i in markiert:
            cv2.rectangle(k2, (0, 0), (ntw - 1, nth - 1), (0, 0, 255), 3)
        text_auf(k2, labels[i], (4, nth - 6), skala, (0, 0, 255) if i in markiert else (255, 255, 255))
        z, s = divmod(i, spalten)
        bild[kh + z * nth: kh + (z + 1) * nth, s * ntw:(s + 1) * ntw] = k2
    cv2.putText(bild, kopf, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return bild


def speichere_jpg(pfad, bild):
    cv2.imwrite(pfad, bild, [cv2.IMWRITE_JPEG_QUALITY, 88])


def spur_bild(frames, zeiten, nr, start, ende):
    """Bewegungsspur: zeitlich eingefaerbte Differenzbilder ueber abgedunkeltem Standbild."""
    n = len(frames)
    grau = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.int16) for f in frames]
    leinwand = (frames[n // 2].astype(np.float32)) * 0.35
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(256, 3)
    for k in range(1, n):
        dd = np.abs(grau[k] - grau[k - 1]).astype(np.float32)
        a = np.clip((dd - 12.0) / 40.0, 0, 1)
        a = cv2.GaussianBlur(a, (5, 5), 0)[..., None] * 0.9
        farbe = lut[int(255 * k / max(1, n - 1))].astype(np.float32)
        leinwand = leinwand * (1 - a) + farbe * a
    img = np.clip(leinwand, 0, 255).astype(np.uint8)
    f = 2.0
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    leg_h, kopf_h = 34, 30
    out = np.zeros((h + leg_h + kopf_h, max(w, 360), 3), np.uint8)
    out[kopf_h:kopf_h + h, :w] = img
    cv2.putText(out, "Szene %02d  Bewegungsspur  %.2f-%.2fs" % (nr, start, ende), (6, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    lw = out.shape[1] - 12
    verlauf = lut[np.linspace(0, 255, lw).astype(int)].reshape(1, lw, 3)
    out[kopf_h + h + 3: kopf_h + h + 15, 6:6 + lw] = np.repeat(verlauf, 12, axis=0)
    cv2.putText(out, "%.2fs (frueh)" % start, (6, kopf_h + h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    t2 = "%.2fs (spaet)" % ende
    (tw, _), _ = cv2.getTextSize(t2, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(out, t2, (out.shape[1] - tw - 6, kopf_h + h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def zeichne_zeitachse(pfad, d, mitte_thumbs, kamera_art):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dauer = d["video"]["dauer"]
    BW, BH, DPI = 18.0, 7.6, 100
    fig = plt.figure(figsize=(BW, BH), dpi=DPI, facecolor="#101114")
    L, Bw = 0.05, 0.935
    ax0 = fig.add_axes([L, 0.60, Bw, 0.28], facecolor="#181a20")
    ax1 = fig.add_axes([L, 0.33, Bw, 0.22], facecolor="#181a20", sharex=ax0)
    ax2 = fig.add_axes([L, 0.08, Bw, 0.20], facecolor="#181a20", sharex=ax0)
    achsen = (ax0, ax1, ax2)
    for ax in achsen:
        ax.tick_params(colors="#c8ccd4", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#3a3e48")
    ax0.set_xlim(0, dauer)
    px_pro_s = BW * DPI * Bw / max(dauer, 1e-6)
    th_px = BH * DPI * 0.28 * 0.74
    ax0.set_ylim(0, 1)
    ax0.set_yticks([])
    ax0.tick_params(labelbottom=False)
    asp = d["video"]["breite"] / float(d["video"]["hoehe"])
    for sz in d["szenen"]:
        a, b = sz["start"], sz["ende"]
        farbe = "#2b6cb0" if sz["nr"] % 2 else "#2f855a"
        ax0.add_patch(plt.Rectangle((a, 0.0), b - a, 0.2, color=farbe, zorder=1))
        px_breite = (b - a) * px_pro_s
        voll = "S%d  %.1f-%.1fs" % (sz["nr"], a, b)
        kurz = "S%d" % sz["nr"]
        if px_breite >= len(voll) * 6.2 + 6:
            ax0.text((a + b) / 2, 0.1, voll, color="white", fontsize=8, ha="center", va="center", zorder=3,
                     clip_on=True)
        elif px_breite >= len(kurz) * 6.2 + 4:
            ax0.text((a + b) / 2, 0.1, kurz, color="white", fontsize=7, ha="center", va="center", zorder=3,
                     clip_on=True)
        tw_s = th_px * asp / px_pro_s
        thumbs = mitte_thumbs.get(sz["nr"], [])
        k = len(thumbs)
        if k == 0:
            continue
        slot = (b - a) / k
        for j, img in enumerate(thumbs):
            x0 = a + j * slot
            breite = min(tw_s, slot)
            if tw_s > slot:
                keep = slot / tw_s
                wpx = img.shape[1]
                cut = int(wpx * (1 - keep) / 2)
                img = img[:, cut:wpx - cut] if wpx - 2 * cut > 1 else img
            cx = x0 + slot / 2
            ax0.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), extent=(cx - breite / 2, cx + breite / 2, 0.22, 1.0),
                       aspect="auto", zorder=2)
    ax0.set_xlim(0, dauer)
    ax0.set_ylim(0, 1)
    for t in d["schnitte"]:
        for ax in achsen:
            ax.axvline(t, color="#ff4d4d", lw=1.0, ls="--", zorder=5)
        ax0.text(t, 1.02, "%.2f" % t, color="#ff8080", fontsize=7, rotation=90, ha="center", va="bottom",
                 clip_on=False)
    # Bewegung
    en = d["bewegung"]["energie"]
    tt = (np.arange(len(en)) + 0.5) / HZ
    ax1.fill_between(tt, 0, en, color="#f6ad55", alpha=0.35)
    ax1.plot(tt, en, color="#f6ad55", lw=1.6)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Bewegung", color="#c8ccd4")
    ax1.text(0.995, 0.82, "Kamera-Balken oben: blau Schwenk, violett Zoom, rot Wackeln", transform=ax1.transAxes,
             color="#aaa", fontsize=8, ha="right", va="top")
    ax1.tick_params(labelbottom=False)
    ax1.grid(color="#2a2d36", lw=0.6)
    farben_kam = {"schwenk": "#63b3ed", "zoom": "#b794f4", "wackeln": "#fc8181"}
    for kz in d["bewegung"]["kamera"]:
        if kz["art"] in farben_kam:
            ax1.axvspan(kz["start"], kz["ende"], ymin=0.93, ymax=1.0, color=farben_kam[kz["art"]], zorder=4)
            if kz["ende"] - kz["start"] >= 0.5:
                ax1.text((kz["start"] + kz["ende"]) / 2, 0.84, kz["art"], color=farben_kam[kz["art"]], fontsize=7,
                         ha="center", va="center")
    # Ton
    ton = d["ton"]
    if ton:
        w = ton["lautstaerke"]["wert"]
        t2 = (np.arange(len(w)) + 0.5) / HZ
        ax2.fill_between(t2, 0, w, color="#68d391", alpha=0.35)
        ax2.plot(t2, w, color="#68d391", lw=1.6)
        for bt in ton["beats"]:
            ax2.plot([bt, bt], [0, 0.14], color="#faf089", lw=1.6, zorder=6)
        for sp in ton["sprache"]:
            ax2.axvspan(sp["start"], sp["ende"], ymin=0.8, ymax=0.97, color="#9f7aea", alpha=0.9)
            ax2.text(sp["start"], 0.74, sp["text"][:40], color="#d6bcfa", fontsize=7, va="top")
        ax2.text(0.995, 0.93, "gelb: Beats  |  violett: Sprache", transform=ax2.transAxes, color="#aaa",
                 fontsize=8, ha="right", va="top")
        bt_ = ton.get("bild_ton")
        if bt_ and bt_.get("ereignisse"):
            from matplotlib.lines import Line2D
            ev = bt_["ereignisse"]
            ht = [e["t"] for e in ev if e["treffer"]]
            nt = [e["t"] for e in ev if not e["treffer"]]
            ax2.plot(ht, [0.24] * len(ht), "v", color="#4fd1c5", ms=7, zorder=7, ls="none")
            ax2.plot(nt, [0.24] * len(nt), "v", color="#f56565", ms=7, zorder=7, ls="none")
            ax2.legend(handles=[
                Line2D([], [], marker="v", color="#4fd1c5", ls="none", label="Bild-Ereignis mit Ton-Treffer"),
                Line2D([], [], marker="v", color="#f56565", ls="none", label="Bild-Ereignis ohne Ton-Treffer")],
                loc="upper left", fontsize=7, facecolor="#181a20", edgecolor="#3a3e48", labelcolor="#c8ccd4",
                framealpha=0.9)
    else:
        ax2.text(0.5, 0.5, "kein Ton", transform=ax2.transAxes, color="#888", ha="center", va="center",
                 fontsize=12)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Lautstaerke", color="#c8ccd4")
    ax2.set_xlabel("Zeit (s)", color="#c8ccd4")
    ax2.grid(color="#2a2d36", lw=0.6)
    tempo = ton["tempo_bpm"] if ton else None
    titel = "%s   %.1fs   %dx%d @ %.1f fps   %d Schnitte (rot)   Tempo: %s" % (
        os.path.basename(d["video"]["pfad"]), dauer, d["video"]["breite"], d["video"]["hoehe"], d["video"]["fps"],
        len(d["schnitte"]), ("%.0f BPM" % tempo) if tempo else "-")
    fig.text(L, 0.955, titel, color="white", fontsize=13, fontweight="bold")
    ax0.set_title("Szenen (Miniatur je Abschnitt)", color="#c8ccd4", fontsize=9, loc="left", pad=22)
    fig.savefig(pfad, dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)


# ----------------------------------------------------------------------------
# Hauptfunktion
# ----------------------------------------------------------------------------
def analysiere(video, ausgabeordner, sprache=True, klang=True, musik=True):
    t0 = time.time()
    if not video or not os.path.isfile(video):
        raise FileNotFoundError("Videodatei nicht gefunden: %s" % video)
    os.makedirs(ausgabeordner, exist_ok=True)
    for sub in ("streifen", "uebergaenge", "spuren"):
        p = os.path.join(ausgabeordner, sub)
        if os.path.isdir(p):
            for f in os.listdir(p):
                if f.lower().endswith(".jpg"):
                    os.remove(os.path.join(p, f))
        os.makedirs(p, exist_ok=True)

    info = sonde(video)
    klein, fps, breite, hoehe = lies_klein(video, info["fps"])
    n = len(klein)
    dauer = n / fps

    # --- Schnitte, Szenen
    cuts, dscore = erkenne_schnitte(klein, fps)
    grenzen = [0] + cuts + [n]
    szenen_fr = [(grenzen[i], grenzen[i + 1]) for i in range(len(grenzen) - 1)]
    szenen_zeit = [(a / fps, b / fps) for a, b in szenen_fr]
    szenen = [{"nr": i + 1, "start": r(a), "ende": r(b), "dauer": r(b - a)} for i, (a, b) in enumerate(szenen_zeit)]
    schnitte = [r(c / fps) for c in cuts]
    durs = np.array([b - a for a, b in szenen_zeit])
    pro10 = len(szenen) / dauer * 10.0
    if pro10 < 2.0:
        einsch = "ruhig"
    elif pro10 < 5.0:
        einsch = "mittel"
    elif pro10 < 10.0:
        einsch = "schnell"
    else:
        einsch = "sehr schnell"
    rhythmus = {"anzahl": len(szenen), "szenen_pro_10s": r(pro10, 2), "median_dauer": r(np.median(durs)),
                "kuerzeste": r(durs.min()), "laengste": r(durs.max()), "einschaetzung": einsch}

    # --- Bewegung
    bew = berechne_bewegung(klein, fps, szenen_fr)
    fuelle_ungueltige(bew)
    art, tsp = bestimme_kamera(bew)
    kam_abschn = kamera_abschnitte(bew, art, tsp, szenen_zeit)
    energie = bew["energie"]
    pro_szene = []
    for i, ((a, b), (ta, tb)) in enumerate(zip(szenen_fr, szenen_zeit)):
        ks = [k for k in range(bew["nb"]) if bew["szene_von_bin"][k] == i]
        s = energie[ks] if ks else np.zeros(0)
        if len(s):
            kp = ks[int(np.argmax(s))]
            spitze, spitze_zeit = float(s.max()), (kp + 0.5) / HZ
            spitze_zeit = min(max(spitze_zeit, ta), tb)
        else:
            spitze, spitze_zeit = 0.0, ta
        # Kamera der Szene: nach Dauer ueberwiegende Art, "stand" wenn < 30 % bewegt
        dauern = {}
        for kz in kam_abschn:
            if kz["start"] >= ta - 1e-6 and kz["ende"] <= tb + 1e-6:
                dauern[kz["art"]] = dauern.get(kz["art"], 0.0) + kz["ende"] - kz["start"]
        bewegt = {k: v for k, v in dauern.items() if k != "stand"}
        if bewegt and sum(bewegt.values()) >= 0.3 * (tb - ta):
            kam = max(bewegt, key=bewegt.get)
        else:
            kam = "stand"
        pal, hell, sat = farben_szene(klein, a, b)
        pro_szene.append({"nr": i + 1, "bewegung_mittel": r(s.mean() if len(s) else 0.0),
                          "bewegung_spitze": r(spitze), "bewegung_spitze_zeit": r(spitze_zeit),
                          "verlauf": klassifiziere_verlauf(s), "kamera": kam,
                          "palette": pal, "helligkeit": r(hell), "saettigung": r(sat)})

    # --- Ton
    ton = None
    if info["hat_ton"]:
        try:
            bild = None
            try:
                import tonbild
                bild = tonbild.bild_ereignisse(klein, fps)
            except Exception as e:
                print("Warnung: Bild-Ereignisse nicht berechenbar: %s" % e, file=sys.stderr)
            ton = analysiere_ton(video, [c / fps for c in cuts], dauer, sprache, None, bild=bild, klang=klang,
                                 bewegung=energie, musik=musik)
        except Exception as e:
            print("Warnung: Tonanalyse fehlgeschlagen: %s" % e, file=sys.stderr)
            ton = None

    ergebnis = {
        "video": {"pfad": os.path.abspath(video), "dauer": r(dauer, 2), "breite": breite, "hoehe": hoehe,
                  "fps": r(fps, 2), "hat_ton": bool(info["hat_ton"])},
        "schnitte": schnitte,
        "szenen": szenen,
        "schnittrhythmus": rhythmus,
        "bewegung": {"hz": HZ, "energie": [r(v, 3) for v in energie], "kamera": kam_abschn},
        "pro_szene": pro_szene,
        "ton": ton,
    }

    # --- Bilder: benoetigte Bildindizes bestimmen
    asp = breite / float(hoehe)
    px_pro_s = 18.0 * 100 * 0.935 / dauer
    th_px = 7.6 * 100 * 0.28 * 0.74
    tw_s = th_px * asp / px_pro_s
    brauche = set()
    thumb_plan = {}
    strip_plan = {}
    spur_plan = {}
    for i, (a, b) in enumerate(szenen_fr):
        nr = i + 1
        dur_s = (b - a) / fps
        k = int(max(1, min(12, dur_s / tw_s)))
        idx = [min(b - 1, max(a, int(a + (j + 0.5) * (b - a) / k))) for j in range(k)]
        thumb_plan[nr] = idx
        brauche.update(idx)
        ns = int(min(24, max(4, round(dur_s * 5))))
        idx = sorted(set(int(round(v)) for v in np.linspace(a, b - 1, ns)))
        strip_plan[nr] = idx
        brauche.update(idx)
        if dur_s >= 0.5:
            nsp = int(min(40, max(5, round(dur_s * 10))))
            idx = sorted(set(int(round(v)) for v in np.linspace(a, b - 1, nsp)))
            spur_plan[nr] = idx
            brauche.update(idx)
    # Uebergaenge: staerkste 30
    cand = list(range(len(cuts)))
    if len(cand) > 30:
        cand = sorted(sorted(cand, key=lambda j: -dscore[cuts[j]])[:30])
    ueb_plan = {}
    for j in cand:
        c = cuts[j]
        st = min(max(0, c - 4), max(0, n - 8))
        idx = list(range(st, min(n, st + 8)))
        ueb_plan[j + 1] = (c, idx)
        brauche.update(idx)

    # --- zweiter Durchlauf: grosse Bilder holen
    gross = {}
    cap = cv2.VideoCapture(video)
    mx = max(brauche)
    i = 0
    while i <= mx:
        if not cap.grab():
            break
        if i in brauche:
            ok, fr = cap.retrieve()
            if ok:
                f = MITTEL / float(max(fr.shape[:2]))
                gross[i] = cv2.resize(fr, (max(8, int(round(fr.shape[1] * f))), max(8, int(round(fr.shape[0] * f)))),
                                      interpolation=cv2.INTER_AREA)
        i += 1
    cap.release()

    def hole(idx):
        out = []
        for q in idx:
            while q not in gross and q > 0:
                q -= 1
            out.append(gross.get(q))
        return out

    # Streifen
    for i, (a, b) in enumerate(szenen_fr):
        nr = i + 1
        idx = strip_plan[nr]
        kach = hole(idx)
        labels = ["%.2fs" % (q / fps) for q in idx]
        kopf = "Szene %02d  %.2f-%.2fs  (%d Bilder)" % (nr, a / fps, b / fps, len(idx))
        speichere_jpg(os.path.join(ausgabeordner, "streifen", "szene_%02d.jpg" % nr), raster(kach, labels, kopf))
    # Uebergaenge
    for nr, (c, idx) in ueb_plan.items():
        kach = hole(idx)
        labels = ["%.3fs" % (q / fps) for q in idx]
        mark = [k for k, q in enumerate(idx) if q == c]
        kopf = "Schnitt %02d bei %.2fs  (Bild mit rotem Rand = erstes Bild der neuen Szene)" % (nr, c / fps)
        speichere_jpg(os.path.join(ausgabeordner, "uebergaenge", "schnitt_%02d.jpg" % nr),
                      raster(kach, labels, kopf, spalten=len(idx), markiert=mark))
    # Spuren
    for nr, idx in spur_plan.items():
        fr = hole(idx)
        a, b = szenen_zeit[nr - 1]
        speichere_jpg(os.path.join(ausgabeordner, "spuren", "szene_%02d.jpg" % nr),
                      spur_bild(fr, [q / fps for q in idx], nr, a, b))
    # Zeitachse
    thumbs = {nr: hole(idx) for nr, idx in thumb_plan.items()}
    zeichne_zeitachse(os.path.join(ausgabeordner, "zeitachse.png"), ergebnis, thumbs, art)

    ergebnis["_laufzeit_s"] = None
    with open(os.path.join(ausgabeordner, "anker.json"), "w", encoding="utf-8") as fh:
        ergebnis.pop("_laufzeit_s")
        json.dump(ergebnis, fh, ensure_ascii=False, indent=1, default=_json_default)
    ergebnis["_laufzeit_s"] = round(time.time() - t0, 1)
    return ergebnis


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    sprache = "--ohne-sprache" not in argv
    if len(args) != 2:
        print("Aufruf: python anker.py <video> <ausgabeordner> [--ohne-sprache] [--ohne-klang] [--ohne-musik|--no-music]", file=sys.stderr)
        return 2
    try:
        pruefe_werkzeuge()
        d = analysiere(args[0], args[1], sprache=sprache, klang="--ohne-klang" not in argv,
                      musik="--ohne-musik" not in argv and "--no-music" not in argv)
    except FileNotFoundError as e:
        print("Fehler: %s" % e, file=sys.stderr)
        return 1
    except Exception as e:
        print("Fehler bei der Analyse: %s" % e, file=sys.stderr)
        return 1
    print("Fertig in %s s: %d Szenen, %d Schnitte -> %s" % (d.get("_laufzeit_s"), len(d["szenen"]), len(d["schnitte"]),
                                                          os.path.join(args[1], "anker.json")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
