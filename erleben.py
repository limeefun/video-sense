"""Video erleben: ein Befehl von der Datei oder URL bis zum Bericht.

  python erleben.py <video-oder-url> [--frage "..."] [--ausgabe ordner] [--ohne-sprache] [--ohne-klang] [--ohne-musik] [--nur-anker] [--ohne-verborgen]

Ablauf: (URL laden) -> Anker messen (anker.py) -> Erlebnisstrom (strom.py) -> bericht.md
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJEKT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJEKT))


def kurzname(text):
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return s[:50] or "video"


def hole_video(quelle, ausgabe_basis):
    """Gibt (videopfad, ausgabeordner) zurueck. URLs werden mit yt-dlp geladen."""
    if re.match(r"^https?://", quelle):
        ordner = ausgabe_basis / ("url-" + hashlib.sha1(quelle.encode()).hexdigest()[:10])
        ordner.mkdir(parents=True, exist_ok=True)
        ziel = ordner / "quelle.mp4"
        if not ziel.exists():
            if shutil.which("yt-dlp") is None:
                sys.exit("yt-dlp nicht gefunden (yt-dlp is not installed). Fuer Links bitte installieren "
                         "(pip install yt-dlp, oder https://github.com/yt-dlp/yt-dlp) oder eine Videodatei angeben.")
            print("Lade Video ...")
            subprocess.run(["yt-dlp", "-q", "--no-playlist", "-f", "bv*[height<=1080]+ba/b[height<=1080]/b",
                            "--merge-output-format", "mp4", "-o", str(ordner / "quelle.%(ext)s"), quelle], check=True)
            if not ziel.exists():
                andere = [p for p in ordner.glob("quelle.*") if p.suffix != ".txt"]
                if not andere:
                    sys.exit("Download fehlgeschlagen: keine Videodatei erhalten.")
                ziel = andere[0]
        (ordner / "quelle.txt").write_text(quelle, encoding="utf-8")
        hole_angaben(quelle, ordner)
        return ziel, ordner
    pfad = Path(quelle).expanduser().resolve()
    if not pfad.is_file():
        sys.exit(f"Datei nicht gefunden: {pfad}")
    return pfad, ausgabe_basis / kurzname(pfad.stem)


ANGABEN = {}


def hole_angaben(quelle, ordner):
    """Liest, was die Plattform zum Video mitliefert (Song, Kuenstler, Ersteller, Beschreibung).

    Schreibt quelle.json in den Ordner und fuellt ANGABEN. Darf nie abbrechen.
    """
    datei = ordner / "quelle.json"
    try:
        if datei.exists():
            ANGABEN.update(json.loads(datei.read_text(encoding="utf-8")))
            return
        if shutil.which("yt-dlp") is None:
            return
        aus = subprocess.run(["yt-dlp", "-q", "--no-playlist", "--skip-download", "-J", quelle],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        d = json.loads(aus.stdout)
        kuenstler = d.get("artist") or ", ".join(d.get("artists") or []) or None
        angaben = {
            "url": d.get("webpage_url") or quelle,
            "plattform": d.get("extractor_key"),
            "ersteller": d.get("uploader") or d.get("channel") or d.get("creator"),
            "beschreibung": (d.get("description") or d.get("title") or "").strip()[:500] or None,
            "song": d.get("track"),
            "kuenstler": kuenstler,
            "album": d.get("album"),
        }
        datei.write_text(json.dumps(angaben, ensure_ascii=False, indent=2), encoding="utf-8")
        ANGABEN.update(angaben)
    except Exception as e:
        print(f"Hinweis: Angaben zum Video (Song, Ersteller) nicht lesbar: {e}", file=sys.stderr)


def angaben_zeilen(ordner):
    """Zeilen fuer 'Gemessen': Song und Ersteller, wie von der Plattform angegeben."""
    a = dict(ANGABEN)
    if not a:
        try:
            a = json.loads((Path(ordner) / "quelle.json").read_text(encoding="utf-8"))
        except Exception:
            return []
    z = []
    song, kuenstler = a.get("song"), a.get("kuenstler")
    if song:
        eigen = "original" in song.lower() or "originalton" in song.lower()
        z.append(f"- Song (Angabe, nicht gemessen): **{song}**" + (f" von **{kuenstler}**" if kuenstler else "")
                 + (" - das ist der eigene Ton des Erstellers, kein benannter Song" if eigen else ""))
    else:
        z.append("- Song: von der Plattform nicht angegeben")
    if a.get("ersteller"):
        z.append(f"- Ersteller: {a['ersteller']}" + (f" ({a['plattform']})" if a.get("plattform") else ""))
    if a.get("beschreibung"):
        z.append(f"- Beschreibung des Erstellers: {' '.join(a['beschreibung'].split())[:300]}")
    return z


def zeit(t):
    """Format seconds as m:ss.s, rounding half-to-even to 0.1 s before carrying minutes."""
    zehntel = round(t * 10)
    if zehntel == 0:
        return "0:00.0"
    vorzeichen = "-" if zehntel < 0 else ""
    minuten, rest = divmod(abs(zehntel), 600)
    sekunden, z = divmod(rest, 10)
    return f"{vorzeichen}{minuten}:{sekunden:02d}.{z}"


def passung_zeilen(ton):
    """Zeilen fuer 'Gemessen': Passung von Bild und Ton, Klang. None-sicher."""
    z = []
    bt = (ton or {}).get("bild_ton")
    if bt:
        e = bt.get("einschaetzung")
        if bt.get("treffer_anteil") is None or e == "zu wenig Ereignisse":
            z.append(f"- Bild und Ton: zu wenig Ereignisse fuer eine Aussage ({bt.get('bild_ereignisse', 0)} im Bild, "
                     f"{bt.get('ton_ereignisse', 0)} im Ton; ab 6 Bild-Ereignissen wird gerechnet)")
        else:
            zuf = bt.get("zufall_anteil")
            z.append(f"- Bild und Ton: **{e}** - {round(100 * bt['treffer_anteil'])} % der {bt['bild_ereignisse']} Bild-Ereignisse "
                     f"sitzen auf einem Ton-Ereignis (+-70 ms), Zufall waeren {round(100 * zuf) if zuf is not None else '?'} % "
                     f"(z = {bt.get('z')}, Versatz {bt.get('versatz_ms'):+d} ms, Ton spaeter bei +). "
                     f"Schwellen: {tonbild_schwellen()}")
    elif ton is not None:
        z.append("- Bild und Ton: keine Passung messbar (Tonspur praktisch stumm)")
    kl = (ton or {}).get("klang")
    if kl:
        m = kl.get("messwerte") or {}
        teile = [f"{m.get('helligkeit', '?')} ({m.get('helligkeit_hz', '?')} Hz)",
                 f"Bass {round(100 * (m.get('bass_anteil') or 0))} %",
                 f"perkussiv {round(100 * (m.get('perkussiv_anteil') or 0))} %",
                 f"{m.get('ereignisse_pro_s', '?')} Ereignisse/s",
                 f"Dynamik {m.get('dynamik', '?')} ({m.get('dynamik_db', '?')} dB)"]
        sw = kl.get("stichworte") or {}
        for g, titel in (("gattung", "Gattung"), ("stimme", "Stimme"), ("charakter", "Charakter"), ("art", "Art")):
            if sw.get(g):
                teile.append(f"{titel}: " + ", ".join(f"{x['wort']} {round(100 * x['wert'])} %" for x in sw[g]))
        z.append("- Klang (gemessen): " + "; ".join(teile))
        if kl.get("gehoert"):
            z.append(f"- Gehoert (geschaetzt, Modell {kl.get('modell')}; nur die grobe Einordnung ist verlaesslich, "
                     f"Instrumente und Zitate koennen erfunden sein): {kl['gehoert']}")
        else:
            z.append("- Gehoert: nichts (Hoer-Modell aus oder nicht erreichbar)")
    return z


def musik_zeilen(ton):
    """Abschnitt 'Musik' im Bericht (musik.py). Fehlt der Ton oder ist die Analyse aus, steht nur der Hinweis."""
    if not ton or "musik_hinweis" not in ton:
        return []
    try:
        import musik
        return musik.bericht_zeilen(ton.get("musik"), ton.get("musik_hinweis"))
    except Exception as e:
        return [f"- Musik: Darstellung fehlgeschlagen ({e})"]


def tonbild_schwellen():
    try:
        import tonbild
        return tonbild.schwellen_text()
    except Exception:
        return "?"


def text_mit_zeiten(ton, zeilen_max=120):
    """Abschnitt 'Text mit Zeiten': Woerter in Zeilen von ca. 1 s, mit Startzeit."""
    w = (ton or {}).get("woerter") or []
    if not w:
        return []
    z = ["", "## Text mit Zeiten", "",
         "Gesagt/gesungen mit Wortzeiten (Zeit = Beginn des ersten Wortes in der Zeile). Zum Pruefen, ob die Schrift im Bild "
         "die Zeile zur selben Zeit zeigt.", ""]
    zeilen, akt = [], []
    for x in w:
        if akt and (x["start"] - akt[0]["start"] > 1.0 or x["start"] - akt[-1]["ende"] > 0.5):
            zeilen.append(akt)
            akt = []
        akt.append(x)
    if akt:
        zeilen.append(akt)
    for l in zeilen[:zeilen_max]:
        z.append(f"- {zeit(l[0]['start'])}  " + " ".join(f"{x['wort']}" for x in l)
                 + f"  ({l[0]['start']:.2f}-{l[-1]['ende']:.2f} s)")
    if len(zeilen) > zeilen_max:
        z.append(f"- ... {len(zeilen) - zeilen_max} weitere Zeilen in anker.json (ton.woerter)")
    return z


def rauschbereich(video, von, bis):
    """Findet ein koerniges Rechteck im Bild (Rauschfeld in einer Aufnahme mit Rahmen drumherum), nur aus der Koernigkeit:
    Anteil der Bildpunkte mit starkem Feinkontrast je Block (erst dicht, dann fuer spaerliche Punkte lockerer). Gibt [x, y, b, h] oder None (kein Rechteck / ganzes Bild)."""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int((von + bis) / 2 * fps))
    ok, bild = cap.read()
    cap.release()
    if not ok:
        return None
    h, b = bild.shape[:2]
    g = cv2.cvtColor(bild, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fein = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5)) > 8
    blk = 16
    gh, gb = h // blk, b // blk
    anteil = fein[:gh * blk, :gb * blk].reshape(gh, blk, gb, blk).mean((1, 3))
    for grenze in (0.6, 0.05):          # dichtes Rauschen, dann spaerliche Punkte
        roh = cv2.morphologyEx((anteil > grenze).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # Textzeilen weg
        n, lab, st, _ = cv2.connectedComponentsWithStats(roh, connectivity=4)
        if n < 2:
            continue
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        x, y, bw, bh, fl = st[i]
        if fl < 0.8 * bw * bh or bw * bh * blk * blk < 0.08 * h * b or bw * bh * blk * blk > 0.9 * h * b:
            continue
        return [int(x * blk), int(y * blk), int(bw * blk), int(bh * blk)]
    return None


def pruef_abschnitte(anker, min_dauer=1.5, laenge=3.0, max_abschnitte=16):
    """Teilt die Szenen in Abschnitte von hoechstens ~3 s (eine Form steckt oft nur in einem Teil einer langen Szene,
    z. B. ein Rauschfeld zwischen Erklaerfolien). Gibt Liste (szene_nr, von, bis); bei zu vielen gleichmaessig ausgewaehlt."""
    import math
    abs_ = []
    for sz in sorted(anker.get("szenen", []), key=lambda x: x["nr"]):
        if sz["dauer"] < min_dauer:
            continue
        von, bis = sz["start"] + 0.1, sz["ende"] - 0.1
        n = max(1, math.ceil((bis - von) / laenge))
        for i in range(n):
            abs_.append((sz["nr"], von + (bis - von) * i / n, von + (bis - von) * (i + 1) / n))
    if len(abs_) > max_abschnitte:
        idx = [int(round(i * (len(abs_) - 1) / (max_abschnitte - 1))) for i in range(max_abschnitte)]
        abs_ = [abs_[i] for i in sorted(set(idx))]
    return abs_


def verborgene_bewegung(video, ordner, anker, max_abschnitte=16, max_voll=3):
    """Sucht Formen, die nur in der Bewegung oder im Flimmern stecken (bewegungsbild.versteckt).

    Erst eine schnelle Vorpruefung je Abschnitt (verkleinert, wenige Bildpaare); die vollen Karten nur, wo sie anschlaegt.
    Gibt Zeilen fuer den Bericht zurueck und merkt sie sich in VERBORGEN. Darf nie abbrechen.
    """
    import shutil
    VERBORGEN.clear()
    VERBORGEN_TREFFER.clear()
    try:
        from bewegungsbild import versteckt
        ziel = Path(ordner) / "bewegungsbilder"
        geprueft, voll, weitere = 0, 0, []
        for nr, von, bis in pruef_abschnitte(anker, max_abschnitte=max_abschnitte):
            try:
                ausschnitt = rauschbereich(video, von, bis)
                vor = ziel / "_vor"
                v = versteckt(str(video), str(vor), von, bis, ausschnitt, schnell=True)
                shutil.rmtree(vor, ignore_errors=True)
                geprueft += 1
                if not v or not v["versteckt"]:
                    continue
                if voll >= max_voll:
                    weitere.append(f"{von:.1f}-{bis:.1f}")
                    continue
                voll += 1
                unter = ziel / f"szene_{nr:02d}_{von:.1f}s"
                v = versteckt(str(video), str(unter), von, bis, ausschnitt, max_paare=90)
                if not v or not v["versteckt"]:
                    continue
                VERBORGEN_TREFFER.append(nr)
                ort = f", Ausschnitt x,y,b,h = {ausschnitt}" if ausschnitt else ""
                VERBORGEN.append(
                    f"- Szene {nr} ({von:.1f}-{bis:.1f} s{ort}): **versteckte Form wahrscheinlich**. Beste Karte "
                    f"{v['karte']} (Zuverlaessigkeit {v['zuverlaessigkeit']:.2f}, Flaeche {100 * v['flaeche']:.0f} % des "
                    f"Bildes), im Einzelbild nicht sichtbar. Ansehen: `{v['karte_datei']}`; ausserdem in `{unter}`: "
                    f"`bewegungsbild.png`, `stetigkeit.png`, `wechselrate.png`, `wechseltakt.png`, `wechselzwei.png`")
            except Exception as e:
                print(f"Hinweis: Pruefung {von:.1f}-{bis:.1f} s fehlgeschlagen: {e}", file=sys.stderr)
        if weitere and VERBORGEN_TREFFER:
            VERBORGEN.append("- Weitere Abschnitte mit Treffer in der Vorpruefung (nicht voll gerechnet), Sekunden: " + ", ".join(weitere))
        if not VERBORGEN_TREFFER:
            VERBORGEN[:] = [f"- Keine versteckte Form gefunden, geprueft: {geprueft} Abschnitte (Szenen oder Teile langer Szenen)."]
    except Exception as e:
        print(f"Hinweis: Suche nach versteckter Form fehlgeschlagen: {e}", file=sys.stderr)
    return VERBORGEN


VERBORGEN_TREFFER = []
VERBORGEN = []


def schreibe_bericht(video, ordner, anker, strom, frage):
    v, rh, ton = anker["video"], anker.get("schnittrhythmus", {}), anker.get("ton")
    z = [f"# Video erlebt: {Path(video).name}", "",
         "**So lesen:** *Gemessen* ist verlaesslich. *Wahrgenommen* stammt von einem kleinen lokalen Videomodell "
         "und kann falsch sein. *Gefuehl / Erinnert* ist frei assoziiert. Bei Zweifel die Bilder ansehen.", "",
         "## Gemessen", "",
         f"- Laenge {v['dauer']:.1f} s, {v['breite']}x{v['hoehe']}, {v['fps']:.0f} Bilder/s, {'mit' if v.get('hat_ton') else 'ohne'} Ton",
         f"- Schnitte: {rh.get('anzahl', len(anker.get('schnitte', [])))}, Rhythmus **{rh.get('einschaetzung', '?')}**"
         f" (Szene im Mittel {rh.get('median_dauer', '?')} s, kuerzeste {rh.get('kuerzeste', '?')} s, laengste {rh.get('laengste', '?')} s)"]
    z[6:6] = angaben_zeilen(ordner)
    if ton:
        sab = ton.get("schnitte_auf_beat") or {}
        if ton.get("tempo_bpm"):
            z.append(f"- Musik: etwa {ton['tempo_bpm']} BPM, {round(100 * (sab.get('anteil') or 0))} % der Schnitte sitzen auf dem Beat"
                     + (f". {ton['energie_verlauf']}" if ton.get("energie_verlauf") else ""))
        else:
            z.append("- Ton: Tonspur vorhanden, aber stumm oder ohne erkennbaren Beat"
                     + (f". {ton['energie_verlauf']}" if ton.get("energie_verlauf") else ""))
        z += passung_zeilen(ton)
        z += musik_zeilen(ton)
        gesagt = " ".join(s["text"].strip() for s in ton.get("sprache", []))
        z.append(f"- Sprache ({ton.get('sprache_sprache') or '?'}): {gesagt}" if gesagt else "- Sprache: keine erkannt")
    else:
        z.append("- Ton: keiner")
    z += text_mit_zeiten(ton)
    z += ["", "Szenen:", "", "| Szene | Zeit | Bewegung | Verlauf | Kamera | Farben |", "|---|---|---|---|---|---|"]
    for s, ps in zip(anker["szenen"], anker.get("pro_szene", [])):
        kam = ps.get("kamera")
        kam = kam if isinstance(kam, str) else (kam or {}).get("art", "")
        z.append(f"| {s['nr']} | {zeit(s['start'])}-{zeit(s['ende'])} | {ps.get('bewegung_mittel', '')} | {ps.get('verlauf', '')} "
                 f"| {kam} | {' '.join(ps.get('palette', [])[:4])} |")

    if strom:
        g = strom["ganzes"]
        z += ["", "## Das Ganze (wahrgenommen)", ""]
        for k, titel in [("antwort", "Antwort auf die Frage"), ("bogen", "Bogen"), ("wendepunkte", "Wendepunkte"),
                         ("stimmung", "Stimmung"), ("handschrift", "Handschrift")]:
            if g.get(k):
                z.append(f"- **{titel}:** {g[k]}")
        z += ["", "## Erlebnisstrom", ""]
        for e in strom["clips"]:
            m = e["gemessen"]
            mess = ", ".join(x for x in [
                f"Bewegung {m['bewegung']}" if m.get("bewegung") else "",
                f"Verlauf {'/'.join(x for x in m.get('verlauf', []) if x)}" if m.get("verlauf") else "",
                f"{len(m.get('schnitte', []))} Schnitte" if m.get("schnitte") else "kein Schnitt",
                f"Ton {m['lautstaerke']}" if m.get("lautstaerke") else ""] if x)
            z += [f"### {zeit(e['start'])}-{zeit(e['ende'])}", "",
                  f"- *Gemessen:* {mess}",
                  f"- *Wahrgenommen:* {e['passiert']}",
                  f"- *Bewegung:* {e['bewegung']}",
                  f"- *Gefuehl:* {e['gefuehl']}",
                  f"- *Erinnert an:* {e['erinnert']}",
                  f"- *Idee:* {e['idee']}"]
            z += [f"- **Achtung, Widerspruch:** {w}" for w in e["widerspruch"]]
            z.append("")

    z += ["## Bilder zum Ansehen", "",
          f"- Zuerst die Uebersicht: `{ordner / 'zeitachse.png'}`"]
    for unter, text in [("streifen", "Zeitstreifen pro Szene (Ablauf als Bildfolge)"),
                        ("uebergaenge", "Uebergaenge (Bilder direkt um jeden Schnitt)"),
                        ("spuren", "Bewegungsspuren (was sich wohin bewegt hat)")]:
        dateien = sorted((ordner / unter).glob("*.jpg")) if (ordner / unter).is_dir() else []
        if dateien:
            z.append(f"- {text}: {len(dateien)} Bilder in `{ordner / unter}`")
    if VERBORGEN:
        z += ["", "## Versteckte Formen (nur in Bewegung oder Flimmern)", ""]
        if VERBORGEN_TREFFER:
            z += ["Karten: `versteckt_karte.png` ist die verlaesslichste Karte (hell/dunkel = Form gegen Umfeld). Im selben "
                  "Ordner `bewegungsbild.png` (Farbe = Bewegungsrichtung), `stetigkeit.png`, `wechselrate.png`, "
                  "`wechseltakt.png`, `wechselzwei.png` (Flimmern). Karte ansehen und deuten; das Urteil ist eine "
                  "Wahrscheinlichkeit, keine Lesung.", ""]
        z += VERBORGEN
    if frage:
        z += ["", f"**Frage des Nutzers:** {frage}"]
    (ordner / "bericht.md").write_text("\n".join(z) + "\n", encoding="utf-8")
    return ordner / "bericht.md"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("quelle", help="Videodatei oder URL")
    p.add_argument("--frage", help="Frage, die das Modell beim Gesamtdurchgang mit beantwortet")
    p.add_argument("--ausgabe", help="Ausgabeordner (Standard: ausgabe/<name>)")
    p.add_argument("--ohne-sprache", action="store_true", help="kein Transkript (schneller)")
    p.add_argument("--ohne-klang", action="store_true", help="kein Hoer-Modell (LFM3-Omni in Ollama), nur Klang-Messwerte")
    p.add_argument("--ohne-musik", "--no-music", dest="ohne_musik", action="store_true",
                   help="keine Musikanalyse und kein Vergleich von Bild und Musik (spart etwa 5-20 s)")
    p.add_argument("--ohne-verborgen", action="store_true", help="nicht nach versteckten Formen (Bewegung/Flimmern) suchen")
    p.add_argument("--nur-anker", action="store_true", help="nur messen, kein Videomodell")
    p.add_argument("--song", help='Song von Hand angeben, z. B. "RALLY FUNKED - VYNXCIUZ" (wenn die Plattform ihn nicht liefert)')
    a = p.parse_args()

    from anker import analysiere, pruefe_werkzeuge
    try:
        pruefe_werkzeuge()
    except FileNotFoundError as e:
        sys.exit("Fehler: " + str(e))

    t0 = time.time()
    video, ordner = hole_video(a.quelle, Path(os.environ.get("VIDEO_SENSE_OUT") or PROJEKT / "ausgabe"))
    if a.ausgabe:
        ordner = Path(a.ausgabe).resolve()
    ordner.mkdir(parents=True, exist_ok=True)
    if a.song:
        titel, _, kuenstler = a.song.partition(" - ")
        ANGABEN.update({"song": titel.strip(), "kuenstler": kuenstler.strip() or None})
        try:
            alt_angaben = {}
            if (ordner / "quelle.json").exists():
                alt_angaben = json.loads((ordner / "quelle.json").read_text(encoding="utf-8"))
            alt_angaben.update({"song": ANGABEN["song"], "kuenstler": ANGABEN["kuenstler"]})
            (ordner / "quelle.json").write_text(json.dumps(alt_angaben, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    print("Messe Schnitte, Bewegung, Farbe und Ton ...")
    anker = analysiere(str(video), str(ordner), sprache=not a.ohne_sprache, klang=not a.ohne_klang, musik=not a.ohne_musik)
    if anker is None:
        anker = json.loads((ordner / "anker.json").read_text(encoding="utf-8"))
    print(f"Anker fertig nach {time.time() - t0:.0f} s")
    if not a.ohne_verborgen:
        t1 = time.time()
        verborgene_bewegung(video, ordner, anker)
        print(f"Suche nach versteckten Formen: {time.time() - t1:.0f} s")
    else:
        VERBORGEN.clear()

    strom = None
    if not a.nur_anker:
        from strom import erlebe
        print("Videomodell schaut das Video ...")
        strom = erlebe(str(video), str(ordner), frage=a.frage)

    bericht = schreibe_bericht(video, ordner, anker, strom, a.frage)
    print(f"Fertig nach {time.time() - t0:.0f} s")
    print(f"BERICHT: {bericht}")
    print(f"UEBERSICHT: {ordner / 'zeitachse.png'}")


if __name__ == "__main__":
    main()
