# FocusStacker

Focus-Stacking im reinen Stapelbetrieb, in Rust und mit GPU-Unterstützung. Jedes Eingabeverzeichnis enthält die Bilder eines Stapels und ergibt ein 16-Bit-TIFF mit dem Namen des Verzeichnisses.

Die funktionale Vorlage ist [shinestacker](https://github.com/lucalista/shinestacker) von Luca Lista.

## Stand

Alle fünf Etappen sind gebaut: Das Programm richtet Stapel aus, gleicht die Helligkeit ab und verschmilzt sie mit der Pyramidenmethode, wahlweise auf der Grafikkarte oder der CPU, oder mit einer Tiefenkarte auf der CPU. Beim künstlichen Messstapel stimmt die GPU-Berechnung auf einer NVIDIA GeForce RTX 4060 Ti (CPU 0,55 s, DirectX 12 0,15 s) und einer AMD Radeon 780M (CPU 0,35 s, DirectX 12 0,16 s) mit der CPU überein. Ein echter Stapel aus 36 ORF-Dateien mit 20 Megapixeln braucht mit der Radeon 780M insgesamt 36,5 s.

ORF ist mit einem echten Stapel der E-M1 Mark III geprüft (36 Aufnahmen), DNG mit daraus umgewandelten Dateien. Sony-RAW (ARW) wird angenommen, ist aber noch mit keiner echten Datei geprüft.

## Benutzung

```
focusstacker --init-config makro.json
focusstacker -c makro.json -o ergebnisse aufnahmen/kaefer aufnahmen/bluete
focusstacker -c makro.json -o ergebnisse --dry-run --recursive aufnahmen
```

- `--dry-run` zeigt nur, was verarbeitet würde.
- Ohne `--recursive` ist jedes angegebene Verzeichnis genau ein Stapel, Unterverzeichnisse bleiben unbeachtet.
- Vorhandene Ergebnisse bleiben erhalten, `--overwrite` ersetzt sie.
- Ergeben zwei Verzeichnisse denselben Dateinamen, bricht das Programm vor der Verarbeitung ab.
- Zahlen in Dateinamen werden nach ihrem Wert sortiert: `bild9` kommt vor `bild10`.
- Lässt sich ein Bild nicht lesen oder nicht ausrichten, entsteht das Ergebnis ohne dieses Bild und mit einer Warnung.
- Ist das Referenzbild unlesbar, tritt das nächste lesbare Bild an seine Stelle.
- Ein fehlgeschlagener Stapel hält die übrigen nicht auf. Am Ende eines Laufs mit mehreren Stapeln steht, welche fehlgeschlagen oder unvollständig sind.
- `--timings` zeigt, wie viel Zeit jeder Arbeitsschritt braucht.
- Rückgabewert: 0 bei Erfolg, 1 bei einem Fehler, 2 wenn in einem Ergebnis Bilder fehlen.

### Alle Aufnahmen auf einmal

```
focusstacker --split -o ergebnisse D:\DCIM\100OLYMP
```

`--split` trennt die Aufnahmen eines Verzeichnisses in Stapel. Die Dateien werden dabei weder verschoben noch umbenannt.

- **Olympus und OM System (ORF):** Der Zähler für Focus Bracketing in den Aufnahmedaten entscheidet. Beginnt er neu, beginnt ein neuer Stapel. Aufnahmen ohne diesen Zähler gelten als Einzelbilder.
- **Andere Kameras und DNG:** Ein neuer Stapel beginnt nach einer Pause von mehr als 5 Sekunden (`input.split.max_gap`).
- Mit `"method": "time"` gilt auch für ORF die Pause, zum Beispiel für von Hand aufgenommene Stapel.
- Weniger als 3 Aufnahmen hintereinander (`input.split.min_frames`) bleiben unbeachtet.
- Das Ergebnis heißt nach der ersten Aufnahme, zum Beispiel `Stack-P8160391.tif`.
- `--split --dry-run` zeigt die gefundenen Stapel, ohne zu rechnen.

### Fortsetzen nach einem Abbruch

Derselbe Aufruf setzt die Arbeit fort: Stapel, deren TIFF schon vorhanden ist, werden übersprungen. Ein TIFF erhält seinen Namen erst, wenn es vollständig geschrieben ist.

## Grafikkarte

Beim ersten Start rechnen die CPU und jede Grafikkarte über DirectX 12 und Vulkan denselben kleinen Stapel. Varianten mit falschem Ergebnis scheiden aus, die schnellste wird gemerkt. Neu gemessen wird, wenn sich Karte, Treiber oder Programmversion ändern, oder auf Wunsch:

```
focusstacker --benchmark
```

- `gpu.backend` (`auto`, `dx12`, `vulkan`, `metal`, `cpu`) und `gpu.adapter` (Teil des Kartennamens) legen die Variante fest.
- Verzerrung, Helligkeitsabgleich und Verschmelzung laufen auf der Karte. Einlesen, Merkmalssuche, Feinausrichtung und Schärfen laufen immer auf der CPU.
- Ist die Karte zu klein oder fällt sie aus, rechnet die CPU den Stapel neu und das Programm meldet den Grund.
- Nur auf der CPU rechnen die Tiefenkarte, `float-64` und `balance.channel` mit `HSV`, `HLS` oder `LAB`.
- Ein Stapel mit 20 Megapixeln braucht etwa 1,6 GiB Grafikspeicher (berechnet, nicht gemessen), nahezu unabhängig von der Zahl der Bilder.

## Eingabeformate

ORF, DNG und PNG. ORF wird direkt gelesen, ein DNG ist dafür nicht nötig. Auf Wunsch entsteht es zusätzlich:

```
focusstacker -o ergebnisse --dng-only aufnahmen/kaefer    # nur umwandeln
focusstacker -o ergebnisse --save-dng aufnahmen/kaefer    # stacken und DNG behalten
```

Die Dateien liegen danach in `ergebnisse/kaefer_dng`. In der JSON-Datei heißen die Optionen `raw.save_dng` und `raw.dng_embed_original`, letztere bettet die ORF-Datei unverändert ein.

Ein Stapel darf nur ein Bildformat enthalten, sonst würden ORF und DNG derselben Aufnahme doppelt zählen. JPEG-Dateien im Verzeichnis werden nicht beachtet.

Die Entwicklung ist neutral, ohne die Bildstile der Kamera. Das Ergebnis wirkt deshalb flacher als ein JPEG der Kamera. Überbelichtete Stellen werden weiß.

Das TIFF übernimmt Kamera, Objektiv, Belichtung, Zeit, Urheber und Farbprofil vom Referenzbild. GPS-Daten werden nicht übernommen.

Wurden alle Bilder mit derselben manuellen Belichtung aufgenommen, ist `"balance": { "enabled": false }` besser: Der Helligkeitsabgleich kann einen rein weißen Hintergrund sonst um bis zu ein Prozent abdunkeln.

## Konfiguration

Die Parameternamen und Standardwerte stammen aus dem Code von shinestacker. Fehlende Einträge erhalten den Standardwert, unbekannte Namen sind Fehler. Für Autovervollständigung im Editor verweist die Datei auf das Schema:

```json
{
  "$schema": "schema/focusstacker.schema.json",
  "align": { "detector": "SIFT", "descriptor": "SIFT", "match_method": "KNN" },
  "stack": { "stacker": "pyramid" }
}
```

### Pyramide oder Tiefenkarte

`stack.stacker` wählt die Methode. `pyramid` ist der Standard und meist die bessere Wahl. `depth_map` wählt für jeden Bildpunkt die schärfste Aufnahme und liest den Stapel dafür zweimal. Die Tiefenkarte wird ruhiger, wenn die Schärfe vorher geglättet wird:

```json
{ "stack": { "stacker": "depth_map", "depth_map": { "energy_gauss_sigma": 3.0 } } }
```

### Weitere Hinweise

- `stack.denoise_amount` entrauscht das fertige Bild, Werte um 1 bis 3 sind ein Anfang.
- `align.phase_corr_fallback` schätzt die Verschiebung ohne Merkmale. Drehung und Maßstab ergänzt danach `align.direct_refine`.

### Abweichungen von shinestacker

Eine Option gibt es zusätzlich zu shinestacker: `align.direct_refine` verfeinert die Ausrichtung nach der Merkmalssuche auf den Helligkeitswerten. Sie ist eingeschaltet.

Eine Abweichung gibt es bei der kleinsten Pyramidenstufe: Die Entropie zählt die Grauwerte in 256 Klassen statt einzeln. Dort kommt fast jeder der 65.536 Werte nur einmal vor, sodass sonst Rundungsfehler über das Ergebnis entscheiden.

## Entwicklung

Zum Bauen sind OpenCV 4 und Clang nötig. Unter Ubuntu genügen `libopencv-dev`, `clang` und `libclang-dev`. Unter Windows kommt OpenCV aus vcpkg und wird fest eingebunden, die nötigen Schritte stehen in [ci.yml](.github/workflows/ci.yml).

```
cargo test --workspace
cargo run --release --example make_stack -p focusstacker-core -- test/kaefer 9 1920 1280
```

Das zweite Kommando erzeugt einen künstlichen Stapel. Das scharfe Sollbild liegt danach in `test/kaefer/soll`.

## Lizenz

[LGPL-3.0](LICENSE), wie shinestacker. Die LGPL ergänzt die [GPL-3.0](COPYING). ORF und DNG verarbeitet die Bibliothek [rawler](https://github.com/dnglab/dnglab) unter LGPL-2.1, die Merkmalssuche [OpenCV](https://opencv.org) unter Apache-2.0.
