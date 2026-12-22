# FocusStacker

Focus-Stacking im reinen Stapelbetrieb, in Rust und mit GPU-Unterstützung. Jedes Eingabeverzeichnis enthält die Bilder eines Stapels und ergibt ein 16-Bit-TIFF mit dem Namen des Verzeichnisses.

Die funktionale Vorlage ist [shinestacker](https://github.com/lucalista/shinestacker) von Luca Lista.

## Stand

Etappe 1 von 5: Konfiguration, Verzeichnisplanung, Leser für ORF, DNG und PNG, Umwandlung von ORF in DNG, TIFF-Ausgabe und künstliche Teststapel sind vorhanden. **Das Stacken selbst fehlt noch.** Bisher arbeiten nur `--dry-run` und `--dng-only`.

ORF und DNG sind bisher nur mit einer künstlich erzeugten Datei der E-M1 Mark III getestet, nicht mit echten Aufnahmen.

## Benutzung

```
focusstacker --init-config makro.json
focusstacker -c makro.json -o ergebnisse --dry-run aufnahmen/kaefer aufnahmen/bluete
focusstacker -c makro.json -o ergebnisse --dry-run --recursive aufnahmen
```

- Ohne `--recursive` ist jedes angegebene Verzeichnis genau ein Stapel, Unterverzeichnisse bleiben unbeachtet.
- Vorhandene Ergebnisse bleiben erhalten, `--overwrite` ersetzt sie.
- Ergeben zwei Verzeichnisse denselben Dateinamen, bricht das Programm vor der Verarbeitung ab.
- Zahlen in Dateinamen werden nach ihrem Wert sortiert: `bild9` kommt vor `bild10`.

## Eingabeformate

ORF, DNG und PNG. ORF wird direkt gelesen, ein DNG ist dafür nicht nötig. Auf Wunsch entsteht es zusätzlich:

```
focusstacker -o ergebnisse --dng-only aufnahmen/kaefer    # nur umwandeln
focusstacker -o ergebnisse --save-dng aufnahmen/kaefer    # stacken und DNG behalten
```

Die Dateien liegen danach in `ergebnisse/kaefer_dng`. In der JSON-Datei heißen die Optionen `raw.save_dng` und `raw.dng_embed_original`, letztere bettet die ORF-Datei unverändert ein.

Ein Stapel darf nur ein Bildformat enthalten, sonst würden ORF und DNG derselben Aufnahme doppelt zählen. JPEG-Dateien im Verzeichnis werden nicht beachtet.

## Konfiguration

Die Parameternamen und Standardwerte stammen aus dem Code von shinestacker. Fehlende Einträge erhalten den Standardwert, unbekannte Namen sind Fehler. Für Autovervollständigung im Editor verweist die Datei auf das Schema:

```json
{
  "$schema": "schema/focusstacker.schema.json",
  "align": { "detector": "SIFT", "descriptor": "SIFT", "match_method": "KNN" },
  "stack": { "stacker": "pyramid" }
}
```

## Entwicklung

```
cargo test --workspace
cargo run --release --example make_stack -p focusstacker-core -- test/kaefer 9 1920 1280
```

Das zweite Kommando erzeugt einen künstlichen Stapel. Das scharfe Sollbild liegt danach in `test/kaefer/soll`.

## Lizenz

[LGPL-3.0](LICENSE), wie shinestacker. Die LGPL ergänzt die [GPL-3.0](COPYING). ORF und DNG verarbeitet die Bibliothek [rawler](https://github.com/dnglab/dnglab) unter LGPL-2.1.
