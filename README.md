# FocusStacker

Focus-Stacking im reinen Stapelbetrieb, in Rust und mit GPU-Unterstützung. Jedes Eingabeverzeichnis enthält die Bilder eines Stapels und ergibt ein 16-Bit-TIFF mit dem Namen des Verzeichnisses.

Die funktionale Vorlage ist [shinestacker](https://github.com/lucalista/shinestacker) von Luca Lista.

## Stand

Etappe 1 von 5: Konfiguration, Verzeichnisplanung, PNG-Leser, TIFF-Ausgabe und künstliche Teststapel sind vorhanden. **Die Bildverarbeitung fehlt noch**, das Programm kann bisher nur mit `--dry-run` zeigen, was es verarbeiten würde.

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

[LGPL-3.0](LICENSE), wie shinestacker. Die LGPL ergänzt die [GPL-3.0](COPYING).
