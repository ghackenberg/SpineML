# Prüfung des Trainingsstarts

Der Lauf verwendet [Quellstand 3e13ad2](https://github.com/ghackenberg/SpineML/tree/3e13ad2cf2c22c3847567f9ef7afa94118a2b211) und die Einstellungen aus [Abschnitt 6 der Anleitung](../NEW_PC_SETUP.md). Die spätere Bereinigung der Altmodelle änderte den Trainingscode nicht.

- Der GPU-Rechentest, pip check und 146 automatisierte Tests waren erfolgreich.
- Ein separater Techniktest verarbeitete zwei Episoden mit absichtlich kurzer Zeitgrenze. Modell und Checkpoint wurden erzeugt.
- Der Hauptlauf startete ohne --resume in einem neuen Ordner. Das Log beginnt bei null. Die Netzinitialisierung verwendet Seed 201.
- Trainingsseeds 1–30, Kalibrierungsseeds 31–40 und reservierte Testseeds 91–100 überschneiden sich nicht. Zwei Worker sammeln zusammen höchstens zwei Episoden pro Lernphase. Nach jeder Sammlung wird gesichert.

## Offene Prüfpunkte

Die Checkpoints belegen Fortschritt. Für eine Aussage über die Güte fehlen reguläre Abschlussquoten, Limitabbrüche und Kosten auf den reservierten Seeds. Für den Vergleich mit der Heuristik dieselben Szenarien und Bewertungsgewichte verwenden, die Aktionsauswahl dokumentieren und Abbrüche separat ausweisen. Die Gewichte selbst sind hier nicht enthalten.

## Prüfung vom 20.12.2026 13:07:12 MEZ gemäß [Prüfliste](NEXT_STEPS.md)

Trainer und Worker wurden nach Strg+C beendet. Der Laufordner wurde separat kopiert und jede Datei per SHA-256 abgeglichen. Die Originalprotokolle sind lokal gesichert. Die CPU-Prüfung der Kopie bestätigte Signatur, Laufkennung, Zähler, endliche Policy-Tensoren und Verlustwert. Die zehn Heuristikläufe endeten vollständig. Automatische Grenze in simulierten Stunden gemäß ceil(811 × 2) = 1622.

```json
{
  "checked_at_utc": "2026-12-20T12:05:27.642909+00:00",
  "checkpoint_sha256": "19330e693d0f39de9a5f0c278394e9de079c67ab1baedc57fc65fbf84531824b",
  "episodes": 38,
  "regular_episodes": 38,
  "limit_episodes": 0,
  "collections_completed": 19,
  "gradient_updates": 482,
  "last_loss": 0.05458293855190277
}
```

pip check und alle 146 Tests bestanden nach erneuter Ausführung mit direkter Ausgabeumleitung. Ein erster Testaufruf wurde durch PowerShell beim erwarteten Negativtest zu doppelten Seeds abgebrochen. Resume bestätigte 38 gelernte Episoden ohne neue Baselines. Abschlussprüfung und Qualitätsvergleich stehen aus.
