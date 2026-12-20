# Prüfung des Trainingsstarts

Der Lauf verwendet [Quellstand 3e13ad2](https://github.com/ghackenberg/SpineML/tree/3e13ad2cf2c22c3847567f9ef7afa94118a2b211) und die Einstellungen aus [Abschnitt 6 der Anleitung](../NEW_PC_SETUP.md). Die spätere Bereinigung der Altmodelle änderte den Trainingscode nicht.

- Der GPU-Rechentest, pip check und 146 automatisierte Tests waren erfolgreich.
- Ein separater Techniktest verarbeitete zwei Episoden mit absichtlich kurzer Zeitgrenze. Modell und Checkpoint wurden erzeugt.
- Der Hauptlauf startete ohne --resume in einem neuen Ordner. Das Log beginnt bei null. Die Netzinitialisierung verwendet Seed 201.
- Trainingsseeds 1–30, Kalibrierungsseeds 31–40 und reservierte Testseeds 91–100 überschneiden sich nicht. Zwei Worker sammeln zusammen höchstens zwei Episoden pro Lernphase. Nach jeder Sammlung wird gesichert.

## Offene Prüfpunkte

Die Checkpoints belegen Fortschritt. Für eine Aussage über die Güte fehlen reguläre Abschlussquoten, Limitabbrüche und Kosten auf den reservierten Seeds. Für den Vergleich mit der Heuristik dieselben Szenarien und Bewertungsgewichte verwenden, die Aktionsauswahl dokumentieren und Abbrüche separat ausweisen. Die Gewichte selbst sind hier nicht enthalten.
