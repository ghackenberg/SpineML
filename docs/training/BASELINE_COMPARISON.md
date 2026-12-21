# Vergangene Episoden als Return-Baseline vergleichen

## Ergebnis des ersten Vorversuchs vom 21.12.2026

**Die Lernbaseline löste das Warteproblem nicht.** Im deterministischen
200er-Präfix gab B zwar alle 24 Jobs frei, wählte danach aber 176-mal
`wait_main_robot` ohne Jobabschluss. A wählte 200-mal `wait_job` ohne Freigabe.
Das ist ein Teilfortschritt beim Start, keine produktive Gesamtsteuerung.
Der Befund war auf Entwicklungs-Seeds 41 und 42 gleich.

Nach je 12 regulären Trainingsepisoden und 148 Adam-Schritten ergaben die
vollständigen stochastischen Entwicklungsläufe (Policy-Seed 501):

| Return-Baseline | Kosten Seed 41 | Kosten Seed 42 | Mittelwert |
| --- | ---: | ---: | ---: |
| Keine | 16.4404 | 15.6483 | 16.0444 |
| Vergangenes Episodenmittel | 16.3937 | 16.4675 | 16.4306 |

Alle Läufe wurden regulär beendet. Ein Fall war mit Baseline geringfügig
günstiger, der andere ungünstiger. Dieser kleine Versuch zeigt keinen
überzeugenden Gesamtnutzen und ist kein allgemeiner Beweis gegen Baselines.
Alle sechs Vergleichbarkeitsprüfungen bestanden; MC201 blieb unverändert.
Der Standardmodus bleibt `none`, es wurde kein Langtraining freigegeben.
Lokale Rohdaten und Bericht: `rl_runs/experiments/baseline_ab_20261221_0953/`.
Diese ignorierten Laufdateien werden nicht automatisch durch Git veröffentlicht.

## Implementierte optionale Variante

Die optionale Variante `past-episode-mean` zieht vom REINFORCE-Lernsignal
einen festen Vergleichswert ab. Der Standard bleibt `none`: Ohne ausdrückliche
Auswahl läuft das bisherige REINFORCE-Verfahren weiter. Das ist eine
Return-Baseline zur möglichen Varianzreduktion, nicht die Standardheuristik
für Zeitreferenzen oder die Kalibrierung der Simulationszeitgrenze. Die
vorhandenen Standardheuristik-Läufe mit Baseline-Seeds 31–40, ihre
Zeitreferenzen und die daraus festgelegte Zeitgrenze bleiben unverändert.

## Exakte Definition

Diese Variante ist ausschließlich für `gamma=1` vorgesehen. Die Umgebung
liefert weiterhin dieselbe terminale Episodenbelohnung `R_e`; vorherige
Entscheidungen haben Belohnung 0. Deshalb ist der rohe Return jeder
Entscheidung dieser Episode `G_e,t = R_e`. Auch eine am Simulationszeitlimit
beendete Episode mit Endbelohnung `-1` gehört vollständig dazu.

Vor Sammlung `k` werden ausschließlich die Episoden aus bereits vollständig
gelernten früheren Sammlungen desselben Trainingslaufs berücksichtigt:

```text
N_k = Anzahl dieser früheren Trainingsepisoden
S_k = Summe ihrer terminalen Episodenbelohnungen
b_k = S_k / N_k, falls N_k > 0, sonst 0
A_e,t = G_e,t - b_k
```

Jede Episode zählt genau einmal und gleich viel, unabhängig von ihrer
Entscheidungsanzahl. Es werden weder nur erfolgreiche Episoden noch nur
positive Belohnungen ausgewählt. Entwicklungs-/Testläufe und die alten
Referenzläufe gehen nicht in `N_k` oder `S_k` ein.

`b_k` wird vor der Sammlung eingefroren und bleibt während aller Minibatches
und Adam-Schritte dieser Sammlung gleich. Die Episoden der aktuellen
Sammlung fließen erst nach sämtlichen erfolgreichen Updates in die Zähler
ein; sie beeinflussen also erst die nächste Sammlung. In der ersten
Sammlung gilt `b_1 = 0`, somit `A = G`.

Der Loss verwendet `A` als Gewicht für die negative Log-Wahrscheinlichkeit
der gewählten Aktion. Es gibt keinen Critic, kein zusätzliches Netz und
keine Division durch eine Standardabweichung. Die Belohnungsformel,
Return-Berechnung, Netzwerkarchitektur und Kandidaten bleiben unverändert.
Die protokollierten Standardabweichungen sind lediglich Diagnosen, keine
Normalisierungsschritte. Ein positives `A` bedeutet besser als der bisherige
Vergleichswert, ein negatives `A` schlechter; es bedeutet nicht zwingend
eine positive beziehungsweise negative rohe Belohnung.

Die Loss-Werte beider Varianten sind wegen der unterschiedlichen
Lerngewichte nicht direkt als Qualitätsmaß vergleichbar. Ein negativer
zentrierter Loss ist für sich genommen kein Fehler. Maßgeblich sind unter
anderem vollständige Episodenabschlüsse, Kosten und das beobachtete
Steuerungsverhalten, nicht allein die Richtung oder Größe des Loss.

Ein vergangenheitsbasierter, aktionsunabhängiger Vergleichswert vermeidet,
dass die aktuelle Episode ihren eigenen Vergleichswert bestimmt. Das ist
aber kein Nachweis, dass das gesamte hier verwendete Lernverfahren
unverzerrt ist: Die Übergänge werden in Minibatches aufgeteilt und die
Gewichte ändern sich durch mehrere Adam-Schritte. Der Versuch liefert
weder einen solchen Beweis noch eine garantierte Varianzreduktion oder
Leistungsverbesserung. Eine lange Historie kann einer sich ändernden Policy
auch hinterherlaufen.

## Zustand, Fortsetzen und Berichte

Ein vollständiger Trainingscheckpoint speichert den Modus, Episodenzähler,
Return-Summe und letzten Lernsignalbericht zusätzlich zu Netz-, Adam- und
Zufallszuständen. Gesichert wird nur an einer vollständig gelernten
Sammlungsgrenze, nach dem Übernehmen der neuen Episoden in die Baseline.
Ein mitten in einer Sammlung unterbrochener Lauf muss von einer früheren
vollständigen Trainingssicherung fortgesetzt werden; der finale Netzexport
ist kein Ersatz dafür.

Beim Fortsetzen darf der Modus nicht geändert werden. Alte Dateien ohne
Modus laden als `none`; fehlende Legacy-Angaben werden nicht in das alte
Manifest geschrieben und verändern dessen Signatur nicht. Der reine
Netzexport hält den Modus fest, enthält aber nicht den vollständigen
Trainingszustand zum Fortsetzen.

Neue Manifeste und Berichte nennen `baseline_mode` ausdrücklich. Der
Abschluss-/Fehlerbericht enthält außerdem `baseline_state` mit
`episode_count`, `return_sum`, `value` sowie `last_learning_signal` für die
zuletzt vorbereitete Sammlung. Dort stehen unter anderem der tatsächlich
verwendete Vergleichswert, rohe Returns, Advantages und positive/negative/
Null-Anzahlen der Entscheidungseinträge. `baseline_state.value` nach einem
Update ist bereits der Vergleichswert für die nächste Sammlung, nicht
unbedingt der in `last_learning_signal.baseline_used` verwendete Wert.
Bei einem Fehler kann der letzte Lernsignalbericht auch zu einer noch
nicht vollständig gelernten Sammlung gehören. Im Modus `none` wird keine
Baseline-Historie aufgebaut; der normale Lernsignalbericht bleibt leer.

`raw_return_std` und `advantage_std` dokumentieren die Streuung vor und
nach der Subtraktion. Eine konstante Verschiebung ändert diese Streuung
innerhalb derselben Sammlung nicht; bis auf Rundung sind gleiche Werte zu
erwarten. Das ist allein kein Test der Varianz des Policy-Gradienten. Die
Lernsignal-Mittelwerte gewichten Entscheidungseinträge, während der
Baseline-Mittelwert Episoden gleich gewichtet.

## Normaler Trainingsaufruf

Ein neuer Standardlauf mit aktivierter Return-Baseline kann so gestartet
werden; der Ausgabeordner muss neu oder leer sein:

```powershell
.\.venv-reinforce\Scripts\python.exe -u sources/tools/train_rl_policy.py `
  --output rl_runs/reinforce_past_mean_NEUER_NAME `
  --episodes 12 --workers 2 --episodes-per-update 2 `
  --gamma 1 --baseline-mode past-episode-mean
```

`--baseline-mode none` wählt ausdrücklich den bisherigen Pfad. Ein
aktivierter Baseline-Modus zusammen mit `gamma < 1` wird vor dem Training
mit einer klaren Fehlermeldung abgewiesen. Die neuronalen Berechnungen
benötigen weiterhin CUDA; die Simulationen laufen auf der CPU.

## Kontrollierter kleiner A/B-Versuch

Der separate Runner bereitet einen frischen Vergleich beider Modi vor:

```powershell
.\.venv-reinforce\Scripts\python.exe -u sources/tools/run_baseline_experiment.py `
  --output rl_runs/experiments/baseline_ab_NEUER_NAME --episodes 12
```

Der Ordner muss neu sein. `no_baseline` und `past_episode_mean` laufen
nacheinander in getrennten Prozessen, jeweils mit zwei Simulationsworkern
und zwei Episoden je Sammlung. Zwölf Trainingsepisoden je Variante ergeben
sechs vollständig gelernte Sammlungen. Beide Varianten verwenden `gamma=1`,
Lernrate `0.0001`, Batchgröße `64` und denselben Netz-Seed `201`.

Mit der gespeicherten zyklischen Trainings-Seedliste 1–30 erhält Worker 0
in diesen sechs Sammlungen die Seeds 1–6 und Worker 1 die Seeds 2–7. Zwölf
Episoden decken also nicht alle 30 Trainings-Seeds ab.

Die Netze und Optimierer werden frisch initialisiert, nicht aus den fertigen
Gewichten von MC201 weitertrainiert. Fabrik-/Bewertungskonfiguration,
Zeitreferenzen, Simulationszeitgrenze und Trainings-Seeds stammen aus
demselben Referenzlauf. MC201 wird nicht verändert und es werden keine
neuen Standardheuristik-Referenzen kalibriert.

Der Runner prüft gleiche Anfangsgewichte und Zufallszustände, gleiche erste
Trainingsepisoden und gleiche Gewichte nach der ersten Sammlung. Das letzte
Kriterium passt zur anfangs in beiden Varianten effektiven Baseline 0.
Spätere Episoden dürfen sich durch die unterschiedlichen Updates ändern.

`experiment.json` hält den Versuchsplan fest. Pro Variante werden Episoden,
Sammlungen, Baselinezustand vor/nach der Sammlung und tatsächlich verwendete
Lernsignale protokolliert. Anfangsnetz, fertiges Netz und vollständiger
Trainingscheckpoint liegen im jeweiligen Variantenordner.

Die Entwicklungs-Seeds sind standardmäßig `41` und `42`. Nach jeder
Sammlung werden Wahrscheinlichkeiten auf denselben vorab erfassten
Startbeobachtungen geprüft. Nach dem Training folgen vollständige
stochastische Entwicklungsläufe und für beide Varianten sowohl Argmax-
als auch Sampling-Startpräfixe mit standardmäßig höchstens 200 Entscheidungen
(`prefix_argmax_seed*.jsonl`, `prefix_sampling_seed*.jsonl`). Die Proben
lernen nicht mit, verändern nicht die Trainings-Baseline und ersetzen
keine vollständige Episode. Aus einem unvollständigen Präfix lassen sich
keine vollständigen Kosten oder Erfolgsquoten ableiten.

Die Prozessüberwachung erlaubt standardmäßig höchstens 1800 reale Sekunden
je Variante einschließlich Diagnosen. Ihr Abbruch ist kein reguläres
Episodenende und kein zusätzlicher gemessener Simulationszeitlimitfall.

Das ist ein Entwicklungsversuch mit nur einem Netz-Seed und kleinem
Trainingsbudget, kein Beleg für bessere Endqualität. Die Seeds 41/42 werden
zur Diagnose verwendet und sind danach kein unangetasteter Abschlusstest.
Die bisherigen MC201-Test-Seeds 91–100 werden nicht verwendet. Ein kleiner
Kostenunterschied oder ein geändertes Startpräfix erklärt weder das gesamte
Langzeittraining noch garantiert es ein besseres Endmodell.
