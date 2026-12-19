# Diagnose: Warum argmax wartet und Sampling weiterarbeitet

## Nachgewiesene Ursache des beobachteten Stillstands

Beim eingefrorenen 50-Episoden-Modell erhält **Warten beim Hauptroboter einen
höheren Einzelwert als jede einzelne Abholaktion**. Die Auswahl des
wahrscheinlichsten Kandidaten (`argmax`) wählt deshalb wiederholt Warten,
obwohl gültige Abholaktionen angeboten werden.

Das ist kein nachgewiesener Masken- oder Indexfehler: Im Protokoll stimmen
Rohkandidaten, gültige Zahlenplätze und ausgewählte Indizes überein. Das Maximum
ist eindeutig; Warten steht am Ende der Kandidatenliste und gewinnt nicht
aufgrund eines Gleichstands oder einer Bevorzugung von Index 0.

## Konkretes Beispiel: drei freigegebene Jobs

Seed 81, Entscheidung 25, Simulationszeit 1 h, aktuelles Objekt `Main robot`.
Drei Jobs sind freigegeben und können abgeholt werden:

| Kandidat | Index | Auswahlwahrscheinlichkeit |
| --- | ---: | ---: |
| Job Housing batch A:0 abholen | 0 | 24,75 % |
| Job Housing batch A:1 abholen | 1 | 24,74 % |
| Job Housing batch A:2 abholen | 2 | 24,74 % |
| Warten | 3 | **25,76 %** |

Die drei Abholaktionen haben **zusammen 74,24 %**, aber jede einzelne liegt
unter Warten. `argmax` vergleicht Einzelkandidaten, nicht die zusammengefasste
Gruppe „irgendeinen Job abholen“. Es wählt deshalb Warten. Sampling würde in
dieser protokollierten Situation mit insgesamt 74,24 % eine Abholaktion ziehen.
Die Prozentwerte sind gerundet.

Später, bei Entscheidung 100 und Zeit 55 h, sind alle 24 Jobs freigegeben.
Es gibt 24 Abholkandidaten und eine Warteaktion:

- Warten: **4,37 %**, trotzdem der größte Einzelwert.
- Höchste einzelne Abholwahrscheinlichkeit: rund **3,99 %**.
- Alle Abholaktionen zusammen: **95,63 %**.

Auch hier wählt `argmax` Warten. Eine geringe absolute Wartewahrscheinlichkeit
bedeutet somit nicht, dass die gierige Auswahl selten wartet.

## Was die tatsächlich ausgeführten Präfixe zeigen

Pro Modus und Seed wurden die ersten 100 Auswahlentscheidungen protokolliert.
Das ist ein Diagnosepräfix, keine vollständige Episode und kein neues
Entscheidungslimit für Training oder normale Auswertung.

| Seed | Modus | Hauptroboter-Entscheidungen | Davon Warten | Davon Abholen/Ablegen |
| --- | --- | ---: | ---: | ---: |
| 81 | Wahrscheinlichster Kandidat | 55 | 55 | 0 |
| 82 | Wahrscheinlichster Kandidat | 55 | 55 | 0 |
| 81 | Stochastisch | 15 | 2 | 13 |
| 82 | Stochastisch | 12 | 0 | 12 |

In beiden argmax-Präfixen wurden außerdem 24 `release_job`-Aktionen und
21 `wait_job`-Aktionen gewählt. Der Hauptroboter wählte bei **allen 55 seiner
protokollierten Entscheidungen** `wait_main_robot`, obwohl Abholkandidaten
vorhanden waren. Es ist also nicht einfach ein Fall fehlender Jobfreigaben.

Die stochastischen Präfixe enthalten tatsächliche Abhol-/Ablegeauswahlen des
Hauptroboters und der Korridorroboter sowie Maschinenaufnahmen. Die
Trajektorien und die Zahl der Anfragen je Objekttyp unterscheiden sich danach;
die Rohzählungen sind kein Vergleich identischer Folgezustände.

Die vorhandenen **vollständigen** Auswertungen auf denselben Seeds zeigen
das Endergebnis: argmax 0/2 vollständige Läufe, Sampling 2/2. Diese Aussage
stammt aus `evaluation_deterministic.json` und `evaluation_stochastic.json`,
nicht aus den bei 100 Entscheidungen beendeten Diagnosepräfixen.

## Zusammenhang mit dem Training

Das Training wählte Aktionen stochastisch aus der gelernten Verteilung.
Alle 50 Trainingsepisoden endeten regulär. Die nachträgliche Umstellung auf
„immer den größten Einzelwert wählen“ ist eine andere Verhaltensregel und
muss diese erfolgreichen Verläufe nicht reproduzieren.

Bei terminaler Belohnung und `gamma=1` erhalten die gespeicherten
Entscheidungen einer Episode denselben Abschlussreturn; auch Warteentscheidungen
gehören dazu. Dies kann für eine spätere Untersuchung des Lernverhaltens
relevant sein. **Die Protokolle beweisen aber nicht, warum die konkreten
Gewichte Warten höher einordnen, dass gar nicht gelernt wurde oder dass
REINFORCE falsch implementiert ist.**

Ein längeres Stundenlimit allein löst die nachgewiesene Auswahlregel nicht:
Schon in diesen protokollierten Situationen wird eine vorhandene Arbeitsoption
zugunsten des individuell etwas höher bewerteten Wartens nicht gewählt.
Die vollständigen argmax-Läufe hatten bis 1622 h keinen gemessenen Transport.

## Konsequenz, ohne stille Änderungen

Für weitere Vergleiche sollte der Auswahlmodus ausdrücklich benannt werden.
Die vorhandene Option `--stochastic` untersucht die gelernte stochastische
Policy; `argmax` untersucht ihre gierige Ableitung. Die Ergebnisse dürfen
nicht zu einem gemeinsamen RL-Mittelwert vermischt werden.

Für dieses Modell spricht die Diagnose dafür, zunächst die stochastische
Verwendung auf weiteren getrennten Fällen und mit mehreren Policy-Seeds zu
prüfen, statt argmax ungeprüft als bessere Vorhersage anzunehmen oder blind
tagelang weiterzutrainieren. Die frühere Standardheuristik hatte auf den
beiden bisherigen Fällen niedrigere gewichtete Kosten; Sampling ist damit
noch kein Nachweis einer überlegenen Steuerung.

Warten wird **nicht pauschal verboten**: Es kann bei belegten Ressourcen
notwendig sein. Ein Filter, der Arbeitsaktionen erzwingt, wäre eine zusätzliche
Steuerungsregel und müsste separat definiert und getestet werden. Ebenso
wurden Belohnung, Netzarchitektur, Lernparameter und Standard-Auswahlmodus
in dieser Diagnose nicht geändert.

## Umfang und Verifikation

- Vier Präfixe mit jeweils 100 Entscheidungen; alle 400 Kandidaten-/Masken-
  Zuordnungen und ausgewählten Indizes sind gültig.
- In allen 400 Datensätzen ist der höchste Logit eindeutig; kein exakter
  Gleichstand erklärt das Ergebnis.
- Zwischen beiden Modi ist die erste kodierte Beobachtung je Seed identisch
  (Fingerprint im Summary). Danach unterscheiden sich die Zustandsfolgen.
- Die zusätzliche Logit-Beobachtung läuft ohne Gradienten mit gesicherten
  Python-, NumPy- und PyTorch-Zufallszuständen. Die eigentliche Wahl erfolgt
  genau einmal über das bestehende `model.predict()`.
- Alle **135 Tests** bestehen, einschließlich der neuen Diagnosetests.
- Modell-SHA256 vor und nach der Diagnose unverändert:
  `8f45f2cd20fdad172cffd84d5462cce50d44fefc99ccf3f72cc43ec0f07fca97`.
- Kein Training wurde gestartet, keine Standardeinstellung geändert, kein
  vorheriger Bericht überschrieben. Nach Abschluss war kein Diagnoseprozess aktiv.

Die lokalen Originalprotokolle liegen unter
`rl_runs/calibrated_pilot_20261219/action_diagnosis_20261219/`:
`summary.json` und je eine JSONL-Datei für Modus/Seed. Sie speichern kleine
Aktions-/Wahrscheinlichkeitsdatensätze, keine vollständigen Beobachtungsarrays.

Erneuter Diagnoseaufruf benötigt einen anderen neuen Ausgabeordner:

```powershell
.\.venv-reinforce\Scripts\python.exe sources/tools/trace_rl_actions.py --run-dir rl_runs/calibrated_pilot_20261219/training --model sources/examples/normal/example-5.py --seeds 81 82 --modes argmax sampling --trace-decisions 100 --output-dir rl_runs/action_trace_new
```
