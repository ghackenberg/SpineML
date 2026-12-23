from pathlib import Path
import json
import csv
root = Path("rl_runs/wait_analysis")
data = {}
summary = []
for label, name in zip("ABC",["strong","weak","control"]):
    folder = Path("rl_runs") / f"mc_cost_reward_{name}_200"
    for mode, filemode in [("argmax","deterministic"),("sampling","stochastic")]:
        runs=json.loads((folder/f"development_0200_{filemode}.json").read_text())["runs"]
        for run in runs:
            seed=run['seed']
            summary.append([label,mode,seed,run['metrics']['completed_jobs'],run['voluntary_wait_count'],
                            run['decisions'],run['longest_voluntary_wait_streak']])
            path=root/label/f"{mode}_seed{seed}_policy501.jsonl"
            a=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            assert len(a)==(480 if label=="A" else 120)
            rows=[]
            for r in a:
                options=[[c["action_type"],c["probability"],c["payload"],c["logit"]] for c in r["candidates"]]
                rows.append(dict(time=r['simulation_time'],obj=r['current_object_id'],state=r['current_object'],
                        count=r['job_counts'],streak=r["transition"]["voluntary_wait_streak"],idx=r["selected_index"],
                        opts=options,others=r.get("other_probs"),fingerprint=r["input_hash"]))
            data[f"{label}-{mode}-{seed}"]=rows
with (root/"Ergebnisse.csv").open("w",encoding="utf-8-sig",newline="") as stream:
    writer=csv.writer(stream,delimiter=";")
    writer.writerow(["Netz","Modus","Seed","Fertige Jobs","Freiwilliges Warten","Entscheidungen","Längste freiwillige Wartefolge"])
    writer.writerows(summary)
page="""<!doctype html><html lang="de"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SpineML · Aktionsdiagnose</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:980px;background:#f4f6fa;color:#192f45;font:16px/1.5 system-ui;padding:24px}h1{font-size:30px;margin:6px 0}h2{font-size:20px;margin:0 0 10px}p{margin:8px 0}section{border:1px solid #d5dfe6;background:white;padding:18px;border-radius:12px;margin:14px 0}button,select,input{font:inherit;accent-color:#13656a}button,select{background:white;border:1px solid #aebaca;border-radius:5px;padding:5px 10px;cursor:pointer}label,button{display:inline-block;margin:4px}input{width:100%}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid #e6eaef;padding:7px}td:first-child,th:first-child{text-align:left}small,summary{color:#48647b}b{color:#006768}section{overflow:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer}tr.chosen{background:#e2f5ee}tr.wait{color:#a2470c}button:focus{outline:2px solid teal}#examples{margin-top:8px}#status{font-size:18px}
</style>
<small>SpineML · Example 5 · Stand nach 200 Trainingsepisoden</small>
<h1>Wann entscheidet sich das Netz fürs Warten?</h1>
<p>A gewichtet den Warteanteil mit 1, B mit 0,1 und C mit 0. Argmax wählt den einzelnen Kandidaten mit dem höchsten Wert. Sampling zieht aus der Verteilung mit Policy-Seed 501.</p>
<section><h2>Einzelne Entscheidungen</h2>
<label>Netz <select id="net"><option>A</option><option selected>B</option><option>C</option></select></label>
<label>Modus <select id="mode"><option value="argmax">Argmax</option><option value="sampling">Sampling</option></select></label>
<label>Seed <select id="seed"><option>41</option><option>42</option></select></label>
<div id="examples">Beispiele bei B <button onclick="jump(25)">Hauptroboter</button><button onclick="jump(56)">Seitenkorridor</button><button onclick="jump(120)">Wartefolge</button><br>Netz A · Seed 41 <button onclick="turn(247)">79. Warten</button><button onclick="turn(251)">Nächste Wahl: Abholen</button></div>
<input aria-label="Schritt" id="step" type="range" min="1" max="120" value="25">
<button id="prev">←</button><button id="next">→</button> <strong id="pos"></strong>
<p id="status"></p><p id="probs"></p>
<table><thead id="head"></thead><tbody id="actions"></tbody></table>
<p id="hint"></p>
<details><summary>Objektzustand, Eingabe-Prüfsumme und Aktionsdaten</summary><pre id="state"></pre></details>
<p><small>Gezeigt wird nur der Anfang des Laufs. Die Wartefolge zählt freiwillige Warteentscheidungen desselben Objekts einschließlich des aktuellen Schritts. Die Zahlen in den Spalten A, B und C bei Netz B stammen von exakt derselben Eingabe. In anderen Ansichten können die Zustände trotz gleicher Schrittnummer abweichen.</small></p></section>
<section><h2>Vollständige Entwicklungsprüfungen</h2>
<table><thead><tr><th>Netz · Modus</th><th>Seed</th><th>Jobs</th><th>Warten / Entscheidungen</th><th>Anteil</th><th>Längste Folge</th></tr></thead><tbody id="runs"></tbody></table>
<small>Die Seeds 41 und 42 dienen zur Entwicklung. Sie erlauben keine abschließende Rangfolge der Netze.</small></section>
<script>
const data=DATASET, runs=SUMMARY, el=id=>document.getElementById(id);
const fmt=x=>(x*100).toLocaleString('de-DE',{minimumFractionDigits:3,maximumFractionDigits:6})+' %';
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
function turn(n){el('net').value='A';el('mode').value='argmax';el('seed').value='41';draw();el('step').value=n;draw()}
function jump(n){el('net').value='B';el('mode').value='argmax';el('step').value=n;draw()}
function draw(){
 const label=el('net').value, path=data[[label,el('mode').value,el('seed').value].join('-')], s=el('step');
 s.max=path.length; const r=path[s.value-1], names=r.others?['A','B','C']:[label];
 el('pos').textContent='Schritt '+s.value+' von '+path.length+' · '+r.time.toFixed(2)+' h';
 el('status').textContent=r.obj+' · Wartefolge '+r.streak+' · '+r.count.completed+' Jobs fertig';
 const wait=r.opts.reduce((a,x)=>a+(x[0].startsWith('wait_')?x[1]:0),0);
 el('probs').textContent='Warten '+fmt(wait)+' · Alle anderen Aktionen zusammen '+fmt(1-wait);
 el('head').innerHTML='<tr><th>Kandidat</th>'+names.map(n=>'<th>Netz '+n+'</th>').join('')+'</tr>';
 el('actions').innerHTML=r.opts.map(([name,p,payload],i)=>'<tr class="'+(r.idx===i?'chosen ':'')+(name.startsWith('wait_')?'wait':'')+'"><td>'+esc(name)+' '+esc(payload.selected_job_id??'')+'</td>'+names.map(n=>'<td>'+fmt(n===label?p:r.others[n][i])+'</td>').join('')+'</tr>').join('');
 el('hint').textContent='Ausgewählt (grün) · '+r.opts[r.idx][0]+' · Höchste Einzelwahrscheinlichkeit '+fmt(Math.max(...r.opts.map(x=>x[1])));
 el('state').textContent=JSON.stringify({Objekt:r.state,Eingabe:r.fingerprint,Kandidaten:r.opts.map(([action,p,payload,logit])=>({action,p,payload,logit}))},null,2);
}
for(const k of ['net','mode','seed','step'])el(k).oninput=draw;
el('prev').onclick=()=>{el('step').stepDown();draw()}; el('next').onclick=()=>{el('step').stepUp();draw()};
el('runs').innerHTML=runs.map(([n,m,s,j,w,d,l])=>'<tr><td>'+n+' · '+m+'</td><td>'+s+'</td><td>'+j+'/24</td><td>'+w+' / '+d+'</td><td>'+fmt(w/d)+'</td><td>'+l+'</td></tr>').join('');
draw();</script></html>"""
(root/"Warteanalyse.html").write_text(page.replace("DATASET",json.dumps(data,ensure_ascii=False).replace("<","\\u003c")).replace("SUMMARY",json.dumps(summary)),encoding="utf-8")

