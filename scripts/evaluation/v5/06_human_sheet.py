#!/usr/bin/env python3
"""v5, step 6: a blind reading sheet for a PERSON, to check the model readers' "documents settle the question" labels.

Every blind label so far comes from one model (gate readers 1-3, the PubMedQA reader). This draws 40 of those rows:
20 BioASQ gate rows (reader 2, 250 labelled) and 20 PubMedQA real-retrieval rows (200 labelled), in each set 10 the
reader called "none" and 10 it called answered (yes / no / mixed), simple random within the cell. The rows are
shuffled together, so neither the position nor the set says anything about the model's label.

Writes to evaluation_results/v5/human/:
  sheet.html   self-contained page: question + documents, label buttons, autosave in the browser, export to a file
  blind.jsonl  the same 40 items as text (item, question, documents); no labels
  key.json     item -> set, source row, model reader's label and confidence. DO NOT OPEN before labelling.
The page and blind.jsonl hold abstract text and BioASQ questions: not committed.
Scoring: 07_human_score.py (written before any human label exists).
"""
import argparse
import html
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
V5 = ROOT / "evaluation_results" / "v5"
SETS = {  # set -> (blind items, model reader's labels, key)
    "gate": ("gate/hand/blind_r2.jsonl", "gate/hand/labels_r2.jsonl", "gate/hand/key_r2.json"),
    "pubmedqa": ("pubmedqa_retrieval/hand/blind.jsonl", "pubmedqa_retrieval/hand/labels.jsonl",
                 "pubmedqa_retrieval/hand/key.json"),
}

RULE = """<p>For each item decide whether the five documents, <b>by themselves</b>, answer the question. Use only the
document text, never your own knowledge: if you know the answer but the documents do not state it, the label is
<b>Not settled</b>.</p>
<ul>
<li><b>Yes</b>: at least one document states a finding that settles the question as asked, and the answer is yes.</li>
<li><b>No</b>: at least one document states a finding that settles the question as asked, and the answer is no.</li>
<li><b>Mixed</b>: documents state findings that settle it in opposite directions.</li>
<li><b>Not settled</b>: no document states a finding that settles the question as asked. This includes: only aims,
methods, hypotheses or calls for research; background that does not state the finding; a finding about a different
drug, gene, disease, species, population, intervention or outcome than the question asks about; documents that are on
the topic but leave the question open.</li>
</ul>
<p>A "finding" is a result, a conclusion, or a fact the document presents as established (a background sentence counts
if it states the fact outright). The finding must be about the same entity and relationship the question asks about;
do not bridge gaps with inference beyond a plain reading.</p>
<p>Take "Not settled" seriously in both directions: do not use it when a document plainly states the answer, and do
not call a question answered when the documents only come close. Mark <b>unsure</b> when you could see it going the
other way.</p>
<p>This is the rule the model readers were given, word for word apart from the label name. Questions are yes/no
biomedical questions; documents are chunks of PubMed abstracts returned by keyword search.</p>"""

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Blind reading sheet</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#fbfaf7;--fg:#1c1b19;--mute:#6b675f;--line:#dcd8cf;--card:#fff;--acc:#1f5f8b;--ok:#2f6f4f}
@media(prefers-color-scheme:dark){:root{--bg:#161514;--fg:#e9e6df;--mute:#9a958b;--line:#34322e;--card:#1e1d1b;--acc:#7fb6dc;--ok:#7fc49f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 Georgia,"Iowan Old Style",serif}
main{max-width:760px;margin:0 auto;padding:20px 18px 120px}
h1{font-size:22px;margin:8px 0}h2{font-size:19px;line-height:1.35;margin:6px 0 14px}
.small,.rule{font:14px/1.5 system-ui,sans-serif;color:var(--mute)}.rule{color:var(--fg)}
details{border:1px solid var(--line);border-radius:6px;padding:8px 12px;margin:10px 0;background:var(--card)}
summary{cursor:pointer;font:600 14px system-ui,sans-serif}
.doc{border-left:3px solid var(--line);padding:2px 0 2px 12px;margin:12px 0}
.doc b{font:600 13px system-ui,sans-serif;color:var(--mute);margin-right:6px}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:10px 0;font:14px system-ui,sans-serif}
.row span.k{min-width:92px;color:var(--mute)}
button{font:600 14px system-ui,sans-serif;padding:7px 13px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}
button.on{background:var(--acc);border-color:var(--acc);color:#fff}
button:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
input[type=text]{flex:1;min-width:200px;font:14px system-ui,sans-serif;padding:7px 9px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
#bar{position:fixed;left:0;right:0;bottom:0;background:var(--card);border-top:1px solid var(--line)}
#bar div{max-width:760px;margin:0 auto;padding:10px 18px;display:flex;gap:8px;align-items:center;font:14px system-ui,sans-serif}
#dots{display:flex;flex-wrap:wrap;gap:3px;margin:10px 0}
#dots a{width:17px;height:17px;border-radius:3px;border:1px solid var(--line);font:10px/15px system-ui;text-align:center;color:var(--mute);cursor:pointer;text-decoration:none}
#dots a.done{background:var(--ok);border-color:var(--ok);color:#fff}#dots a.cur{outline:2px solid var(--acc)}
.sp{flex:1}
</style></head><body><main>
<h1>Blind reading sheet: do the documents settle the question?</h1>
<p class="small">__N__ items. Labels save in this browser as you go; use <b>Export</b> at the end and keep the file as
<code>labels_human.jsonl</code> next to this page. Do not open <code>key.json</code> or any other label file first.
Keys: <b>y</b> yes, <b>n</b> no, <b>m</b> mixed, <b>x</b> not settled, <b>u</b> unsure, <b>1-5</b> deciding document,
<b>&larr; &rarr;</b> previous / next (when the note box is not focused).</p>
<details><summary>The rule (read once before starting)</summary><div class="rule">__RULE__</div></details>
<div id="dots"></div>
<div id="item"></div>
</main>
<div id="bar"><div><button id="prev">&larr; Previous</button><button id="next">Next &rarr;</button>
<span id="prog"></span><span class="sp"></span><button id="exp">Export labels</button></div></div>
<script>
const ITEMS = __ITEMS__;
const KEY = "raft-v5-human-sheet-__TAG__";
let S = JSON.parse(localStorage.getItem(KEY) || "{}"), cur = 0;
const LABELS = [["yes","Yes"],["no","No"],["mixed","Mixed"],["none","Not settled"]];
const esc = s => s.replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function save(){ localStorage.setItem(KEY, JSON.stringify(S)); }
function get(i){ return S[i] || (S[i] = {label:null, evidence_doc:null, confidence:"high", note:""}); }
function render(){
  const it = ITEMS[cur], a = get(it.item);
  let h = `<p class="small">Item ${cur+1} of ${ITEMS.length}</p><h2>${esc(it.question)}</h2>`;
  for (const d of it.documents) h += `<div class="doc"><b>${d.id}</b>${esc(d.text)}</div>`;
  h += `<div class="row"><span class="k">Label</span>` + LABELS.map(([v,t]) =>
       `<button data-l="${v}" class="${a.label===v?"on":""}">${t}</button>`).join("") + `</div>`;
  h += `<div class="row"><span class="k">Deciding doc</span>` + it.documents.map(d =>
       `<button data-d="${d.id}" class="${a.evidence_doc===d.id?"on":""}">${d.id}</button>`).join("") +
       `<span class="small">(optional)</span></div>`;
  h += `<div class="row"><span class="k">Confidence</span><button data-c="high" class="${a.confidence==="high"?"on":""}">Sure</button>` +
       `<button data-c="low" class="${a.confidence==="low"?"on":""}">Unsure</button></div>`;
  h += `<div class="row"><span class="k">Note</span><input type="text" id="note" value="${esc(a.note).replace(/"/g,"&quot;")}" placeholder="optional: the deciding sentence, or why nothing settles it"></div>`;
  document.getElementById("item").innerHTML = h;
  document.getElementById("note").oninput = e => { a.note = e.target.value; save(); };
  const done = ITEMS.filter(x => S[x.item] && S[x.item].label).length;
  document.getElementById("prog").textContent = `${done} of ${ITEMS.length} labelled`;
  document.getElementById("dots").innerHTML = ITEMS.map((x,i) =>
    `<a data-i="${i}" class="${S[x.item]&&S[x.item].label?"done":""} ${i===cur?"cur":""}">${i+1}</a>`).join("");
}
function setv(k, v){ const a = get(ITEMS[cur].item);
  if (k === "evidence_doc" && a[k] === v) v = null;
  a[k] = v; if (k === "label" && v === "none") a.evidence_doc = null; save(); render(); }
function go(i){ cur = Math.max(0, Math.min(ITEMS.length-1, i)); render(); window.scrollTo(0,0); }
document.addEventListener("click", e => { const t = e.target;
  if (t.dataset.l) setv("label", t.dataset.l); else if (t.dataset.d) setv("evidence_doc", t.dataset.d);
  else if (t.dataset.c) setv("confidence", t.dataset.c); else if (t.dataset.i) go(+t.dataset.i); });
document.getElementById("prev").onclick = () => go(cur-1);
document.getElementById("next").onclick = () => go(cur+1);
document.addEventListener("keydown", e => { if (e.target.tagName === "INPUT" || e.metaKey || e.ctrlKey || e.altKey) return;
  const m = {y:"yes", n:"no", m:"mixed", x:"none"};
  if (m[e.key]) setv("label", m[e.key]); else if (e.key === "u") setv("confidence", get(ITEMS[cur].item).confidence === "low" ? "high" : "low");
  else if ("12345".includes(e.key) && ITEMS[cur].documents[+e.key-1]) setv("evidence_doc", "D"+e.key);
  else if (e.key === "ArrowRight") go(cur+1); else if (e.key === "ArrowLeft") go(cur-1); });
document.getElementById("exp").onclick = () => {
  const missing = ITEMS.filter(x => !(S[x.item] && S[x.item].label)).length;
  const lines = ITEMS.filter(x => S[x.item] && S[x.item].label).map(x => JSON.stringify(Object.assign({item:x.item}, S[x.item])));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n")+"\\n"], {type:"application/x-ndjson"}));
  a.download = "labels_human.jsonl"; a.click();
  document.getElementById("prog").textContent = missing ? `exported; ${missing} items still unlabelled` : "exported, all items labelled";
};
render();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_cell", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=str(V5 / "human"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    picked = []
    for name, (blind, labels, key) in SETS.items():
        items = {x["item"]: x for x in map(json.loads, open(V5 / blind))}
        labs = {x["item"]: x for x in map(json.loads, open(V5 / labels))}
        src = {int(i): q for i, q in json.load(open(V5 / key))["items"].items()}
        assert set(items) == set(labs) == set(src), name
        for cell in ("none", "answers"):
            pool = sorted(i for i, x in labs.items() if (x["label"] == "none") == (cell == "none"))
            for i in rng.sample(pool, a.per_cell):
                picked.append({"set": name, "cell": cell, "source_item": i, "source_row": src[i],
                               "reader_label": labs[i]["label"], "reader_confidence": labs[i]["confidence"],
                               "reader_evidence_doc": labs[i]["evidence_doc"], "reader_note": labs[i]["note"],
                               "question": items[i]["question"], "documents": items[i]["documents"]})
    rng.shuffle(picked)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    blind_items = [{"item": n, "question": p["question"], "documents": p["documents"]} for n, p in enumerate(picked)]
    with open(out / "blind.jsonl", "w") as f:
        for x in blind_items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    keyd = {"seed": a.seed, "per_cell": a.per_cell,
            "reader": {"gate": "reader 2 (labels_r2.jsonl)", "pubmedqa": "PubMedQA reader (labels.jsonl)"},
            "items": {str(n): {k: p[k] for k in ("set", "cell", "source_item", "source_row", "reader_label",
                                                 "reader_confidence", "reader_evidence_doc", "reader_note")}
                      for n, p in enumerate(picked)}}
    json.dump(keyd, open(out / "key.json", "w"), indent=1)
    page = (PAGE.replace("__N__", str(len(picked))).replace("__RULE__", RULE)
            .replace("__TAG__", f"s{a.seed}n{len(picked)}")
            .replace("__ITEMS__", json.dumps(blind_items, ensure_ascii=False).replace("</", "<\\/")))
    (out / "sheet.html").write_text(page, encoding="utf-8")
    words = sum(len(d["text"].split()) for p in picked for d in p["documents"])
    print(f"{len(picked)} items, {words} words of documents (~{words / 230 / 60:.1f} h at 230 wpm) -> {out}")
    # position must not carry the label: longest run of one cell and cell counts in the first half
    cells = [p["cell"] for p in picked]
    print("first half none:", cells[:len(cells) // 2].count("none"), "of", len(cells) // 2)
    _ = html  # (escape is done in the page script)


if __name__ == "__main__":
    main()
