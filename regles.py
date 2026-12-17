"""Recherche de RÈGLES DE COMPORTEMENT pour Jarvis, testées en A/B sur le banc générique.

1. Le « chercheur » lit les défauts relevés au dernier banc d'essai et propose des règles courtes.
2. Chaque règle candidate est testée : banc complet SANS la règle, puis AVEC (même modèle : la base du cerveau).
3. Une règle est publiée dans regles/validees.json seulement si elle fait mieux (+0,3) sans faire baisser un cas de plus d'1 point.
Jarvis récupère ces règles et te les propose : elles ne s'appliquent qu'après ta validation.
Rappel honnête : une règle améliore le comportement (consignes), ce n'est pas un entraînement des poids.

Usage : python regles.py [--max 3]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import httpx

import evaluer

ICI = Path(__file__).resolve().parent
DOSSIER = ICI / "regles"

CHERCHEUR = """/no_think
Tu es le CHERCHEUR du laboratoire de Jarvis (assistant personnel francophone). Voici les défauts relevés au banc d'essai.
Propose jusqu'à 3 règles de comportement COURTES (une phrase impérative chacune) qui corrigeraient ces défauts sans nuire au reste.
Réponds uniquement en JSON : {"regles": ["...", "..."]}"""


def _json(t: str) -> dict:
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    for m in reversed(re.findall(r"\{.*\}", t, re.S)):
        try:
            return json.loads(m)
        except ValueError:
            continue
    return {}


def charger(nom: str, defaut):
    f = DOSSIER / nom
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else defaut


def tester(client, modele: str, banc: list, juges: list[str], regle: str | None) -> dict:
    consigne_origine = evaluer.CONSIGNE
    if regle:
        evaluer.CONSIGNE = consigne_origine + " " + regle
    try:
        return evaluer.evaluer_modele(client, modele, banc, juges)
    finally:
        evaluer.CONSIGNE = consigne_origine


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=3)
    a = ap.parse_args()
    cand = json.loads((ICI / "candidats.json").read_text(encoding="utf-8"))
    banc = json.loads((ICI / "banc.json").read_text(encoding="utf-8"))["cas"]
    etat = json.loads((ICI / "etat_jarvis.json").read_text(encoding="utf-8")) if (ICI / "etat_jarvis.json").exists() else {}
    modele = etat.get("base_cerveau") or cand.get("base_cerveau", "qwen3:4b")     # le cerveau réellement utilisé par Jarvis
    juges = [j for j in cand.get("juges", [cand.get("juge")]) if j and j != modele] or [modele]
    for m in {modele, *juges}:
        subprocess.run(["ollama", "pull", m], check=True)
    client = httpx.Client()
    DOSSIER.mkdir(exist_ok=True)
    testees, validees = charger("testees.json", []), charger("validees.json", [])
    candidates = charger("candidates.json", [])
    dernier = ICI / "resultats" / "dernier.json"
    if dernier.exists():                       # le chercheur s'inspire des défauts réels du dernier banc
        defauts = {k: v for r in json.loads(dernier.read_text(encoding="utf-8"))["resultats"]
                   if r.get("nom") == modele for k, v in r.get("defauts", {}).items()}
        if defauts:
            rep, _ = evaluer.chat(client, juges[0], [{"role": "system", "content": CHERCHEUR},
                                                     {"role": "user", "content": json.dumps(defauts, ensure_ascii=False)}], maxi=600)
            candidates += [r for r in _json(rep.get("content", "")).get("regles", []) if isinstance(r, str)]
    deja = {t["regle"] for t in testees}
    a_tester = [r for r in dict.fromkeys(candidates) if r not in deja][: a.max]
    if not a_tester:
        print("aucune règle nouvelle à tester")
        return
    ref = tester(client, modele, banc, juges, None)
    print(f"référence {modele} : {ref['moyenne']}/10")
    for regle in a_tester:
        r = tester(client, modele, banc, juges, regle)
        regression = any(r["notes"].get(k, 0) < v - 1 for k, v in ref["notes"].items())
        ok = r["moyenne"] >= ref["moyenne"] + 0.3 and not regression
        ligne = {"regle": regle, "avant": ref["moyenne"], "apres": r["moyenne"], "regression": regression, "validee": ok,
                 "modele": modele, "date": datetime.now(timezone.utc).isoformat(timespec="minutes")}
        testees.append(ligne)
        if ok:
            validees.append(ligne)
        print(f"{'VALIDÉE' if ok else 'rejetée'} {ref['moyenne']} → {r['moyenne']} : {regle}", flush=True)
    (DOSSIER / "testees.json").write_text(json.dumps(testees, ensure_ascii=False, indent=1), encoding="utf-8")
    (DOSSIER / "validees.json").write_text(json.dumps(validees, ensure_ascii=False, indent=1), encoding="utf-8")
    (DOSSIER / "candidates.json").write_text(json.dumps([c for c in dict.fromkeys(candidates) if c not in {t["regle"] for t in testees}],
                                                        ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
