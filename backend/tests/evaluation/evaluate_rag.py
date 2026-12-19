"""Offline, transparent lexical retrieval baseline over the six synthetic policies.

This evaluates document+section candidates, not the production vector retriever.
"""
from __future__ import annotations
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
POLICIES = ROOT / "data" / "policies"
CASES = Path(__file__).with_name("rag_cases.json")
STOP = {"what", "which", "how", "does", "should", "when", "who", "the", "for", "from", "with", "that", "this", "are", "is", "and", "may", "can", "i", "my", "to", "of", "a", "an", "in", "on", "do", "if", "it", "be", "per"}

def terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOP}

def passages() -> list[dict[str, str]]:
    result=[]
    for path in sorted(POLICIES.glob("*.md")):
        title=" ".join(path.stem.split("-"))
        section="Overview"; body=[]
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                if "\n".join(body).strip(): result.append({"source":path.name,"section":section,"text":"\n".join(body).strip(),"title":title})
                section=line[3:].strip(); body=[]
            elif not (line.startswith("# ") and not body): body.append(line)
        if "\n".join(body).strip(): result.append({"source":path.name,"section":section,"text":"\n".join(body).strip(),"title":title})
    return result

def rank(query: str, corpus: list[dict[str, str]]) -> list[dict[str, str]]:
    q=terms(query)
    return sorted(corpus,key=lambda p:(len(q & terms(p["title"]+" "+p["section"]+" "+p["text"]))/max(1,len(q)),p["source"],p["section"]),reverse=True)

def evaluate() -> dict:
    cases=json.loads(CASES.read_text()); corpus=passages()
    recalls=[]; reciprocal_ranks=[]; source_hits=[]; section_hits=[]
    unsupported=[]
    for case in cases:
        ordered=rank(case["query"],corpus); top=ordered[:3]
        expected=set(case["sources"])
        if expected:
            recalls.append(len(expected & {p["source"] for p in top})/len(expected))
            first=next((i+1 for i,p in enumerate(ordered) if p["source"] in expected and p["section"]==case["section"]),0)
            reciprocal_ranks.append(1/first if first else 0.0)
            source_hits.append(any(p["source"] in expected for p in top))
            section_hits.append(any(p["source"] in expected and p["section"]==case["section"] for p in top))
        else:
            all_policy_terms=set().union(*(terms(p["title"]+" "+p["section"]+" "+p["text"]) for p in corpus))
            unsupported.append(bool(terms(case["query"]) & all_policy_terms))
    return {"dataset_cases":len(cases),"answerable_cases":len(reciprocal_ranks),"unsupported_cases":len(unsupported),"recall_at_3":round(sum(recalls)/max(1,len(recalls)),4),"mrr_expected_section":round(sum(reciprocal_ranks)/max(1,len(reciprocal_ranks)),4),"source_hit_at_3":round(sum(source_hits)/max(1,len(source_hits)),4),"source_and_section_hit_at_3":round(sum(section_hits)/max(1,len(section_hits)),4),"unsupported_query_with_any_policy_term_overlap_rate":round(sum(unsupported)/max(1,len(unsupported)),4),"caveat":"Lexical baseline on six synthetic files; not production-vector retrieval, semantic relevance, or validated refusal/citation behavior."}

if __name__ == "__main__": print(json.dumps(evaluate(),indent=2))
