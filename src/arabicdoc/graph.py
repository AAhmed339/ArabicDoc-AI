"""Knowledge map of the library: documents and the entities they mention (organisations, people,
places, amounts, references, dates), linked when they co-occur on the same page.

This is an entity co-occurrence graph built from the rule-based extractor (extract.py); it does
not infer relation types with a language model. Uses: see which documents share a party or an
amount, find the pages where two entities appear together, and spot one key with two different
values across documents (``conflicts``).
"""

from __future__ import annotations

import re
from collections import defaultdict
from itertools import combinations

import networkx as nx

from .extract import Entity, extract_document
from .text import normalize_arabic

RELATIONS = {"mentions": ("يذكر", "mentions"), "co_occurs": ("يظهران في الصفحة نفسها (تزامن، لا علاقة مؤكدة)", "appear on the same page (co-occurrence, not a confirmed relation)"),  # noqa: E501
             "party": ("طرف في العقد (علاقة مؤكدة من نص العقد)", "party to the contract (confirmed by the contract text)")}  # noqa: E501
# Words that do not identify an organisation or a person ("Co.", "شركة", "Services", "Mr.").
_GENERIC_NAME = {"شركه", "مؤسسه", "مجموعه", "للخدمات", "الخدمات", "خدمات", "الذكيه", "المحدوده", "للتجاره", "التجاريه",
                 "co", "company", "corp", "corporation", "est", "establishment", "group", "services", "service",
                 "smart", "ltd", "limited", "llc", "inc", "trading", "the", "al", "mr", "mrs", "ms", "dr",
                 "السيد", "السيده"}


def _name_parts(v: str) -> list[str]:
    from .grounding import _skeleton_ar, _skeleton_lat

    out = []
    for w in re.findall(r"[A-Za-z][A-Za-z'\-]+|[\u0621-\u064a]+", v):
        w = normalize_arabic(w.lower())
        if w in _GENERIC_NAME or len(w) < 2:
            continue
        out.append(_skeleton_lat(w) if w.isascii() else _skeleton_ar(w))
    return [x for x in out if len(x) >= 2]


def same_name_across_scripts(a: str, b: str) -> bool:
    """An Arabic and a Latin spelling of one name: every distinctive part matches by consonant skeleton
    ("فيصل سعد القحطاني" / "Faisal Saad Al-Qahtani", "شركة نخلة" / "Nakhla Co."). Used only inside one
    document, where the bilingual text writes the same party twice."""
    pa, pb = _name_parts(a), _name_parts(b)
    if not pa or not pb or a.isascii() == b.isascii():
        return False
    short, long_ = sorted((pa, pb), key=len)
    return all(any(x == y or x.endswith(y) or y.endswith(x) for y in long_) for x in short)


def _key(e: Entity, doc_id: str = "") -> str:
    """One node per entity: names are merged across spelling variants (hamza, taa marbuta, case, spaces)."""
    v = e.value
    if e.type == "MONEY":  # equal amounts in two documents are not one entity: an amount node is per document
        return f"MONEY:{doc_id}:{v}"
    if e.type in ("ORG", "PERSON", "LOCATION"):
        v = " ".join(normalize_arabic(v.lower()).split())
    return f"{e.type}:{v}"

GRAPH_TYPES = ("ORG", "PERSON", "LOCATION", "MONEY", "REFERENCE", "CR_NUMBER", "VAT_NUMBER")
COLORS = {"DOC": "#1E2A38", "ORG": "#0E7C66", "PERSON": "#C9822B", "LOCATION": "#4C7BB5", "MONEY": "#B44B3A",
          "REFERENCE": "#7A5BA6", "DATE": "#6B7A8F", "CR_NUMBER": "#2F8F83", "VAT_NUMBER": "#2F8F83"}


def build_graph(docs, entities: dict[str, list[Entity]] | None = None, types=GRAPH_TYPES,
                max_per_doc: int = 40) -> nx.Graph:
    g = nx.Graph()
    for d in docs:
        ents = (entities or {}).get(d.doc_id) or extract_document(d)
        g.add_node(f"doc:{d.doc_id}", label=d.filename, kind="DOC")
        counts: dict[str, int] = defaultdict(int)
        # Latin and Arabic spellings of one party in this document share the Arabic spelling's node.
        alias: dict[str, str] = {}
        named = [e for e in ents if e.type in ("ORG", "PERSON") and e.type in types]
        for e in named:
            if e.value.isascii():
                twin = next((o for o in named if o.type == e.type and same_name_across_scripts(e.value, o.value)), None)
                if twin:
                    alias[_key(e, d.doc_id)] = _key(twin, d.doc_id)

        def key_of(e: Entity, alias=alias, did=d.doc_id) -> str:
            k = _key(e, did)
            return alias.get(k, k)

        for e in ents:
            if e.type in types:
                counts[key_of(e)] += 1
        keep = {k for k, _ in sorted(counts.items(), key=lambda x: -x[1])[:max_per_doc]}
        by_page: dict[int, set[str]] = defaultdict(set)
        for e in ents:
            key = key_of(e)
            if key not in keep:
                continue
            if key not in g:
                label = e.value if e.type not in ("ORG", "PERSON", "LOCATION") else " ".join(e.text.split())
                g.add_node(key, label=label, kind=e.type, mentions=0, docs=set(), aliases=set())
            if e.type in ("ORG", "PERSON") and " ".join(e.text.split()) != g.nodes[key]["label"]:
                g.nodes[key]["aliases"].add(" ".join(e.text.split()))
            g.nodes[key]["mentions"] += 1
            g.nodes[key]["docs"].add(d.filename)
            by_page[e.page].add(key)
            if g.has_edge(f"doc:{d.doc_id}", key):
                g[f"doc:{d.doc_id}"][key]["weight"] += 1
            else:
                g.add_edge(f"doc:{d.doc_id}", key, weight=1, pages={e.page}, relation="mentions")
            g[f"doc:{d.doc_id}"][key]["pages"].add(e.page)
        for page, keys in by_page.items():
            for a, b in combinations(sorted(keys), 2):
                if g.has_edge(a, b):
                    g[a][b]["weight"] += 1
                    g[a][b].setdefault("where", set()).add((d.filename, page))
                else:
                    g.add_edge(a, b, weight=1, where={(d.filename, page)}, relation="co_occurs")
        _party_edges(g, d)
    return g


def _party_edges(g: nx.Graph, d) -> None:
    """Confirmed relations: the parties a contract names ("between X (the Employer) and Y ..."), linked to
    the document as "party" with their role. Only for documents whose opening states the parties."""
    try:
        from .contracts import party_roles

        roles = party_roles(d)
    except Exception:  # noqa: BLE001 - a document that is not a contract has no parties
        return
    doc = f"doc:{d.doc_id}"
    for r in roles:
        rn = normalize_arabic(r["name"].lower())

        def match(label: str, rn=rn, name=r["name"]) -> bool:
            ln = normalize_arabic(label.lower())
            return rn in ln or ln.strip(" .") in rn or same_name_across_scripts(name, label)

        node = next((n for n in g.neighbors(doc) if g.nodes[n]["kind"] in ("ORG", "PERSON") and
                     match(g.nodes[n]["label"])), None)
        if node:
            g[doc][node]["relation"] = "party"
            g[doc][node]["role"] = r.get("role", "")


def edge_table(g: nx.Graph, lang: str = "en", limit: int = 300) -> list[dict]:
    """Every link with its relation type and where it comes from (document and pages). Links are
    either "document mentions entity" or "two entities appear on the same page"; no other relation
    type is inferred."""
    rows = []
    for a, b, data in g.edges(data=True):
        kind = data.get("relation", "co_occurs")
        rel = RELATIONS.get(kind, (kind, kind))[0 if lang == "ar" else 1]
        if data.get("relation") == "party" and data.get("role"):
            rel = f"{rel} — {data['role']}"
        if data.get("relation") in ("mentions", "party"):
            doc, ent = (a, b) if a.startswith("doc:") else (b, a)
            src = f"{g.nodes[doc]['label']} · p. {', '.join(map(str, sorted(data.get('pages', []))))}"
            left, right = g.nodes[doc]["label"], g.nodes[ent]["label"]
        else:
            src = "; ".join(f"{f} · p. {p}" for f, p in sorted(data.get("where", set()))[:6])
            left, right = g.nodes[a]["label"], g.nodes[b]["label"]
        rows.append({"from": left, "relation": rel, "to": right, "count": data.get("weight", 1), "source": src})
    return sorted(rows, key=lambda r: -r["count"])[:limit]


def shared_entities(g: nx.Graph) -> list[tuple[str, str, list[str]]]:
    out = [(g.nodes[n]["kind"], g.nodes[n]["label"], sorted(g.nodes[n]["docs"])) for n in g
           if g.nodes[n].get("kind") != "DOC" and len(g.nodes[n].get("docs", ())) > 1]
    return sorted(out, key=lambda x: (-len(x[2]), x[0], x[1]))


def neighbours(g: nx.Graph, node: str, top: int = 15) -> list[tuple[str, str, int]]:
    if node not in g:
        return []
    nb = sorted(g[node].items(), key=lambda x: -x[1].get("weight", 1))[:top]
    return [(g.nodes[n]["kind"], g.nodes[n]["label"], d.get("weight", 1)) for n, d in nb]


def _doc_links(g: nx.Graph, n: str) -> int:
    return sum(1 for m in g.neighbors(n) if g.nodes[m]["kind"] == "DOC")


def figure(g: nx.Graph, max_nodes: int = 80, seed: int = 7):
    """Plotly figure (spring layout). Larger nodes = more mentions."""
    import plotly.graph_objects as go

    nodes = sorted(g.nodes, key=lambda n: (g.nodes[n]["kind"] != "DOC", -g.degree(n)))[:max_nodes]
    sub = g.subgraph(nodes)
    pos = nx.spring_layout(sub, seed=seed, k=2.2 / max(1, len(nodes)) ** 0.5, iterations=80)
    ex, ey = [], []
    for a, b in sub.edges:
        ex += [pos[a][0], pos[b][0], None]
        ey += [pos[a][1], pos[b][1], None]
    traces = [go.Scatter(x=ex, y=ey, mode="lines", line={"width": 0.6, "color": "#B8B2A4"}, hoverinfo="skip",
                         showlegend=False)]
    for kind in dict.fromkeys(sub.nodes[n]["kind"] for n in sub):
        ns = [n for n in sub if sub.nodes[n]["kind"] == kind]
        traces.append(go.Scatter(
            x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns], mode="markers+text", name=kind,
            text=[str(sub.nodes[n]["label"])[:24] if kind == "DOC" or _doc_links(sub, n) >= 2 else "" for n in ns],
            textposition="top center", textfont={"size": 10},
            hovertext=[f"{sub.nodes[n]['label']} ({kind}) · {sub.degree(n)} links" for n in ns], hoverinfo="text",
            marker={"size": [22 if kind == "DOC" else 8 + 2 * min(8, sub.nodes[n].get("mentions", 1)) for n in ns],
                    "color": COLORS.get(kind, "#888"), "line": {"width": 1, "color": "#fff"}}))
    fig = go.Figure(traces)
    fig.update_layout(height=560, margin={"l": 0, "r": 0, "t": 10, "b": 0}, xaxis={"visible": False},
                      yaxis={"visible": False}, legend={"orientation": "h", "y": -0.05},
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig
