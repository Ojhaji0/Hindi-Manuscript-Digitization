"""
Family trees built from extracted records.

The NLP pipeline stores each person's tie to the family as Hindi text in the
``relation`` field. For example, "पिता (हरि सिंह का/की)" means "father of हरि सिंह",
"हरि सिंह की पत्नी" means "wife of हरि सिंह" and "स्वयं" marks the main person of an
entry. This module reads those ties back into a graph:

* people, one per distinct name in the records given (so a man named in two
  entries of the same page is one person);
* links: ``parent`` (parent to child), ``spouse``, ``sibling`` and ``relative``
  (any other tie, such as a grandfather two generations up or a maternal uncle).

It also infers the links the ledger implies but never writes down. If a page
gives both a man's father and his grandfather, the grandfather is the father's
father. Brothers share their parents.

``FamilyTree`` renders as Graphviz DOT (the web app draws it), as JSON (the API)
or as an indented text tree (the CLI).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Set, Tuple, Union

from .models import PersonRecord

MALE = "पुरुष"
FEMALE = "स्त्री"

# Relation word -> (kind, generations the person sits below the anchor).
# "पिता (X का)" is X's father, one generation above X, hence -1.
KINSHIP: Dict[str, Tuple[str, int]] = {
    "पिता": ("parent", -1),
    "माता": ("parent", -1),
    "दादा": ("ancestor", -2),
    "परदादा": ("ancestor", -3),
    "बेटा": ("child", 1),
    "लड़का": ("child", 1),
    "बेटी": ("child", 1),
    "लड़की": ("child", 1),
    "पोता": ("descendant", 2),
    "नाती": ("descendant", 2),
    "भाई": ("sibling", 0),
    "पत्नी": ("spouse", 0),
    "पति": ("spouse", 0),
    "पतोह": ("relative", 1),
    "पतोहू": ("relative", 1),
    "भतीजा": ("relative", 1),
    "मामा": ("relative", -1),
}

# Relations that tie a person to no one in particular.
_UNANCHORED = ("स्वयं", "अभिभावक", "उल्लेखित")

# "पिता (हरि सिंह का/की)", "भाई (राम का)"
_WORD_OF_ANCHOR = re.compile(r"^(?P<word>\S+)\s*\((?P<anchor>.+?)\s+(?:का|की|के)(?:/की)?\)$")
# "हरि सिंह की पत्नी", "मोहन सिंह का बेटा", "सीता देवी के पति"
_ANCHORS_WORD = re.compile(r"^(?P<anchor>.+?)\s+(?:का|की|के)\s+(?P<word>\S+)$")

# How each link kind is drawn in DOT.
_DOT_EDGE_STYLE = {
    "parent": "",
    "spouse": 'dir=none, penwidth=2, color="#b5651d"',
    "sibling": 'dir=none, style=dashed, color="#777777"',
    "relative": 'style=dotted, color="#777777", fontcolor="#555555", fontsize=10',
}
_DOT_NODE_COLOR = {MALE: "#dbe8f7", FEMALE: "#f9dde6"}

RecordLike = Union[PersonRecord, Mapping[str, Any]]


def parse_relation(relation: str) -> Optional[Tuple[str, str]]:
    """
    ``(word, anchor)`` for a relation that names another person, else ``None``.

    The person is ``word`` of ``anchor``: "पिता (हरि सिंह का/की)" gives
    ``("पिता", "हरि सिंह")``. Unknown relation words are kept; ``build_tree``
    draws them as plain relatives.
    """
    text = " ".join((relation or "").split())
    if not text or text.startswith(_UNANCHORED):
        return None
    match = _WORD_OF_ANCHOR.match(text) or _ANCHORS_WORD.match(text)
    if not match:
        return None
    return match.group("word"), normalize_name(match.group("anchor"))


def normalize_name(name: str) -> str:
    return " ".join((name or "").split())


@dataclass
class TreePerson:
    id: str
    name: str
    gender: str = ""
    generation: int = 0
    person_ids: List[int] = field(default_factory=list)


@dataclass
class TreeLink:
    """``source`` is the parent for ``parent`` links and the elder for ``relative`` ones."""

    source: str
    target: str
    kind: str
    label: str = ""


@dataclass
class FamilyTree:
    people: List[TreePerson] = field(default_factory=list)
    links: List[TreeLink] = field(default_factory=list)

    @property
    def generations(self) -> int:
        return max((p.generation for p in self.people), default=-1) + 1

    def person(self, person_id: str) -> TreePerson:
        return next(p for p in self.people if p.id == person_id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "people": [asdict(p) for p in self.people],
            "links": [asdict(link) for link in self.links],
            "generations": self.generations,
        }

    def to_dot(self) -> str:
        """Graphviz DOT, eldest generation at the top."""
        lines = [
            "digraph family {",
            "  rankdir=TB; nodesep=0.4; ranksep=0.6;",
            '  node [shape=box, style="rounded,filled", fillcolor="#eeeeee", '
            'color="#888888", fontsize=12];',
            '  edge [color="#555555", arrowsize=0.7];',
        ]
        for p in self.people:
            fill = _DOT_NODE_COLOR.get(p.gender)
            attrs = f'label="{_dot_escape(p.name)}"' + (f', fillcolor="{fill}"' if fill else "")
            lines.append(f"  {p.id} [{attrs}];")
        by_generation: Dict[int, List[str]] = defaultdict(list)
        for p in self.people:
            by_generation[p.generation].append(p.id)
        for ids in by_generation.values():
            if len(ids) > 1:
                lines.append(f"  {{ rank=same; {'; '.join(ids)}; }}")
        for link in self.links:
            attrs = _DOT_EDGE_STYLE[link.kind]
            if link.label:
                label = f'label="{_dot_escape(link.label)}"'
                attrs = f"{attrs}, {label}" if attrs else label
            lines.append(
                f"  {link.source} -> {link.target}" + (f" [{attrs}]" if attrs else "") + ";"
            )
        lines.append("}")
        return "\n".join(lines)

    def to_text(self) -> str:
        """
        An indented tree: each parent with their spouse, then their children.

        Brothers with no known parent are listed beside each other, and ties the
        tree cannot place (a grandfather whose son is unknown, a maternal uncle)
        follow at the end.
        """
        names = {p.id: p.name for p in self.people}
        children: Dict[str, List[str]] = defaultdict(list)
        parents: Dict[str, List[str]] = defaultdict(list)
        spouses: Dict[str, List[str]] = defaultdict(list)
        siblings: Dict[str, List[str]] = defaultdict(list)
        for link in self.links:
            if link.kind == "parent":
                children[link.source].append(link.target)
                parents[link.target].append(link.source)
            elif link.kind == "spouse":
                spouses[link.source].append(link.target)
                spouses[link.target].append(link.source)
            elif link.kind == "sibling":
                siblings[link.source].append(link.target)
                siblings[link.target].append(link.source)

        lines: List[str] = []
        shown: Set[str] = set()

        def render(pid: str, prefix: str, connector: str) -> None:
            shown.add(pid)
            partners = [s for s in spouses[pid] if s not in shown]
            shown.update(partners)
            label = " ⚭ ".join([names[pid], *(names[s] for s in partners)])
            brothers = [b for b in siblings[pid] if b not in shown]
            shown.update(brothers)
            if brothers:
                label += f"  (भाई: {', '.join(names[b] for b in brothers)})"
            lines.append(prefix + connector + label)
            kids = _unique(c for member in (pid, *partners) for c in children[member])
            kids = [c for c in kids if c not in shown]
            child_prefix = prefix + ("    " if connector in ("", "└── ") else "│   ")
            for i, kid in enumerate(kids):
                render(kid, child_prefix if connector else prefix, _branch(i, len(kids)))

        order = sorted(self.people, key=lambda p: p.generation)
        for p in order:
            if p.id in shown or parents[p.id]:
                continue
            # A wife whose husband has parents is drawn under his parents.
            if any(parents[s] for s in spouses[p.id]):
                continue
            render(p.id, "", "")
        for p in order:  # anyone left, e.g. both spouses descended from someone
            if p.id not in shown:
                render(p.id, "", "")

        others = [link for link in self.links if link.kind == "relative"]
        if others:
            lines.append("")
            for link in others:
                lines.append(f"{names[link.source]} — {link.label} — {names[link.target]}")
        return "\n".join(lines)


def _branch(index: int, count: int) -> str:
    return "└── " if index == count - 1 else "├── "


def _unique(items: Iterable[str]) -> List[str]:
    return list(dict.fromkeys(items))


def _dot_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _field(record: RecordLike, name: str) -> Any:
    if isinstance(record, PersonRecord):
        return getattr(record, name, None)
    return record.get(name)


def _full_name(record: RecordLike) -> str:
    return normalize_name(f"{_field(record, 'given_name') or ''} {_field(record, 'surname') or ''}")


def build_tree(records: Iterable[RecordLike]) -> FamilyTree:
    """
    The family tree implied by ``records``.

    ``records`` are ``PersonRecord`` objects or search rows (dicts with
    ``given_name``, ``surname``, ``gender``, ``relation`` and, optionally,
    ``person_id``). People are matched by exact name after whitespace clean-up,
    so pass the records of one page or one family, not a whole database.
    """
    people: Dict[str, TreePerson] = {}

    def node(name: str) -> TreePerson:
        if name not in people:
            people[name] = TreePerson(id=f"p{len(people)}", name=name)
        return people[name]

    raw_ties: List[Tuple[str, str, str]] = []  # (person, word, anchor as written)
    by_given_name: Dict[str, Set[str]] = defaultdict(set)
    for record in records:
        name = _full_name(record)
        relation = _field(record, "relation") or ""
        if not name or relation.startswith("उल्लेखित"):
            continue
        person = node(name)
        by_given_name[normalize_name(_field(record, "given_name") or "")].add(name)
        gender = _field(record, "gender") or ""
        if gender and not person.gender:
            person.gender = gender
        person_id = _field(record, "person_id")
        if person_id is not None and person_id not in person.person_ids:
            person.person_ids.append(person_id)
        tie = parse_relation(relation)
        if tie:
            raw_ties.append((name, tie[0], tie[1]))

    # An anchor is written as a full name ("हरि सिंह"); if no record has that full
    # name but exactly one has it as the given name, that record is the anchor.
    ties: List[Tuple[str, str, str]] = []  # (person, word, anchor), all full names
    for name, word, anchor in raw_ties:
        if anchor not in people and len(by_given_name.get(anchor, ())) == 1:
            anchor = next(iter(by_given_name[anchor]))
        if anchor != name:
            node(anchor)
            ties.append((name, word, anchor))

    # Normalize every tie to (elder, younger, generations apart) or a same-generation pair.
    descent: Dict[Tuple[str, str], int] = {}
    # Same-generation pairs in the order the page gives them, each pair once.
    spouse_pairs: Dict[FrozenSet[str], Tuple[str, str]] = {}
    sibling_pairs: Dict[FrozenSet[str], Tuple[str, str]] = {}
    relatives: List[Tuple[str, str, str, int]] = []
    for name, word, anchor in ties:
        kind, offset = KINSHIP.get(word, ("relative", 0))
        if kind in ("parent", "ancestor"):
            descent.setdefault((name, anchor), -offset)
        elif kind in ("child", "descendant"):
            descent.setdefault((anchor, name), offset)
        elif kind == "spouse":
            spouse_pairs.setdefault(frozenset((name, anchor)), (anchor, name))
        elif kind == "sibling":
            sibling_pairs.setdefault(frozenset((name, anchor)), (anchor, name))
        else:
            relatives.append((name, anchor, word, offset))

    _resolve_descent(descent, people)
    if _share_parents(descent, sibling_pairs.values()):
        _resolve_descent(descent, people)
    parent_of = _parents(descent)

    links: List[TreeLink] = []
    for (elder, younger), gap in descent.items():
        if gap == 1:
            links.append(TreeLink(people[elder].id, people[younger].id, "parent"))
        else:
            label = {2: "दादा", 3: "परदादा"}.get(gap, f"{gap} पीढ़ी")
            links.append(TreeLink(people[elder].id, people[younger].id, "relative", label))
    for a, b in spouse_pairs.values():
        links.append(TreeLink(people[a].id, people[b].id, "spouse"))
    for a, b in sibling_pairs.values():
        if not (parent_of.get(a) or parent_of.get(b)):
            links.append(TreeLink(people[a].id, people[b].id, "sibling"))
    for name, anchor, word, offset in relatives:
        elder, younger = (anchor, name) if offset > 0 else (name, anchor)
        links.append(TreeLink(people[elder].id, people[younger].id, "relative", word))

    tree = FamilyTree(people=list(people.values()), links=links)
    _assign_generations(tree)
    return tree


def _parents(descent: Dict[Tuple[str, str], int]) -> Dict[str, Set[str]]:
    parent_of: Dict[str, Set[str]] = defaultdict(set)
    for (elder, younger), gap in descent.items():
        if gap == 1:
            parent_of[younger].add(elder)
    return parent_of


def _resolve_descent(descent: Dict[Tuple[str, str], int], people: Dict[str, TreePerson]) -> None:
    """Turn "grandfather of X" into "father of X's father" where the father is known."""
    changed = True
    while changed:
        changed = False
        parent_of = _parents(descent)
        for (elder, younger), gap in list(descent.items()):
            if gap < 2:
                continue
            # Only a father carries the line: a grandfather is the father's father.
            fathers = [p for p in parent_of[younger] if people[p].gender != FEMALE]
            if len(fathers) == 1 and fathers[0] != elder:
                del descent[(elder, younger)]
                descent.setdefault((elder, fathers[0]), gap - 1)
                changed = True
                break


def _share_parents(
    descent: Dict[Tuple[str, str], int], sibling_pairs: Iterable[Tuple[str, str]]
) -> bool:
    """Give every brother the parents known for any of them. True if a link was added."""
    parent_of = _parents(descent)
    added = False
    group: Dict[str, str] = {}

    def find(x: str) -> str:
        while group.get(x, x) != x:
            x = group[x]
        return x

    pairs = list(sibling_pairs)
    for a, b in pairs:
        group[find(a)] = find(b)
    members: Dict[str, List[str]] = defaultdict(list)
    for name in _unique(n for pair in pairs for n in pair):
        members[find(name)].append(name)
    for names in members.values():
        shared = set().union(*(parent_of[n] for n in names))
        for n in names:
            for parent in sorted(shared - parent_of[n]):
                descent[(parent, n)] = 1
                added = True
    return added


def _assign_generations(tree: FamilyTree) -> None:
    """Number generations from 0 (eldest) within each connected group."""
    steps: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for link in tree.links:
        if link.kind == "parent":
            gap = 1
        elif link.kind == "relative":
            gap = _relative_gap(link.label)
        else:
            gap = 0
        steps[link.source].append((link.target, gap))
        steps[link.target].append((link.source, -gap))

    generation: Dict[str, int] = {}
    for start in tree.people:
        if start.id in generation:
            continue
        component = {start.id: 0}
        queue = [start.id]
        while queue:
            current = queue.pop(0)
            for neighbour, gap in steps[current]:
                if neighbour not in component:
                    component[neighbour] = component[current] + gap
                    queue.append(neighbour)
        lowest = min(component.values())
        for pid, value in component.items():
            generation[pid] = value - lowest
    for person in tree.people:
        person.generation = generation[person.id]


def _relative_gap(label: str) -> int:
    """Generations between the two ends of a ``relative`` link, elder first."""
    for word, (_, offset) in KINSHIP.items():
        if word == label:
            return abs(offset)
    match = re.match(r"^(\d+) पीढ़ी$", label)
    if match:
        return int(match.group(1))
    return {"दादा": 2, "परदादा": 3}.get(label, 0)


# ---------------------------------------------------------------------------
# From the database
# ---------------------------------------------------------------------------


def tree_for_document(
    document_id: int, family_id: Optional[str] = None, db_path: Optional[str] = None
) -> Optional[FamilyTree]:
    """
    The tree of one stored page, or of one family on it; ``None`` if there are no records.

    A page is the natural unit: one man is often named in two entries (as a
    husband in one, as a son in the next) and the page joins them.
    """
    from .search import PersonFilters, find_persons

    filters = PersonFilters(document_id=document_id, family_id=family_id or None)
    rows, _ = find_persons(filters, limit=100_000, db_path=db_path)
    return build_tree(rows) if rows else None


def tree_for_family(family_id: str, db_path: Optional[str] = None) -> Optional[FamilyTree]:
    """The tree of one stored family id (such as ``D12-F003``), or ``None``."""
    from .search import search_by_family

    rows, _ = search_by_family(family_id, db_path)
    return build_tree(rows) if rows else None
