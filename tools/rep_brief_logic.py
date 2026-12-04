"""Pure rules for the VoiceAI brief: names, tiles, priorities and wording for Client's ROI field reps.

Everything here is deterministic and free of I/O so it can be unit-tested. tools/build_client_extract.py gathers the
facts (the KPI pipeline's October store states and rep packs, field system visits, orders and survey answers, Wholesalerb
EPOS, the distribution dashboard, the Convenience journey plan and the outcomes reps logged at earlier visits); this module
only turns those facts into tiles and lines.

Severity: 2 is a problem (red marker), 1 is information, 0 is good news.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Iterable, Mapping

# Default tile order. On each store the tiles with a red flag move up (tile_order); "Before" always leads. The call sheet
# ("Call") is second (step 2 design, 7 Nov 2026).
SECTIONS = ("Before", "Call", "Priorities", "LastVisit", "KPIs", "Talk", "Tills", "CoreRange", "Sales", "Gaps")
SECTION_ORDER = {name: number for number, name in enumerate(SECTIONS, start=1)}
TILE_TITLES = {"Before": "Before you go in", "Call": "Call sheet", "Priorities": "Priorities", "LastVisit": "Last visit",
               "KPIs": "KPIs at this store", "Talk": "Talking points", "Tills": "Product A at the tills",
               "CoreRange": "Core range", "Sales": "Till sales", "Gaps": "Distribution gaps"}
SEVERITY_OK, SEVERITY_INFO, SEVERITY_PROBLEM = 0, 1, 2
# The KPI report's six core range lines, in its order (client_kpi_pipeline config.PRODUCTS).
CORE_LINES = ("Product A 500mg", "Product A ProductD", "Product A Extra", "Product B", "Product C", "Toothbrush")
# The scored core range KPIs: Product A counts if any of the three Product A lines is in (the "combined" rule).
product_a_LINES = ("Product A 500mg", "Product A ProductD", "Product A Extra")
SCORED_CORE = ("Product A (combined)", "Product B", "Product C", "Toothbrush")
# Fascias each KPI covers (the KPI report and the October league table).
TILL_FASCIAS = frozenset({"Bannerc", "Bannerd", "BANNERB", "Generics", "Banneri"})
CORE_FASCIAS = frozenset({"Bannerd", "BANNERB", "Generics"})
SALES_FASCIAS = frozenset({"Bannerc", "Bannerd"})
FASCIA_NAMES = {
    "BANNERC": "Bannerc", "BANNERG": "Bannerg", "Bannerq": "Bannerq", "BANNERD": "Bannerd", "BANNERJ": "Bannerj",
    "BANNERM": "Bannerm", "BANNERK": "Bannerk", "BANNERH": "Bannerh", "BANNERF": "Bannerf", "BANNERL": "Bannerl",
    "BANNERI": "Banneri", "BANNERI STORES": "Banneri", "BANNERN": "Bannern", "BANNERO": "Bannero", "BANNERD (W.I.T)": "Bannerd (W.I.T)",
}
VISIT_STALE_DAYS = 42    # no completed visit for six weeks is flagged
SALES_DROP = -0.10       # till sales down 10% or more on last year is flagged
NOTE_MAX = 160
NOTE_VISITS = 3          # a note is shown only if it was left at one of the store's last three completed visits
QUIET_NOTES = frozenset({"na", "n/a", "none", "no", "nothing", "-", ".", "ok", "n a"})
GAP_LINES_SHOWN = 10
# Distribution dashboard actions, in the order a rep should take them (Action.csv "Action Order").
ACTIONS = ("Quick fix", "Get it back", "New listing")
# Lines a rep can log an outcome against: the asks in these tiles. Rules in INFO_RULES are facts to read, not asks (the
# call sheet's order, contact and display lines too: field system stays the record for orders).
# A line's rule is its kind, plus its item where a kind can appear more than once at a store or names a product
# ("gap:Banneri MSL/60000000206623", "core:Product B"), so a line's rule stays the same from week to week while its
# figures change (set in the step 2 build, 8 Nov 2026). Rules are compared by their kind, the part before ":"
# (base_rule); single-instance rules such as "tills" have no item. An outcome is about an item, not the tile it was
# logged from: outcomes are matched by store and item_of(rule) (the same gap, or Product A at the tills, can be logged
# from Before, Priorities or Gaps), never by section.
OUTCOME_SECTIONS = ("Before", "Call", "Priorities", "Gaps")
INFO_RULES = frozenset({"crm", "note", "visit", "sales", "gap-more", "order", "order-due", "contact", "displays"})
OUTCOME_CHOICES = ("Fixed", "Agreed", "Refused", "Wholesaler out of stock", "Not now")
LOOKS_WRONG = "Looks wrong"   # the outcome a "This looks wrong" report is logged with (any tile)
# The call sheet (step 2 design, 7 Nov 2026): what to check on this call, from outcomes logged at earlier visits and from
# field system (orders and survey answers since HISTORY_FROM). Survey questions are matched by their exact text.
CONTACT_QUESTIONS = {"Store Contact Name": "store contact", "Decision makers name": "decision maker"}
SUPPORT_QUESTION = "Does this store need Tactical Support to implement the New Oral Care Planograms?"
POG_QUESTIONS = (("Oral Care", "pog-oralcare", "Is the Oral Care fixture POG compliant on exit from store ?"),
                 ("Pain", "pog-pain", "Is the Pain fixture POG compliant on exit from store ?"),
                 ("Vitamins", "pog-vitamins", "Is the Vitamins fixture POG compliant on exit from store ?"))
DISPLAY_QUESTIONS = (("Oral Care", "Are there any off fixture Oral Care displays in store ?"),
                     ("Pain", "Are there any off-fixture Pain displays in store ?"),
                     ("Vitamins", "Are there any off-fixture Vitamin displays in store ?"))
CALL_QUESTIONS = (*CONTACT_QUESTIONS, SUPPORT_QUESTION, *(question for _, _, question in POG_QUESTIONS),
                  *(question for _, question in DISPLAY_QUESTIONS))
# The outcomes a call sheet brings back from earlier visits, and the rule each is shown under.
CARRIED_RULES = {"Agreed": "agreed", "Refused": "refused", "Wholesaler out of stock": "oos"}
ORDER_HISTORY_MIN = 3    # distinct order dates needed before a store's usual gap between orders is worked out
CALL_CAPTION = "From earlier visits and field system"
# The order "Before you go in" picks from (by kind): what to fix in the store first (Product A at the tills, core range, the
# biggest distribution gap, a sales drop), then visit context and the last note, which are facts to read, not problems.
NEEDLE_RANK = ("crm", "tills-lost", "tills", "core-lost", "core", "gap", "sales", "visit", "note")
# A planned call to a store with no field system record (the journey plan's "Unknown" stores): nothing on file.
NO_CRM = ("No data", "Not set up in field system yet", SEVERITY_INFO)
CALL_NOTHING = ("Nothing on file", "No earlier outcomes, orders or survey answers here", SEVERITY_INFO)


def base_rule(rule: str) -> str:
    """A rule's kind: the part before ":" ("gap:Banneri MSL/60000000206623" -> "gap"; "tills" -> "tills")."""
    return str(rule or "").split(":", 1)[0]


def item_rule(kind: str, *items: str) -> str:
    """A rule naming its item, or its items joined by "+" for a line naming several ("core:Product B+Product C")."""
    return f"{kind}:{'+'.join(items)}"


def item_of(rule: str) -> str:
    """The item a line's rule is about, whichever tile shows it (step 2 build, 8 Nov 2026): Before's "tills-lost" is
    the "tills" item Priorities asks to fix, and "core-lost:<x>" is "core:<x>"; any other rule is its own item. Known
    limit: a Before line naming several core lines ("core:Product B+Product C") stays an item of its own, apart from
    each line's own item in Priorities ("core:Product B")."""
    rule = str(rule or "")
    if rule == "tills-lost":
        return "tills"
    if rule.startswith("core-lost:"):
        return "core:" + rule[len("core-lost:"):]
    return rule


def gap_rule(gap: GapItem, kind: str = "gap") -> str:
    """A distribution gap's rule: the distribution dashboard's own item key (range and product code, "|" written as "/"), as
    a product's name repeats across Banneri ranges; the name when there's no key."""
    return item_rule(kind, (gap.key or gap.item).replace("|", "/"))


def can_log_outcome(section: str, rule: str) -> bool:
    return section in OUTCOME_SECTIONS and base_rule(rule) not in INFO_RULES


# ---- facts -----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class VisitRecord:
    ref: str
    on: date
    status: str                     # Complete | Incomplete | Not Made
    owner: str
    minutes: float | None = None
    note: str = ""
    ordered: bool | None = None     # "Did you complete an order?"


@dataclass(frozen=True)
class OrderRecord:
    visit_ref: str
    on: date
    value: float
    items: int = 0
    supplier: str = ""


@dataclass
class VisitHistory:
    as_of: date
    visits: tuple[VisitRecord, ...] = ()
    orders: tuple[OrderRecord, ...] = ()


@dataclass(frozen=True)
class SurveyAnswer:
    """One field system survey answer at the store. on: the visit's date (else the day the answer was entered); text: a
    typed answer; choice: a drop-down answer ("Yes", "No"; blank when the question was left unanswered). created and ref
    (when the answer was entered, its Id) order answers given on the same day."""
    question: str
    on: date
    text: str = ""
    choice: str = ""
    created: str = ""
    ref: str = ""


@dataclass(frozen=True)
class OutcomeRecord:
    """One outcome a rep logged against a brief line (data/OutcomeLog.csv): when ("2026-11-03 10:04:00", Irish time), the
    line as it read then (its section, rule and text), the outcome and, for Agreed, the date it was agreed for."""
    logged_at: str
    section: str
    rule: str
    text: str
    outcome: str
    agreed_by: date | None = None

    @property
    def on(self) -> date:
        return date.fromisoformat(self.logged_at[:10])


@dataclass(frozen=True)
class CallFacts:
    """What the call sheet reads besides the store's orders: the build day (the brief's first day), the store's survey
    answers since HISTORY_FROM, and the outcomes reps logged there (reps' own rows only)."""
    as_of: date
    answers: tuple[SurveyAnswer, ...] = ()
    outcomes: tuple[OutcomeRecord, ...] = ()


@dataclass(frozen=True)
class Tills:
    measured: bool
    now: bool | None = None         # Product A at the tills at the store's latest reading this month
    before: bool | None = None      # at the end of last month
    checked: date | None = None     # when this month's reading was taken
    lost: bool = False              # on the rep's "Lost Stores" list
    tills: int | None = None        # Banneri: tills in store
    with_product_a: int | None = None  # Banneri: tills with Product A


@dataclass(frozen=True)
class CoreRange:
    measured: bool
    source: str = ""                # "shelf" (latest store check) | "epos" (Bannerd: product till sales)
    now: tuple[tuple[str, bool | None], ...] = ()     # line -> in / out / None (not checked)
    before: tuple[tuple[str, bool | None], ...] = ()  # the same at the end of last month
    month: str = ""                 # the month the EPOS reading is for
    note: str = ""                  # why it isn't measured, when it isn't

    def state(self, line: str, previous: bool = False) -> bool | None:
        return dict(self.before if previous else self.now).get(line)


@dataclass(frozen=True)
class Sales:
    measured: bool
    month: str = ""                 # "October"
    year: int = 0
    sales: float | None = None
    sply: float | None = None
    rank: int | None = None         # by € growth among the rep's stores in the fascia (1 = best)
    of: int | None = None
    ranked_for: str = ""            # whose stores the rank is among (the EPOS export's rep), when not the store's rep

    @property
    def growth(self) -> float | None:
        if self.sales is None or not self.sply:
            return None
        return self.sales / self.sply - 1


@dataclass(frozen=True)
class GapItem:
    item: str
    opportunity: float              # € a month
    action: str                     # Quick fix | Get it back | New listing
    peer: float | None = None       # peer-group median € a month, when that's the basis
    range_name: str = ""
    key: str = ""                   # the distribution dashboard's ItemKey ("Banneri MSL|60000000206623"): range and product


@dataclass(frozen=True)
class Distribution:
    matched: bool
    month: str = ""                 # "September 2026"
    expected: int = 0
    held: int = 0
    gaps: tuple[GapItem, ...] = ()


@dataclass(frozen=True)
class KpiFigure:
    value: float | None
    target: float | None
    hit: bool | None = None


@dataclass
class RepContext:
    """The rep's own figures for the store's fascia, as scored in the published league table (October)."""
    month: str = ""
    till: KpiFigure | None = None
    till_yes: int | None = None
    till_known: int | None = None
    core: dict[str, KpiFigure] = field(default_factory=dict)     # SCORED_CORE name -> figure
    sales: KpiFigure | None = None
    named: str = ""                 # whose figures, when the store's KPI rep can open it too; "" reads as "your"


def your(rep: RepContext, capital: bool = False) -> str:
    """"your" when only the store's rep can open it; the rep's name when the KPI report's rep can open it too, so the
    line is true for both readers."""
    if rep.named:
        return f"{rep.named}'s"
    return "Your" if capital else "your"


def you(rep: RepContext) -> str:
    return rep.named or "you"


@dataclass
class StoreFacts:
    key: str
    name: str
    badge: str
    fascia: str                     # Bannerc | Bannerd | BANNERB | Generics | Banneri
    sm: str
    county: str
    tills: Tills
    core: CoreRange
    sales: Sales
    dist: Distribution
    rep: RepContext
    history: VisitHistory | None = None
    next_visit: date | None = None
    visits: int = 0                 # calls planned in the window
    in_crm: bool = True             # False: a planned call to a store not set up in field system
    call: CallFacts | None = None   # survey answers and earlier outcomes, for the call sheet


# ---- small helpers ---------------------------------------------------------------------------------------------------
def display_name(raw_name: str) -> str:
    """field system' upper-case name in its usual casing: "BANNERC GLENVALE ST AIDANS" -> "Bannerc Glenvale St
    Aidans", "BANNERJ ASHGROVE DUBLIN" -> "Bannerj Ashgrove Dublin". "[INACTIVE]" tags and extra spaces are dropped."""
    text = " ".join(re.sub(r"\[[^\]]*\]", " ", str(raw_name or "")).split())
    words = []
    for token in text.split(" "):
        upper = token.upper()
        if upper in FASCIA_NAMES and not words:
            words.append(FASCIA_NAMES[upper])
        elif re.fullmatch(r"[A-Z]{1,2}\d+[A-Z0-9]*", upper) or upper in {"Bannerq", "II", "III", "IV", "W.I.T", "(W.I.T)"}:
            words.append(upper)
        elif upper.startswith("MC") and len(upper) > 2:
            words.append("Mc" + upper[2:].capitalize())
        elif upper.startswith("O'") and len(upper) > 2:
            words.append("O'" + upper[2:].capitalize())
        else:
            words.append("-".join(re.sub(r"[a-z]", lambda m: m.group().upper(), part, count=1)
                                  for part in token.lower().split("-")))
    return " ".join(words)


def store_key(sto_ref: str) -> str:
    """field system' STO0000000450 -> STO450: short enough to read in a reply, unique, and what a chip sends."""
    digits = re.sub(r"\D", "", str(sto_ref or ""))
    if not str(sto_ref or "").upper().startswith("STO") or not digits:
        raise ValueError(f"Not a field system store reference: {sto_ref!r}")
    return f"STO{int(digits)}"


def day_label(value: date) -> str:
    return f"{value:%a} {value.day} {value:%b}"


def plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def pct(value: float, places: int = 1) -> str:
    return f"{100 * value:.{places}f}%"


def signed_pct(value: float, places: int = 1) -> str:
    return f"{'+' if value >= 0 else '−'}{abs(100 * value):.{places}f}%"


def euros(value: float, places: int = 0) -> str:
    return f"€{value:,.{places}f}"


def ago(on: date, as_of: date) -> str:
    days = (as_of - on).days
    if days <= 0:
        return "today"
    if days == 1:
        return "yesterday"
    return f"{days} days ago" if days < 14 else f"{days // 7} weeks ago"


def first_name(name: str) -> str:
    return str(name or "").split(" ")[0]


def clean_note(text: str) -> str:
    """A visit note as typed, on one line; placeholders such as "Na" count as no note."""
    note = " ".join(str(text or "").split())
    if note.lower().strip(" .!?") in QUIET_NOTES or not note.strip(" .!?-"):
        return ""
    return note if len(note) <= NOTE_MAX else note[:NOTE_MAX - 1].rstrip() + "…"


def name_list(names: Iterable[str]) -> str:
    items = list(names)
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def ordinal(number: int) -> str:
    suffix = "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def previous_month(month: str) -> str:
    """"October 2026" -> "September"."""
    first = date(int(month.split()[-1]), _MONTHS.index(month.split()[0]) + 1, 1)
    return f"{(first - timedelta(days=1)):%B}"


_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")


# ---- the store's state -----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LastVisit:
    last: VisitRecord | None
    since: tuple[VisitRecord, ...]
    order: OrderRecord | None       # the order placed at the last completed visit
    last_order: OrderRecord | None  # the latest order at the store
    note: VisitRecord | None


def last_visit(history: VisitHistory) -> LastVisit:
    """What field system holds for the store up to the brief date. Every pick is the latest by date (then visit
    reference), so the same history always gives the same answer."""
    as_of = history.as_of
    visits = sorted((v for v in history.visits if v.on <= as_of), key=lambda v: (v.on, v.ref))
    complete = [v for v in visits if v.status == "Complete"]
    last = complete[-1] if complete else None
    since = tuple(v for v in visits if v.status != "Complete" and v.on < as_of
                  and (last is None or (v.on, v.ref) > (last.on, last.ref)))
    orders = sorted((o for o in history.orders if o.on <= as_of), key=lambda o: (o.on, o.visit_ref))
    order = next((o for o in reversed(orders) if last is not None and o.visit_ref == last.ref), None)
    last_order = orders[-1] if orders else None
    note = next((v for v in reversed(complete[-NOTE_VISITS:]) if clean_note(v.note)), None)
    return LastVisit(last, since, order, last_order, note)


def is_stale(store: StoreFacts, visit: LastVisit) -> bool:
    if store.history is None:
        return False
    return visit.last is None or (store.history.as_of - visit.last.on).days > VISIT_STALE_DAYS


def core_out(store: StoreFacts) -> list[str]:
    """Core range lines out at this store (KPI report order); empty where core range isn't measured."""
    if not store.core.measured:
        return []
    return [line for line in CORE_LINES if store.core.state(line) is False]


def core_lost(store: StoreFacts) -> list[str]:
    """Lines out now that were in at the end of last month (shelf checks only)."""
    if not store.core.measured or store.core.source != "shelf":
        return []
    return [line for line in core_out(store) if store.core.state(line, previous=True) is True]


def core_in(store: StoreFacts) -> list[str]:
    return [line for line in CORE_LINES if store.core.measured and store.core.state(line) is True]


def scored_core_out(store: StoreFacts) -> list[str]:
    """The scored KPI lines out here: Product A (combined) counts as out only when all three Product A lines are."""
    if not store.core.measured:
        return []
    out = []
    product_a = [store.core.state(line) for line in product_a_LINES]
    if any(state is not None for state in product_a) and not any(state is True for state in product_a):
        out.append("Product A (combined)")
    out += [line for line in SCORED_CORE[1:] if store.core.state(line) is False]
    return out


def tills_missing(store: StoreFacts) -> bool:
    t = store.tills
    if not t.measured:
        return False
    if store.fascia == "Banneri" and t.tills:
        return (t.with_product_a or 0) < t.tills
    return t.now is False


def kpi_gaps(store: StoreFacts) -> list[str]:
    """The store's KPI gaps, for "stores with gaps" and the route: Product A at the tills, then each core line out."""
    gaps = ["Product A not at the tills"] if tills_missing(store) else []
    return gaps + core_out(store)


def gap_note(store: StoreFacts) -> str:
    parts = []
    if tills_missing(store):
        parts.append("Product A not at the tills")
    out = core_out(store)
    if out:
        parts.append(f"{name_list(out)} out")
    return " · ".join(parts)


def sorted_gaps(store: StoreFacts) -> list[GapItem]:
    """Distribution gaps in the order to act on them: Quick fix, Get it back, New listing; then the most € first (then the
    name and the Suite's key, so the same items come in the same order whatever order they were read in)."""
    order = {action: number for number, action in enumerate(ACTIONS)}
    return sorted(store.dist.gaps, key=lambda g: (order.get(g.action, len(ACTIONS)), -g.opportunity, g.item, g.key))


# ---- tiles -----------------------------------------------------------------------------------------------------------
def tills_tile(store: StoreFacts) -> tuple[str, str, int]:
    t = store.tills
    month = store.rep.month.split()[0] if store.rep.month else "this month"
    if not t.measured:
        return "Not measured", f"Product A at the tills isn't a KPI for {store.fascia} stores", SEVERITY_INFO
    if store.fascia == "Banneri" and t.tills:
        have = t.with_product_a or 0
        severity = SEVERITY_PROBLEM if have < t.tills else SEVERITY_OK
        return f"{have} of {t.tills} tills", "Tills with Product A at the latest check", severity
    if t.now is None:
        return "Not checked", f"No Product A-at-the-tills answer for {month}", SEVERITY_INFO
    when = f"Checked {day_label(t.checked)}" if t.checked else f"Latest reading, {month}"
    if t.now:
        return "At the tills", when, SEVERITY_OK
    if t.lost:
        return ("Lost", f"At the tills at the end of {previous_month(store.rep.month)}; none at the "
                        f"{day_label(t.checked) if t.checked else 'latest'} visit", SEVERITY_PROBLEM)
    return "Not at the tills", when, SEVERITY_PROBLEM


def tills_lines(store: StoreFacts) -> list[tuple[str, int, str]]:
    t, rep = store.tills, store.rep
    lines: list[tuple[str, int, str]] = []
    if not t.measured:
        return lines
    if t.measured and t.before is not None and store.fascia != "Banneri":
        before = "at the tills" if t.before else "not at the tills"
        lines.append((f"End of {previous_month(rep.month)}: {before}", SEVERITY_INFO, "tills-before"))
    if rep.till and rep.till.value is not None:
        count = f" ({rep.till_yes} of {rep.till_known})" if rep.till_known else ""
        target = f" · {rep.month.split()[0]} target {pct(rep.till.target)}" if rep.till.target is not None else ""
        unit = "tills" if store.fascia == "Banneri" else "stores"
        lines.append((f"{your(rep, capital=True)} {store.fascia} {unit}: {pct(rep.till.value)}{count}{target}",
                      SEVERITY_OK if rep.till.hit else SEVERITY_INFO, "tills-rep"))
    return lines


def core_tile(store: StoreFacts) -> tuple[str, str, int]:
    c = store.core
    if not c.measured:
        return "Not measured", c.note or "Core range is scored for Bannerd, BANNERB and Generics stores", SEVERITY_INFO
    known = [line for line in CORE_LINES if c.state(line) is not None]
    if not known:
        return "Not checked", "No core range answer yet", SEVERITY_INFO
    have = len(core_in(store))
    caption = (f"From {c.month} till sales (product EPOS)" if c.source == "epos"
               else "At the latest shelf check")
    return f"{have} of {len(known)} lines", caption, SEVERITY_PROBLEM if core_out(store) else SEVERITY_OK


def core_lines(store: StoreFacts) -> list[tuple[str, int, str]]:
    c = store.core
    if not c.measured:
        return []
    lost = set(core_lost(store))
    lines = []
    for line in core_out(store):
        since = f" (in at the end of {previous_month(store.rep.month)})" if line in lost else ""
        lines.append((f"Out: {line}{since}", SEVERITY_PROBLEM, item_rule("core-lost" if line in lost else "core", line)))
    have = core_in(store)
    if have:
        lines.append((f"In: {name_list(have)}", SEVERITY_OK, item_rule("core-in", *have)))
    unchecked = [line for line in CORE_LINES if c.state(line) is None]
    if unchecked and len(unchecked) < len(CORE_LINES):
        lines.append((f"Not checked: {name_list(unchecked)}", SEVERITY_INFO, item_rule("core-unchecked", *unchecked)))
    return lines


def sales_tile(store: StoreFacts) -> tuple[str, str, int]:
    s = store.sales
    if not s.measured:
        return "No EPOS", "Wholesalerb till sales cover Bannerc and Bannerd stores only", SEVERITY_INFO
    if s.sales is None:
        return "No sales", f"No Client till sales recorded here in {s.month}", SEVERITY_INFO
    growth = s.growth
    if growth is None:
        return euros(s.sales), f"{s.month} till sales · nothing to compare with in {s.month} {s.year - 1}", SEVERITY_INFO
    return (euros(s.sales), f"{s.month} till sales · {signed_pct(growth)} on {s.month} {s.year - 1}",
            SEVERITY_PROBLEM if growth < 0 else SEVERITY_OK)


def sales_lines(store: StoreFacts) -> list[tuple[str, int, str]]:
    s, rep = store.sales, store.rep
    if not s.measured or s.sales is None:
        return []
    lines = []
    if s.sply:
        change = s.sales - s.sply
        lines.append((f"{s.month} {s.year - 1}: {euros(s.sply)} · change {'+' if change >= 0 else '−'}{euros(abs(change))}",
                      SEVERITY_INFO, "sales-sply"))
    if s.rank and s.of:
        whose = f"{s.ranked_for}'s" if s.ranked_for and s.ranked_for != store.sm else your(rep)
        lines.append((f"{ordinal(s.rank)} of {whose} {s.of} {store.fascia} stores on growth", SEVERITY_INFO,
                      "sales-rank"))
    if rep.sales and rep.sales.value is not None:
        target = f" · target {signed_pct(rep.sales.target)}" if rep.sales.target is not None else ""
        lines.append((f"{your(rep, capital=True)} {store.fascia} stores: {signed_pct(rep.sales.value)} on last year{target}",
                      SEVERITY_OK if rep.sales.hit else SEVERITY_INFO, "sales-rep"))
    return lines


def gaps_tile(store: StoreFacts) -> tuple[str, str, int]:
    d = store.dist
    if not d.matched:
        return "No data", "This store isn't in the distribution dashboard (no till or order data)", SEVERITY_INFO
    if not d.expected:
        return "Nothing expected", f"No expected lines for this store in {d.month}", SEVERITY_INFO
    if not d.gaps:
        if d.held >= d.expected:
            return "Nothing out", f"All {d.expected} expected lines held in {d.month}", SEVERITY_OK
        return ("Nothing to act on", f"{d.held} of {d.expected} expected lines held in {d.month}; the rest sold or "
                                     "were ordered recently", SEVERITY_OK)
    total = sum(g.opportunity for g in d.gaps)
    return (plural(len(d.gaps), "line") + " out", f"{euros(total)} a month at stake · {d.month}", SEVERITY_PROBLEM)


def gap_text(gap: GapItem) -> str:
    return f"{gap.item} · {euros(gap.opportunity)} a month · {gap.action}"


def gaps_lines(store: StoreFacts) -> list[tuple[str, int, str]]:
    gaps = sorted_gaps(store)
    lines = [(gap_text(g), SEVERITY_PROBLEM, gap_rule(g)) for g in gaps[:GAP_LINES_SHOWN]]
    if len(gaps) > GAP_LINES_SHOWN:
        rest = sum(g.opportunity for g in gaps[GAP_LINES_SHOWN:])
        lines.append((f"+{len(gaps) - GAP_LINES_SHOWN} more lines ({euros(rest)} a month)", SEVERITY_INFO, "gap-more"))
    return lines


def last_visit_tile(store: StoreFacts) -> tuple[str, str, int]:
    if store.history is None:
        return "No data", "field system wasn't read for this build", SEVERITY_INFO
    visit = last_visit(store.history)
    if visit.last is None:
        return "No completed visit", "None recorded this year", SEVERITY_PROBLEM
    # field system' visit duration is how long the visit was open in the app (median 4 minutes), not time in store.
    parts = [ago(visit.last.on, store.history.as_of), visit.last.owner]
    severity = SEVERITY_PROBLEM if is_stale(store, visit) or visit.since else SEVERITY_OK
    return day_label(visit.last.on), " · ".join(parts), severity


def last_visit_lines(store: StoreFacts) -> list[tuple[str, int, str]]:
    if store.history is None:
        return []
    visit = last_visit(store.history)
    lines: list[tuple[str, int, str]] = []
    if visit.since:
        listed = ", ".join(f"{day_label(v.on)} {v.status.lower()}" for v in visit.since[-3:])
        lines.append((f"Since then: {listed}", SEVERITY_PROBLEM, "visit-since"))
    if visit.last is not None:
        if visit.order is not None:
            via = f" via {visit.order.supplier}" if visit.order.supplier else ""
            lines.append((f"Order: {euros(visit.order.value, 2)}{via}", SEVERITY_OK, "order"))
        else:
            lines.append(("Order: none taken", SEVERITY_INFO, "order"))
    if visit.last_order is not None and (visit.order is None or visit.last_order != visit.order):
        lines.append((f"Last order: {day_label(visit.last_order.on)} · {euros(visit.last_order.value, 2)}",
                      SEVERITY_INFO, "order-last"))
    if visit.note is not None:
        lines.append((f"Note ({day_label(visit.note.on)}): {clean_note(visit.note.note)}", SEVERITY_INFO, "note"))
    return lines


def kpi_parts(store: StoreFacts) -> list[tuple[str, bool]]:
    """Each KPI measured at this store and whether it's on track here."""
    parts = []
    if store.tills.measured and (store.tills.now is not None or store.tills.tills):
        parts.append(("Product A at the tills", not tills_missing(store)))
    if store.core.measured and any(store.core.state(line) is not None for line in CORE_LINES):
        parts.append(("Core range", not scored_core_out(store)))
    if store.sales.measured and store.sales.growth is not None:
        parts.append(("Sales growth", store.sales.growth >= 0))
    return parts


def kpi_tile(store: StoreFacts) -> tuple[str, str, int]:
    parts = kpi_parts(store)
    if not parts:
        return "Nothing measured", "No KPI reading for this store yet", SEVERITY_INFO
    on = sum(1 for _, ok in parts if ok)
    caption = " · ".join(name for name, _ in parts)
    return f"{on} of {len(parts)} on track", caption, SEVERITY_OK if on == len(parts) else SEVERITY_PROBLEM


def kpi_lines(store: StoreFacts) -> list[tuple[str, int, str]]:
    rep, lines = store.rep, []
    month = rep.month.split()[0] if rep.month else ""
    if store.tills.measured and (store.tills.now is not None or store.tills.tills):
        here = ("yes" if not tills_missing(store) else "no") if store.fascia != "Banneri" else \
            f"{store.tills.with_product_a or 0} of {store.tills.tills} tills"
        mine = ""
        if rep.till and rep.till.value is not None:
            target = f", {month} target {pct(rep.till.target)}" if rep.till.target is not None else ""
            mine = f" · {you(rep)}: {pct(rep.till.value)}{target}"
        lines.append((f"Product A at the tills here: {here}{mine}",
                      SEVERITY_PROBLEM if tills_missing(store) else SEVERITY_OK, "kpi-tills"))
    if store.core.measured:
        for name in SCORED_CORE:
            figure = rep.core.get(name)
            if name not in scored_core_out(store):
                continue
            mine = ""
            if figure and figure.value is not None:
                target = f" (target {pct(figure.target)})" if figure.target is not None else ""
                mine = f" · in {pct(figure.value)} of {your(rep)} {store.fascia} stores{target}"
            lines.append((f"{name}: out here{mine}", SEVERITY_PROBLEM, item_rule("kpi-core", name)))
        if not scored_core_out(store) and any(store.core.state(line) is not None for line in CORE_LINES):
            lines.append(("Core range: every scored line is in here", SEVERITY_OK, "kpi-core"))
    if store.sales.measured and store.sales.growth is not None:
        mine = ""
        if rep.sales and rep.sales.value is not None:
            target = f", target {signed_pct(rep.sales.target)}" if rep.sales.target is not None else ""
            mine = f" · {you(rep)}: {signed_pct(rep.sales.value)}{target}"
        lines.append((f"Sales growth here: {signed_pct(store.sales.growth)}{mine}",
                      SEVERITY_PROBLEM if store.sales.growth < 0 else SEVERITY_OK, "kpi-sales"))
    return lines


# ---- the call sheet ----------------------------------------------------------------------------------------------------
def days_ago(on: date, as_of: date) -> str:
    """ago() counted in days however long ago ("23 days ago", not "3 weeks ago"), to compare with a gap in days."""
    days = (as_of - on).days
    return ago(on, as_of) if days < 14 else f"{days} days ago"


def usual_gap(dates: list[date]) -> int:
    """The median of the day gaps between consecutive dates, in whole days (half a day rounds up)."""
    gaps = sorted((later - earlier).days for earlier, later in zip(dates, dates[1:]))
    middle = len(gaps) // 2
    median = gaps[middle] if len(gaps) % 2 else (gaps[middle - 1] + gaps[middle]) / 2
    return int(median + 0.5)


def order_line(history: VisitHistory) -> tuple[str, int, str] | None:
    """The store's orders (distinct order dates since HISTORY_FROM, up to the brief date). With ORDER_HISTORY_MIN or more,
    an order is due when it's longer since the last one than the store's usual gap; with fewer, the last order only."""
    dates = sorted({order.on for order in history.orders if order.on <= history.as_of})
    if not dates:
        return None
    last = dates[-1]
    since = days_ago(last, history.as_of)
    if len(dates) < ORDER_HISTORY_MIN:
        return f"Last order {day_label(last)}, {since}", SEVERITY_INFO, "order"
    usual = usual_gap(dates)
    every = "every day" if usual == 1 else f"every {usual} days"
    if (history.as_of - last).days > usual:
        return (f"Order due: the last order was {day_label(last)}, {since}; this store usually orders {every}",
                SEVERITY_PROBLEM, "order-due")
    return f"Last order {day_label(last)}, {since}; usually {every}", SEVERITY_INFO, "order"


def answer_order(answer: SurveyAnswer) -> tuple:
    return answer.on, answer.created, answer.ref


def latest_choice(answers: Iterable[SurveyAnswer], question: str) -> SurveyAnswer | None:
    """The latest Yes or No to a question; a visit where it was left unanswered doesn't count."""
    found = [answer for answer in answers if answer.question == question and answer.choice in ("Yes", "No")]
    return max(found, key=answer_order) if found else None


def call_contact(answers: Iterable[SurveyAnswer]) -> tuple[str, str, date] | None:
    """(name, role, date) of the latest name given as the store contact or the decision maker, whichever question was
    answered last. Placeholders such as "." or "Na" are no name (clean_note's rule)."""
    named = [answer for answer in answers if answer.question in CONTACT_QUESTIONS and clean_note(answer.text)]
    if not named:
        return None
    latest = max(named, key=answer_order)
    return clean_note(latest.text), CONTACT_QUESTIONS[latest.question], latest.on


def planogram_lines(answers: Iterable[SurveyAnswer]) -> list[tuple[str, int, str]]:
    """Tactical support for the new Oral Care planograms when the latest answer is Yes; then each category whose fixture
    wasn't planogram-compliant on exit at its latest check."""
    answers = list(answers)
    lines = []
    support = latest_choice(answers, SUPPORT_QUESTION)
    if support is not None and support.choice == "Yes":
        lines.append((f"Oral Care planogram: tactical support needed (answered {day_label(support.on)})",
                      SEVERITY_PROBLEM, "pog-support"))
    for category, rule, question in POG_QUESTIONS:
        latest = latest_choice(answers, question)
        if latest is not None and latest.choice == "No":
            lines.append((f"{category} fixture wasn't planogram-compliant on exit at the last check "
                          f"({day_label(latest.on)})", SEVERITY_PROBLEM, rule))
    return lines


def displays_line(answers: Iterable[SurveyAnswer]) -> tuple[str, int, str] | None:
    """The latest off-fixture display answer for each category answered, dated by the latest of them."""
    answers = list(answers)
    found = [(category, latest_choice(answers, question)) for category, question in DISPLAY_QUESTIONS]
    found = [(category, answer) for category, answer in found if answer is not None]
    if not found:
        return None
    on = max(answer.on for _, answer in found)
    listed = ", ".join(f"{category} {answer.choice.lower()}" for category, answer in found)
    return f"Off-fixture displays at the last check ({day_label(on)}): {listed}", SEVERITY_INFO, "displays"


def carried_lines(call: CallFacts, next_visit: date | None,
                  still_open: set[str]) -> list[tuple[str, int, str, dict[str, str]]]:
    """Outcomes brought back from earlier visits, as (text, severity, rule, the line it stands for). The latest outcome
    per item (item_of its rule, whichever tile it was logged from; the log's order settles a tie) wins, so a later
    outcome on the same item supersedes it, from any tile, and an outcome on another item never does; an outcome logged
    after the build day isn't known yet. A brought-back line's rule names the line it stands for
    ("oos:Gaps/gap:Banneri MSL/60000000206623").
    - Agreed, with a date: while it's the latest and its date is on or before the store's next planned visit (else the
      build day).
    - Refused: at the next visit only, i.e. when it was logged on the store's latest outcome day.
    - Wholesaler out of stock: while that item is still open at the store (still_open, open_rules: e.g. the product is
      still a gap there); back in stock means it has gone."""
    latest: dict[str, OutcomeRecord] = {}
    for record in sorted(call.outcomes, key=lambda o: o.logged_at):
        if record.outcome in OUTCOME_CHOICES and record.on <= call.as_of:
            latest[item_of(record.rule)] = record
    if not latest:
        return []
    last_day = max(record.on for record in latest.values())
    due_by = next_visit or call.as_of

    def ordered(records: list[OutcomeRecord], first=lambda record: "") -> list[OutcomeRecord]:
        return sorted(records, key=lambda r: (first(r), r.logged_at, SECTION_ORDER.get(r.section, 99), r.text))

    records = list(latest.values())
    agreed = ordered([r for r in records if r.outcome == "Agreed" and r.agreed_by is not None and r.agreed_by <= due_by],
                     lambda r: r.agreed_by)
    refused = ordered([r for r in records if r.outcome == "Refused" and r.on == last_day])
    oos = ordered([r for r in records if r.outcome == "Wholesaler out of stock" and item_of(r.rule) in still_open])
    lines = []
    for record in agreed:
        lines.append((f"Agreed on {day_label(record.on)}, for {day_label(record.agreed_by)}: {record.text}", "agreed",
                      record))
    for record in refused:
        lines.append((f"Refused on {day_label(record.on)}: {record.text}", "refused", record))
    for record in oos:
        lines.append((f"Wholesaler out of stock since {day_label(record.on)}: {record.text}", "oos", record))
    return [(text, SEVERITY_PROBLEM, item_rule(kind, f"{record.section}/{record.rule}"),
             {"Section": record.section, "Rule": record.rule, "Text": record.text}) for text, kind, record in lines]


def open_rules(store: StoreFacts, others: list[tuple[str, str, int, str]],
               facts: list[tuple[str, int, str]]) -> set[str]:
    """The items still open at the store this week (item_of each rule), whichever tile shows them: every loggable
    line's item, every distribution gap and every core line out, shown or not (the Gaps tile lists the top 10,
    Priorities the top 3)."""
    rules = {rule for section, _, _, rule in others if can_log_outcome(section, rule)}
    rules |= {rule for _, _, rule in facts if can_log_outcome("Call", rule)}
    rules |= {gap_rule(gap) for gap in store.dist.gaps}
    rules |= {item_rule("core", line) for line in core_out(store)}
    return {item_of(rule) for rule in rules}


def call_fact_lines(store: StoreFacts) -> list[tuple[str, int, str]]:
    """The call sheet's lines from field system: orders, the contact, planograms and off-fixture displays."""
    lines = []
    order = order_line(store.history) if store.history is not None else None
    if order is not None:
        lines.append(order)
    answers = store.call.answers if store.call is not None else ()
    contact = call_contact(answers)
    if contact is not None:
        name, role, on = contact
        lines.append((f"Contact: {name} ({role}, recorded {day_label(on)})", SEVERITY_INFO, "contact"))
    lines += planogram_lines(answers)
    displays = displays_line(answers)
    if displays is not None:
        lines.append(displays)
    return lines


def call_lines(store: StoreFacts, others: list[tuple[str, str, int, str]] | None = None
               ) -> list[tuple[str, int, str, dict[str, str] | None]]:
    """The call sheet as (text, severity, rule, carried), in its fixed order: agreed, refused and out-of-stock lines
    brought back (carried: the line each stands for), then order due or the last order, the contact, planogram support,
    fixtures not planogram-compliant on exit and off-fixture displays. others: the store's other lines
    (section_lines), when already worked out."""
    facts = call_fact_lines(store)
    carried = []
    if store.call is not None and store.call.outcomes:
        others = section_lines(store) if others is None else others
        carried = carried_lines(store.call, store.next_visit, open_rules(store, others, facts))
    return carried + [(text, severity, rule, None) for text, severity, rule in facts]


def call_tile(lines: list[tuple]) -> tuple[str, str, int]:
    if not lines:
        return CALL_NOTHING
    problems = sum(1 for line in lines if line[1] == SEVERITY_PROBLEM)
    if problems:
        return f"{problems} to check", CALL_CAPTION, SEVERITY_PROBLEM
    return "Nothing carried over", CALL_CAPTION, SEVERITY_INFO


def call_checklist(lines: Iterable[Mapping]) -> list[dict]:
    """The call's numbered checklist (the same list in the app and in Teams): the store's loggable call sheet lines, then
    its Priorities lines (the top 3), each item once, numbered from 1. lines: brief_lines(store). Each item is the line an
    outcome is logged against (Section, Rule, Text): a line the call sheet brought back stands for the earlier line it
    carries, so an outcome on it supersedes the one carried. An item is known by item_of its rule, which names it (never
    by its text, whose figures change, nor by its tile), so this week's line for an item brought back isn't listed again.
    Shown is the text as the call sheet shows it."""
    lines = list(lines)
    calls = sorted((line for line in lines if line["Section"] == "Call" and can_log_outcome("Call", line["Rule"])),
                   key=lambda line: line["Line Order"])
    priorities = sorted((line for line in lines if line["Section"] == "Priorities"
                         and can_log_outcome("Priorities", line["Rule"])), key=lambda line: line["Line Order"])[:3]
    items: list[dict] = []
    seen: set[str] = set()
    for line in calls + priorities:
        target = line.get("Carried") or {"Section": line["Section"], "Rule": line["Rule"], "Text": line["Text"]}
        if item_of(target["Rule"]) in seen:
            continue
        seen.add(item_of(target["Rule"]))
        items.append({"Number": len(items) + 1, "Section": target["Section"], "Rule": target["Rule"],
                      "Text": target["Text"], "Shown": line["Text"]})
    return items


def needles(store: StoreFacts) -> list[tuple[str, str, int]]:
    """Every "Before you go in" candidate as (rule, text, severity), in NEEDLE_RANK order (by kind; a line naming
    products has them in its rule)."""
    found: dict[str, tuple[str, int]] = {}
    rules: dict[str, str] = {}
    if not store.in_crm:
        found["crm"] = ("Not set up in field system yet: no visits, orders or KPI checks on file", SEVERITY_INFO)
    if store.history is not None:
        visit = last_visit(store.history)
        if visit.last is None:
            found["visit"] = ("No completed visit recorded this year", SEVERITY_INFO)
        elif is_stale(store, visit) or visit.since:
            text = f"Last completed visit {day_label(visit.last.on)} ({ago(visit.last.on, store.history.as_of)})"
            if visit.since:
                text += f"; {plural(len(visit.since), 'call')} since not completed"
            found["visit"] = (text, SEVERITY_INFO)
        if visit.note is not None:
            found["note"] = (f"Last note ({day_label(visit.note.on)}): {clean_note(visit.note.note)}", SEVERITY_INFO)
    t = store.tills
    if t.measured and store.fascia == "Banneri" and t.tills and (t.with_product_a or 0) < t.tills:
        found["tills"] = (f"Product A at {t.with_product_a or 0} of {t.tills} tills", SEVERITY_PROBLEM)
    elif t.measured and t.now is False and t.lost:
        found["tills-lost"] = (f"Product A lost from the tills: there at the end of {previous_month(store.rep.month)}, "
                               f"none at the {day_label(t.checked) if t.checked else 'latest'} visit", SEVERITY_PROBLEM)
    elif t.measured and t.now is False:
        found["tills"] = ("Product A not at the tills at the latest check", SEVERITY_PROBLEM)
    lost = core_lost(store)
    if lost:
        found["core-lost"] = (f"Core range lost since {previous_month(store.rep.month)}: {name_list(lost)}",
                              SEVERITY_PROBLEM)
        rules["core-lost"] = item_rule("core-lost", *lost)
    rest = [line for line in core_out(store) if line not in lost]
    if rest:
        found["core"] = (f"Core range out: {name_list(rest)}", SEVERITY_PROBLEM)
        rules["core"] = item_rule("core", *rest)
    gaps = sorted_gaps(store)
    if gaps:
        top = gaps[0]
        found["gap"] = (f"{top.action}: {top.item}, {euros(top.opportunity)} a month", SEVERITY_PROBLEM)
        rules["gap"] = gap_rule(top)
    growth = store.sales.growth if store.sales.measured else None
    if growth is not None and growth <= SALES_DROP:
        found["sales"] = (f"Till sales down {abs(100 * growth):.0f}% on {store.sales.month} {store.sales.year - 1}",
                          SEVERITY_PROBLEM)
    return [(rules.get(kind, kind), *found[kind]) for kind in NEEDLE_RANK if kind in found]


def before_lines(store: StoreFacts, limit: int = 3) -> list[tuple[str, str, int]]:
    return needles(store)[:limit]


def top_issue(store: StoreFacts) -> tuple[str, int]:
    top = before_lines(store, 1)
    return (top[0][1], top[0][2]) if top else ("Nothing flagged", SEVERITY_OK)


def priority_actions(store: StoreFacts) -> list[tuple[str, str]]:
    """Every action as (rule, text), in the fixed order: Product A at the tills, core range lines, then distribution gaps.
    Each core line and gap has its item in its rule ("core:Product B", gap_rule)."""
    actions: list[tuple[str, str]] = []
    t = store.tills
    if t.measured and store.fascia == "Banneri" and t.tills and (t.with_product_a or 0) < t.tills:
        actions.append(("tills", f"Get Product A at {t.tills - (t.with_product_a or 0)} more "
                                 f"{'till' if t.tills - (t.with_product_a or 0) == 1 else 'tills'} "
                                 f"({t.with_product_a or 0} of {t.tills} now)"))
    elif t.measured and t.now is False:
        actions.append(("tills", "Get Product A back at the tills" if t.lost else "Get Product A at the tills"))
    for line in core_out(store):
        actions.append((item_rule("core", line), f"Get {line} on the shelf (core range)"))
    for gap in sorted_gaps(store):
        actions.append((gap_rule(gap), f"{gap.action}: {gap.item} ({euros(gap.opportunity)} a month)"))
    return actions


def talking_points(store: StoreFacts, limit: int = 3) -> list[tuple[str, str]]:
    points: list[tuple[str, str]] = []
    s = store.sales
    if s.measured and s.sales is not None and s.growth is not None:
        trend = "up" if s.growth >= 0 else "down"
        points.append(("sales", f"Client till sales here were {euros(s.sales)} in {s.month}, {trend} "
                                f"{abs(100 * s.growth):.1f}% on {s.month} {s.year - 1} ({euros(s.sply)})"))
    peer = next((g for g in sorted(store.dist.gaps, key=lambda g: (-g.opportunity, g.item, g.key)) if g.peer), None)
    if peer is not None:
        points.append((gap_rule(peer, "peer"), f"Stores like this sell about {euros(peer.peer)} a month of {peer.item}; "
                                               f"it isn't selling here"))
    if store.core.measured:
        have, known = core_in(store), [line for line in CORE_LINES if store.core.state(line) is not None]
        if known and len(have) == len(known):
            points.append(("core", f"All {len(known)} core range lines are in"))
        elif known:
            points.append(("core", f"{len(have)} of {len(known)} core range lines are in"))
    t = store.tills
    if t.measured and store.fascia != "Banneri" and t.now is True and t.before is True:
        points.append(("tills", f"Product A has been at the tills since at least the end of "
                                f"{previous_month(store.rep.month)}"))
    if store.history is not None:
        visit = last_visit(store.history)
        if visit.last_order is not None:
            points.append(("order", f"Last order {day_label(visit.last_order.on)}: {euros(visit.last_order.value, 2)}"))
    return points[:limit]


def tile_order(tiles: list[dict]) -> dict[str, int]:
    """Before you go in leads; then tiles flagged red, then the rest, each group in the default order."""
    rest = sorted((t for t in tiles if t["Section"] != "Before"),
                  key=lambda t: (0 if t["Severity"] == SEVERITY_PROBLEM else 1, SECTION_ORDER[t["Section"]]))
    order = {"Before": 1}
    order.update({t["Section"]: number for number, t in enumerate(rest, start=2)})
    return order


def store_tiles(store: StoreFacts) -> list[dict]:
    """One summary per tile: a title, a headline figure, a caption and the tile's severity, with its display order."""
    tiles: list[dict] = []

    def tile(section: str, headline: str, caption: str, severity: int) -> None:
        tiles.append({"StoreKey": store.key, "Section": section, "Section Order": SECTION_ORDER[section],
                      "Title": TILE_TITLES[section], "Headline": headline, "Caption": caption, "Severity": severity})

    top = before_lines(store)
    if top:
        tile("Before", plural(len(top), "thing"), "Most important first", max(needle[2] for needle in top))
    else:
        tile("Before", "All clear", "Nothing flagged at this store", SEVERITY_OK)
    tile("Call", *call_tile(call_lines(store)))
    actions = priority_actions(store)
    checked = [name for name, done in (
        ("Product A at the tills", store.tills.measured and (store.tills.now is not None or bool(store.tills.tills))),
        ("core range", store.core.measured and any(store.core.state(line) is not None for line in CORE_LINES)),
        ("distribution", store.dist.matched and store.dist.expected > 0)) if done]
    if actions:
        caption = "Top action" if len(actions) == 1 else f"Top {min(3, len(actions))} actions, most important first"
        tile("Priorities", f"{len(actions)} to fix", caption, SEVERITY_PROBLEM)
    elif not store.in_crm:
        tile("Priorities", *NO_CRM)
    elif checked:
        tile("Priorities", "Nothing to fix", f"All clear: {name_list(checked)}", SEVERITY_OK)
    else:
        tile("Priorities", "Nothing measured", "No tills, core range or distribution reading here", SEVERITY_INFO)
    tile("LastVisit", *(last_visit_tile(store) if store.in_crm else NO_CRM))
    tile("KPIs", *kpi_tile(store))
    points = talking_points(store)
    if points:
        tile("Talk", plural(len(points), "point"), "From this store's own figures", SEVERITY_OK)
    else:
        tile("Talk", "Nothing yet", "No sales, range or order figures to talk to", SEVERITY_INFO)
    if store.in_crm:
        tile("Tills", *tills_tile(store))
        tile("CoreRange", *core_tile(store))
        tile("Sales", *sales_tile(store))
        tile("Gaps", *gaps_tile(store))
    else:
        for section in ("Tills", "CoreRange", "Sales", "Gaps"):
            tile(section, *NO_CRM)
    tiles.sort(key=lambda t: t["Section Order"])
    order = tile_order(tiles)
    for t in tiles:
        t["Tile Order"] = order[t["Section"]]
    return tiles


def section_lines(store: StoreFacts) -> list[tuple[str, str, int, str]]:
    """Every tile's detail lines but the call sheet's, as (section, text, severity, rule), in tile and line order."""
    lines = [("Before", text, severity, rule) for rule, text, severity in before_lines(store)]
    lines += [("Priorities", text, SEVERITY_PROBLEM, rule) for rule, text in priority_actions(store)[:3]]
    lines += [("LastVisit", text, severity, rule) for text, severity, rule in last_visit_lines(store)]
    lines += [("KPIs", text, severity, rule) for text, severity, rule in kpi_lines(store)]
    lines += [("Talk", text, SEVERITY_INFO, rule) for rule, text in talking_points(store)]
    lines += [("Tills", text, severity, rule) for text, severity, rule in tills_lines(store)]
    lines += [("CoreRange", text, severity, rule) for text, severity, rule in core_lines(store)]
    lines += [("Sales", text, severity, rule) for text, severity, rule in sales_lines(store)]
    lines += [("Gaps", text, severity, rule) for text, severity, rule in gaps_lines(store)]
    return lines


def brief_lines(store: StoreFacts) -> list[dict]:
    """The detail lines under each tile, in tile and line order. A call sheet line brought back from an earlier visit
    carries the line it stands for ("Carried": its Section, Rule and Text)."""
    lines: list[dict] = []

    def add(section: str, text: str, severity: int, rule: str, link: str = "",
            carried: dict[str, str] | None = None) -> None:
        order = sum(1 for line in lines if line["Section"] == section) + 1
        line = {"StoreKey": store.key, "Section": section, "Section Order": SECTION_ORDER[section],
                "Line Order": order, "Text": text, "Severity": severity, "Rule": rule, "Link": link}
        if carried:
            line["Carried"] = dict(carried)
        lines.append(line)

    others = section_lines(store)
    for section, text, severity, rule in others:
        add(section, text, severity, rule)
    for text, severity, rule, carried in call_lines(store, others):
        add("Call", text, severity, rule, carried=carried)
    lines.sort(key=lambda line: (line["Section Order"], line["Line Order"]))
    return lines


# ---- summaries used by the route, the picker and the card -------------------------------------------------------------
def visit_note(store: StoreFacts) -> str:
    if store.next_visit is not None:
        return f"Next visit {day_label(store.next_visit)} · {plural(store.visits, 'call')} planned"
    if store.history is not None:
        visit = last_visit(store.history)
        if visit.last is not None:
            return f"Last visit {day_label(visit.last.on)}"
    return "No visit planned in the brief"


def range_note(store: StoreFacts) -> str:
    if not store.in_crm:
        return " · ".join(part for part in (store.badge, "not in field system yet") if part)
    parts = [store.badge if store.badge and store.badge != store.fascia else store.fascia]
    if store.badge and store.badge != store.fascia and store.fascia in ("BANNERB", "Generics"):
        parts[0] = f"{store.badge} ({store.fascia})"
    if store.county:
        parts.append(store.county)
    if store.fascia == "Banneri" and store.tills.tills:
        parts.append(plural(store.tills.tills, "till"))
    return " · ".join(parts)


def store_summary(store: StoreFacts) -> str:
    if not store.in_crm:
        return "Not in field system yet"
    actions = priority_actions(store)
    return f"{len(actions)} to fix" if actions else "Nothing to fix"


def route_label(next_visit: date | None, name: str) -> str:
    return f"{day_label(next_visit)} · {name}" if next_visit else name


def route_sort(next_visit: date | None, order_in_day: int, sm_number: int = 0, name: str = "") -> int:
    """Date, then rep, then call order: unique and in visit order. Stores with no call in the window follow, by rep."""
    if next_visit is None:
        return 99999999 * 100000 + int(sm_number) * 1000 + int(order_in_day)
    return int(next_visit.strftime("%Y%m%d")) * 100000 + int(sm_number) * 1000 + int(order_in_day)


def check_unique(values: Iterable[str], what: str) -> None:
    seen: set[str] = set()
    dupes = sorted({value for value in values if value in seen or seen.add(value)})
    if dupes:
        raise ValueError(f"Duplicate {what}: {', '.join(dupes[:5])}")


# ---- the rep's own sections ("my KPIs", "leaderboard", gap reports) ----------------------------------------------------
@dataclass(frozen=True)
class KpiRow:
    group: str                      # Volume | Product A at the tills | Core range | Sales growth
    kpi: str
    fascia: str
    value: float | None             # a fraction (Volume: actual / target)
    target: float | None
    hit: bool | None
    measure: str = ""               # "Cases ordered", "% of stores", ...
    actual: float | None = None     # Volume only: cases ordered (Banneri: € invoiced)
    target_amount: float | None = None


@dataclass(frozen=True)
class RepScore:
    rep: str
    team: str
    month: str                      # "October 2026"
    rank: int | None                # None = not ranked this month
    hitting: int = 0
    overachieve: int = 0
    growth: int = 0
    total: int = 0
    groups: tuple[tuple[str, int, int], ...] = ()   # (group, targets hit, targets scored)
    not_ranked: str = ""            # why, when not ranked


def kpi_value(row: KpiRow) -> str:
    if row.value is None:
        return "no figure"
    if row.group == "Volume":
        if row.actual is not None and row.target_amount:
            if row.fascia == "Banneri":
                return f"{euros(row.actual)} of {euros(row.target_amount)} invoiced ({pct(row.value)})"
            return f"{row.actual:,.0f} of {row.target_amount:,.0f} cases ({pct(row.value)})"
        return pct(row.value) + " of target"
    if row.group == "Sales growth":
        return signed_pct(row.value)
    return pct(row.value)


def scorecard_lines(score: RepScore, rows: Iterable[KpiRow]) -> list[dict]:
    """"My KPIs": the month's points, then every scored KPI against its target, misses first within each group."""
    lines = []
    if score.rank is None:
        lines.append({"text": f"{score.month}: not ranked{(' (' + score.not_ranked + ')') if score.not_ranked else ''}",
                      "severity": SEVERITY_INFO, "rule": "rank"})
    else:
        lines.append({"text": f"{score.month}: {score.total} points, {ordinal(score.rank)} in {score.team} "
                              f"(targets hit {score.hitting} · beating them {score.overachieve} · growth {score.growth})",
                      "severity": SEVERITY_OK, "rule": "rank"})
    for group, hit, scored in score.groups:
        lines.append({"text": f"{group}: {hit} of {scored} targets hit", "severity":
                      SEVERITY_OK if scored and hit == scored else SEVERITY_INFO, "rule": "group"})
    for row in sorted(rows, key=lambda r: (r.group, r.hit is not False, r.kpi, r.fascia)):
        if row.group == "Volume":
            target = "" if row.actual is not None and row.target_amount else "target 100%"
        elif row.target is None:
            target = "no target"
        else:
            target = f"target {signed_pct(row.target) if row.group == 'Sales growth' else pct(row.target)}"
        mark = "hit" if row.hit else "not hit" if row.hit is False else "not scored"
        text = " · ".join(part for part in (f"{row.kpi} · {row.fascia}: {kpi_value(row)}", target, mark) if part)
        lines.append({"text": text,
                      "severity": SEVERITY_PROBLEM if row.hit is False else SEVERITY_OK if row.hit else SEVERITY_INFO,
                      "rule": "kpi"})
    return lines


def leaderboard_lines(scores: Iterable[RepScore], ytd: dict[str, int], rep: str = "", ytd_from: str = "") -> list[dict]:
    """Both teams' tables for the month, then the year to date, with the asker's own row in bold."""
    by_team: dict[str, list[RepScore]] = {}
    for score in scores:
        by_team.setdefault(score.team, []).append(score)
    lines = []
    for team in sorted(by_team, key=lambda t: (t != "Convenience", t)):
        rows = sorted(by_team[team], key=lambda s: (s.rank is None, s.rank or 0, s.rep))
        cells = []
        for s in rows:
            name = f"**{s.rep}**" if s.rep == rep else s.rep
            cells.append(f"{name} not ranked" if s.rank is None else f"{s.rank}. {name} {s.total}")
        lines.append({"text": f"{team}, {rows[0].month}: " + " · ".join(cells), "severity": SEVERITY_INFO,
                      "rule": "month"})
        ranked = sorted(((ytd[s.rep], s.rep) for s in rows if s.rep in ytd), key=lambda r: (-r[0], r[1]))
        cells, place, last = [], 0, None
        for number, (points, name) in enumerate(ranked, start=1):
            place = place if points == last else number
            last = points
            shown = f"**{name}**" if name == rep else name
            cells.append(f"{place}. {shown} {points}")
        if cells:
            since = f" (from {ytd_from})" if ytd_from else ""
            lines.append({"text": f"{team}, year to date{since}: " + " · ".join(cells), "severity": SEVERITY_INFO,
                          "rule": "ytd"})
    return lines


def gap_report_lines(groups: Iterable[tuple[str, list[str]]], intro: str, shown: int = 10) -> list[dict]:
    """A gap report by fascia: the count, then up to `shown` entries, then how many more."""
    lines = []
    for fascia, entries in groups:
        if not entries:
            lines.append({"text": f"{fascia}: none", "severity": SEVERITY_OK, "rule": "count"})
            continue
        lines.append({"text": f"{fascia}: {intro.format(count=len(entries), stores=plural(len(entries), 'store'))}",
                      "severity": SEVERITY_PROBLEM, "rule": "count"})
        lines += [{"text": entry, "severity": SEVERITY_PROBLEM, "rule": "store"} for entry in entries[:shown]]
        if len(entries) > shown:
            lines.append({"text": f"+{len(entries) - shown} more", "severity": SEVERITY_INFO, "rule": "more"})
    return lines
