"""VoiceAI Daily with the hosts talking to each other: a small language model on this laptop writes the hand-overs.

The fixed-rule episode (tools/podcast.py) chooses and words every fact, and every one of its lines stays word for word.
The model only writes the short questions one host asks to hand over to the other ("So, Sam, where's the most at
stake?"), added at the end of the asking host's line. Each must be a question (or four words at most), twelve words at
most, with no figure, no store, place, product or person's name, and no praise, blame or advice; any that isn't is left
out. check() refuses an episode whose lines aren't the fixed episode's, word for word, plus such links; a refused one is
never played, and the fixed episode plays, as before.

Why only links (10 Nov 2026): asked to rewrite the whole episode as a conversation, the model (six tries) left figures
out, added "concern", "hopefully" and "best", and changed meanings while keeping the figures ("€28 a month at stake"
became "costs €28 a month"; "your seventh call" became "our first stop"). Checks on figures and names can't catch every
change of meaning, so the model may not reword a fact at all.

This is the plan agreed on 7 Nov 2026 (step 4): an AI-written script checked against the brief, with the fixed rules as
the fallback. It waited on Copilot Credits; on 10 Nov 2026 it was built with a model that runs on the laptop's
processor instead (Phi-3.5-mini-instruct, MIT licence, through ONNX Runtime GenAI, MIT licence), so nothing leaves the
laptop and no credits are used.

    <voice venv python> tools\\podcast_writer.py --rep "Cara Quill" --day 2026-11-09 [--model DIR] [--tries 2]

An accepted episode is saved to data/podcast_written/<rep>_<day>.json with the fixed episode's fingerprint; VoiceAI Live
and make_podcast.py use it only while the fixed episode is unchanged and it still passes check() (podcast.written).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import podcast  # noqa: E402
import spoken  # noqa: E402

ROOT = TOOLS.parent
WRITTEN = ROOT / "data" / "podcast_written"
MODEL = Path(r"C:\Users\you\Local\VoiceAI_TTS\models\Phi-3.5-mini-instruct-onnx"
             r"\cpu_and_mobile\cpu-int4-awq-block-128-acc-level-4")
LINK_WORDS = 12          # a link's words at most
SHORT_LINK = 4           # a link that isn't a question may be this many words at most ("Over to you, Sam.")
FEWEST_LINKS = 3         # an episode with fewer good links isn't worth saving
MOST_ADDED = 0.3         # links may add at most this share of the fixed episode's words

NUMBER_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
                "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
                "fifty": 50, "hundred": 100, "thousand": 1000,
                "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
                "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12}
# ("one" and "first" are left out: "the next one", "what's first?" are everyday words, not figures.)
NUMBER_RE = re.compile(r"(€\s?)?(\d[\d,]*(?:\.\d+)?)(?:st|nd|rd|th)?(\s?(?:%|per ?cent\b|euros?\b))?", re.I)
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’]*")
# Days and months, short or in full, are the same word to the checks ("Tue 3 Mar" is "Tuesday 3 March").
CALENDAR = {"mon": "monday", "tue": "tuesday", "tues": "tuesday", "wed": "wednesday", "thu": "thursday",
            "thur": "thursday", "thurs": "thursday", "fri": "friday", "sat": "saturday", "sun": "sunday",
            "jan": "january", "feb": "february", "mar": "march", "apr": "april", "jun": "june", "jul": "july",
            "aug": "august", "sep": "september", "sept": "september", "oct": "october", "nov": "november",
            "dec": "december"}
# A link may not judge or advise, or hint at what the next line says is good or bad.
JUDGING = ("great", "brilliant", "excellent", "fantastic", "amazing", "awesome", "superb", "impressive", "well done",
           "congrat", "proud", "struggl", "poor", "bad", "worr", "disappoint", "concern", "unfortunate", "sadly",
           "luckily", "hopefully", "should", "must", "need to", "needs to", "have to", "recommend", "suggest",
           "advise", "i think", "i'd", "i reckon", "probably", "maybe", "might", "guess", "easy", "quick win",
           "best", "worst", "terrible", "awful", "strong", "weak", "good", "better", "worse", "big", "huge",
           "tough", "problem", "trouble", "win", "lose", "loss", "surge", "drop", "fall", "rise")
EVERYDAY = {"the", "and", "you", "your", "you've", "you're", "are", "for", "with", "that", "this", "there", "its",
            "it's", "at", "on", "in", "of", "to", "a", "an", "is", "was", "be", "up", "down", "out", "new", "old",
            "main", "street", "road", "park", "centre", "center", "shopping", "village", "town", "lane", "avenue",
            "square", "cross", "bridge", "hill", "upper", "lower", "north", "south", "east", "west", "store",
            "stores", "shop", "express", "local", "plus", "super", "fresh", "good", "day", "today", "more", "all",
            "get"}


def numbers(text: str) -> set[str]:
    """The figures said: digits (with € or % kept, "92 euros" as €92, "7th" as 7) and number words as digits."""
    found = set()
    for euro, digits, unit in NUMBER_RE.findall(text):
        value = digits.replace(",", "")
        unit = unit.strip().lower()
        if euro or unit.startswith("euro"):
            found.add(f"€{value}")
        elif unit:
            found.add(f"{value}%")
        else:
            found.add(value)
    for word in WORD_RE.findall(text.lower()):
        if word in NUMBER_WORDS:
            found.add(str(NUMBER_WORDS[word]))
    return found


def words(text: str) -> set[str]:
    found = {word.lower().replace("’", "'") for word in WORD_RE.findall(text)}
    return {CALENDAR.get(word, word) for word in found}


def capitalised(text: str) -> set[str]:
    """Capitalised words not at the start of a sentence, a clause after a colon, or a turn: names, in English."""
    found = set()
    for sentence in re.split(r"(?<=[.!?:;])\s+|\n", text):
        tokens = WORD_RE.findall(sentence)
        found |= {token.lower().replace("’", "'") for token in tokens[1:] if token[:1].isupper()}
    return {CALENDAR.get(word, word) for word in found}


def name_words(brief: dict) -> set[str]:
    """Words that name a store, place, chain, product or person in the brief: the words of store, county and rep names,
    and words capitalised mid-sentence in the brief's lines, less any word the lines also use in lower case (an
    everyday word: "line"). A link may not use them."""
    found: set[str] = set()
    everyday: set[str] = set()
    for store in brief.get("stores", []):
        found |= words(str(store.get("name", ""))) | words(str(store.get("county", "")))
        for tile in store.get("tiles", []) or []:
            for line in tile.get("lines", []) or []:
                text = str(line.get("text", ""))
                found |= capitalised(text)
                everyday |= {token for token in WORD_RE.findall(text) if token.islower()}
    for rep in brief.get("sms", []):
        found |= words(str(rep.get("sm", "")))
    return {word for word in found if len(word) >= 3} - EVERYDAY - everyday


def fingerprint(episode: podcast.Episode) -> str:
    return hashlib.sha256(episode.transcript().encode("utf-8")).hexdigest()[:16]


def speakers(fixed: podcast.Episode) -> set[str]:
    """Names (and the capitalised "I") a link may say: the hosts and the rep's first name."""
    return ({host.lower() for host in podcast.HOSTS} | {fixed.rep.split()[0].lower()}
            | {"i", "i'm", "i've", "i'll", "i'd"})


def link_problem(link: str, names: set[str], allowed: set[str]) -> str:
    """Why a link can't be used ("" if it can)."""
    text = " ".join(str(link).split())
    count = spoken.word_count(text)
    if count == 0:
        return "empty"
    if count > LINK_WORDS:
        return "too long"
    if not text.endswith("?") and count > SHORT_LINK:
        return "not a question"
    if numbers(text) or re.search(r"\d", text):
        return "a figure"
    if (words(text) & names) - allowed or capitalised(text) - allowed:
        return "a name"
    lowered = text.lower()
    judged = [phrase for phrase in JUDGING if re.search(rf"\b{re.escape(phrase)}", lowered)]
    if judged:
        return f"judges: {', '.join(judged)}"
    return ""


def slots(fixed: podcast.Episode) -> list[int]:
    """The lines a link may lead into (by index): all but the welcome and Sam's introduction."""
    return list(range(2, len(fixed.lines)))


def with_links(fixed: podcast.Episode, links: dict[int, str]) -> list[podcast.Line]:
    """The fixed episode's lines, each line before a linked one ending with that link (the same host says it)."""
    lines = [podcast.Line(line.host, line.text) for line in fixed.lines]
    for index, link in sorted(links.items()):
        if 1 <= index < len(lines):
            lines[index - 1].text = f"{lines[index - 1].text} {' '.join(link.split())}"
    return lines


def check(fixed: podcast.Episode, lines: list[podcast.Line], names: set[str]) -> list[str]:
    """Why an episode can't be played (an empty list: it can): its lines must be the fixed episode's, word for word,
    in order and by the same hosts, each with at most a link added at its end that passes link_problem, and the links
    may add at most MOST_ADDED of the words."""
    if len(lines) != len(fixed.lines):
        return ["not the fixed episode's lines"]
    problems, allowed = [], speakers(fixed)
    for old, new in zip(fixed.lines, lines):
        if new.host != old.host:
            problems.append(f"a line moved to {new.host}")
        elif not new.text.startswith(old.text):
            problems.append(f"a line was changed: {old.text[:50]}")
        else:
            link = new.text[len(old.text):].strip()
            why = link_problem(link, names, allowed) if link else ""
            if why:
                problems.append(f"link {link!r}: {why}")
    added = sum(spoken.word_count(line.text) for line in lines) - fixed.words()
    if added > fixed.words() * MOST_ADDED:
        problems.append(f"links add {added} words to {fixed.words()}")
    return problems


def prompt(fixed: podcast.Episode) -> str:
    numbered = "\n".join(f"{index}. {line.host}: {line.text}" for index, line in enumerate(fixed.lines))
    wanted = ", ".join(str(index) for index in slots(fixed))
    user = (f"This is a morning podcast for a sales rep, {fixed.rep.split()[0]}, by two hosts, Alex and Sam, who "
            f"take turns. Each numbered line is said by the host named.\n\n{numbered}\n\n"
            f"For each of the lines {wanted}, write the short question the other host asks just before it, to hand "
            "over and lead into it, like \"So, Sam, where's the most at stake?\" or \"And what's on the route?\"\n"
            "Rules: 3 to 10 words; a question; no numbers; no names of stores, products, places or people other than "
            "Alex and Sam; don't answer it or say anything about the answer; nothing good or bad (no \"great\", "
            "\"good\", \"concern\", \"big\", \"hopefully\", \"best\").\n"
            "Write one line per number, as \"number: question\", and nothing else.")
    return (f"<|system|>\nYou write short, friendly hand-over questions for two radio hosts. You never state facts."
            f"<|end|>\n<|user|>\n{user}<|end|>\n<|assistant|>\n")


LINK_RE = re.compile(r"^\W*(?:line\s*)?(\d{1,2})\s*[:.)\-–]\s*(.+?)\s*$", re.I)


def parse(text: str, fixed: podcast.Episode) -> dict[int, str]:
    """{line index: link} from the model's "number: question" lines; any host name it put first is dropped."""
    found: dict[int, str] = {}
    wanted = set(slots(fixed))
    for raw in text.splitlines():
        match = LINK_RE.match(raw.replace("**", ""))
        if not match:
            continue
        index, link = int(match.group(1)), match.group(2).strip().strip('"“”')
        link = re.sub(r"^(?:Alex|Sam)(?:\s+(?:Brook|Ridge))?\s*[:\-–]\s*", "", link)
        if index in wanted and index not in found:
            found[index] = link
    return found


class Writer:
    """The model, loaded once (about 2.7 GB; a few seconds), on threads threads (fewer than the laptop has ran faster
    for Phonon's runtime, 10 Nov 2026)."""

    def __init__(self, model_dir: Path | str = MODEL, threads: int = 4):
        import onnxruntime_genai as og   # only the writer needs it
        self.og = og
        try:
            config = og.Config(str(model_dir))
            config.overlay(json.dumps({"model": {"decoder": {"session_options": {"intra_op_num_threads": threads}}}}))
            self.model = og.Model(config)
        except (AttributeError, RuntimeError):
            self.model = og.Model(str(model_dir))
        self.tokenizer = og.Tokenizer(self.model)

    def generate(self, text: str, seed: int, most: int = 400, temperature: float = 0.8) -> tuple[str, float, int]:
        """(the model's answer, seconds, tokens written)."""
        og = self.og
        tokens = self.tokenizer.encode(text)
        params = og.GeneratorParams(self.model)
        params.set_search_options(max_length=len(tokens) + most, do_sample=True, temperature=temperature, top_k=40,
                                  top_p=0.95, random_seed=seed)
        generator = og.Generator(self.model, params)
        started = time.perf_counter()
        generator.append_tokens(tokens)
        made = 0
        while not generator.is_done():
            generator.generate_next_token()
            made += 1
        answer = self.tokenizer.decode(generator.get_sequence(0)[len(tokens):])
        return answer, time.perf_counter() - started, made


def write(brief: dict, rep_name: str, day: str, outcomes: list[dict] | None = None, tries: int = 2,
          model_dir: Path | str = MODEL, writer: Writer | None = None, log=print) -> dict:
    """Links for the rep's episode for day: the good ones kept, the rest left out with the reason; saved when at
    least FEWEST_LINKS are good and the whole passes check()."""
    fixed = podcast.daily(brief, rep_name, day, outcomes)
    names, allowed = name_words(brief), speakers(fixed)
    writer = writer or Writer(model_dir)
    attempts, best = [], None
    for attempt in range(tries):
        answer, seconds, made = writer.generate(prompt(fixed), seed=1000 + 7919 * attempt)
        offered = parse(answer, fixed)
        kept = {index: link for index, link in offered.items() if not link_problem(link, names, allowed)}
        left = {index: f"{link!r}: {link_problem(link, names, allowed)}" for index, link in offered.items()
                if index not in kept}
        while kept and check(fixed, with_links(fixed, kept), names):     # too many words: drop the last links
            kept.pop(max(kept))
        attempts.append({"seconds": round(seconds, 1), "tokens": made, "offered": len(offered), "kept": len(kept),
                         "left out": left})
        log(f"try {attempt + 1}: {made} tokens in {seconds:.0f}s; {len(offered)} links offered, {len(kept)} kept")
        for reason in left.values():
            log(f"  left out {reason}")
        if best is None or len(kept) > len(best):
            best = kept
        if len(kept) >= len(slots(fixed)) * 0.6:
            break
    if not best or len(best) < FEWEST_LINKS:
        return {"rep": rep_name, "day": day, "tries": attempts, "lines": None}
    lines = with_links(fixed, best)
    record = {"rep": rep_name, "day": day, "fixed": fingerprint(fixed), "model": Path(str(model_dir)).name,
              "made": datetime.now().isoformat(timespec="seconds"), "tries": attempts,
              "links": {str(index): link for index, link in sorted(best.items())},
              "lines": [{"host": line.host, "text": line.text} for line in lines]}
    WRITTEN.mkdir(parents=True, exist_ok=True)
    path = WRITTEN / f"{rep_name}_{day}.json"
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    record["path"] = str(path)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rep", required=True)
    parser.add_argument("--day", required=True)
    parser.add_argument("--model", default=str(MODEL))
    parser.add_argument("--tries", type=int, default=2)
    args = parser.parse_args(argv)
    brief = json.loads(podcast.BRIEF.read_text(encoding="utf-8"))
    record = write(brief, args.rep, args.day, podcast.load_outcomes(), args.tries, args.model)
    if not record["lines"]:
        print(f"Fewer than {FEWEST_LINKS} good links; the fixed episode stays.")
        return 1
    print(f"Saved {record['path']}\n")
    print("\n\n".join(f"**{line['host']}:** {line['text']}" for line in record["lines"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
