#!/usr/bin/env python3
"""Single-pass v3 data harvesting & normalization pipeline for literary-prose-dpo.

Derived from Cells 04-10 of notebooks/train_literary_prose_gemma2.ipynb with v3
invariants enforced:
  - Author-conditioned, original-tense rewrite / de-slopper task
    ([STYLE: Author | POV: ... | TENSE: ...] / [AI DRAFT] -> [REWRITTEN PROSE]).
  - Read-only spaCy POV/tense detection (no lemminflect, no forced tense mutation).
  - Upstream entity scrubbing on source prose before Gemini harvesting and on
    generated ai_draft, chosen, and rejected outputs.
  - Zero Colab or Google Drive runtime dependencies.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import subprocess
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
except ImportError:  # pragma: no cover - optional runtime dependency
    BeautifulSoup = None  # type: ignore[assignment]
    XMLParsedAsHTMLWarning = None  # type: ignore[assignment]

try:
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover - optional runtime dependency
    BaseModel = None  # type: ignore[assignment]
    Field = None  # type: ignore[assignment]

try:
    import spacy
except ImportError:  # pragma: no cover - optional runtime dependency
    spacy = None  # type: ignore[assignment]

try:
    from wordfreq import zipf_frequency
except ImportError:  # pragma: no cover - optional runtime dependency
    zipf_frequency = None  # type: ignore[assignment]

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - optional runtime dependency
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]

try:
    from tqdm.asyncio import tqdm as async_tqdm
except ImportError:  # pragma: no cover - optional runtime dependency
    async_tqdm = None  # type: ignore[assignment]


# -----------------------------------------------------------------------------
# Global Defaults & Corpus Configuration (from notebook Cell 05)
# -----------------------------------------------------------------------------
MODEL_ID = "gemini-3.8-flash"
TOTAL_EXAMPLES = 1000
MAX_CONCURRENCY = 18
MAX_ZIPF_SCORE = 3.75

PROMPT_HEADER_RE = re.compile(
    r"^\[STYLE:\s*(?P<author>[^|\]]+?)\s*\|\s*POV:\s*(?P<pov>1st Person|3rd Person)"
    r"\s*\|\s*TENSE:\s*(?P<tense>Past|Present)\]$"
)

AUTHOR_PERCENTAGES: Dict[str, float] = {
    # F. Scott Fitzgerald (10.0%) - Lyrical sensory texture, rhythmic 20th-c. syntax
    "fitzgerald_the_great_gatsby": 10.0,       # 100 pairs

    # Ernest Hemingway (10.0%) - Stripped concrete nouns, active verbs, zero filler
    "hemingway_the_sun_also_rises": 5.0,       # 50 pairs
    "hemingway_a_farewell_to_arms": 5.0,       # 50 pairs

    # Virginia Woolf (16.0%) - Atmospheric impressionism & sensory cadence
    "woolf_to_the_lighthouse": 8.0,            # 80 pairs
    "woolf_mrs_dalloway": 8.0,                 # 80 pairs

    # Joseph Conrad (24.0%) - Muscular periodic clauses & physical spine
    "conrad_nostromo": 14.0,                   # 140 pairs
    "conrad_the_secret_agent": 8.0,            # 80 pairs
    "conrad_lord_jim": 2.0,                    # 20 pairs

    # Herman Melville (18.0%) - Tactile material nouns & maritime momentum
    "melville_moby_dick": 10.0,                # 100 pairs
    "melville_typee": 8.0,                     # 80 pairs

    # Henry James (14.0%) - Spatial staging & delicate subordination
    "james_the_portrait_of_a_lady": 9.0,       # 90 pairs
    "james_the_ambassadors": 3.0,              # 30 pairs
    "james_the_turn_of_the_screw": 2.0,        # 20 pairs

    # James Joyce (8.0%) - Dubliners: naturalistic restraint, complete sentences
    "joyce_dubliners": 8.0,                    # 80 pairs
}

REPOSITORIES: Dict[str, str] = {
    # F. Scott Fitzgerald
    "fitzgerald_the_great_gatsby": "https://github.com/standardebooks/f-scott-fitzgerald_the-great-gatsby.git",

    # Ernest Hemingway
    "hemingway_the_sun_also_rises": "https://github.com/standardebooks/ernest-hemingway_the-sun-also-rises.git",
    "hemingway_a_farewell_to_arms": "https://github.com/standardebooks/ernest-hemingway_a-farewell-to-arms.git",

    # Virginia Woolf
    "woolf_to_the_lighthouse": "https://github.com/standardebooks/virginia-woolf_to-the-lighthouse.git",
    "woolf_mrs_dalloway": "https://github.com/standardebooks/virginia-woolf_mrs-dalloway.git",

    # Joseph Conrad
    "conrad_nostromo": "https://github.com/standardebooks/joseph-conrad_nostromo.git",
    "conrad_the_secret_agent": "https://github.com/standardebooks/joseph-conrad_the-secret-agent.git",
    "conrad_lord_jim": "https://github.com/standardebooks/joseph-conrad_lord-jim.git",

    # Herman Melville
    "melville_moby_dick": "https://github.com/standardebooks/herman-melville_moby-dick.git",
    "melville_typee": "https://github.com/standardebooks/herman-melville_typee.git",

    # Henry James
    "james_the_portrait_of_a_lady": "https://github.com/standardebooks/henry-james_the-portrait-of-a-lady.git",
    "james_the_ambassadors": "https://github.com/standardebooks/henry-james_the-ambassadors.git",
    "james_the_turn_of_the_screw": "https://github.com/standardebooks/henry-james_the-turn-of-the-screw.git",

    # James Joyce
    "joyce_dubliners": "https://github.com/standardebooks/james-joyce_dubliners.git",
}

REPO_AUTHORS: Dict[str, str] = {
    "fitzgerald_the_great_gatsby": "F. Scott Fitzgerald",
    "hemingway_the_sun_also_rises": "Ernest Hemingway",
    "hemingway_a_farewell_to_arms": "Ernest Hemingway",
    "woolf_to_the_lighthouse": "Virginia Woolf",
    "woolf_mrs_dalloway": "Virginia Woolf",
    "conrad_nostromo": "Joseph Conrad",
    "conrad_the_secret_agent": "Joseph Conrad",
    "conrad_lord_jim": "Joseph Conrad",
    "melville_moby_dick": "Herman Melville",
    "melville_typee": "Herman Melville",
    "james_the_portrait_of_a_lady": "Henry James",
    "james_the_ambassadors": "Henry James",
    "james_the_turn_of_the_screw": "Henry James",
    "joyce_dubliners": "James Joyce",
}

# -----------------------------------------------------------------------------
# Upstream Entity Scrubbing Dictionary (from notebook Cell 09)
# -----------------------------------------------------------------------------
CANONICAL_ENTITIES: Dict[str, str] = {
    # The Great Gatsby
    "Gatsby": "the host",
    "Jay Gatsby": "the host",
    "Mr. Gatsby": "the host",
    "Daisy": "the woman",
    "Daisy Buchanan": "the woman",
    "Tom Buchanan": "the husband",
    "Jordan Baker": "the guest",
    "Nick Carraway": "the observer",
    "Myrtle Wilson": "the woman",
    "George Wilson": "the mechanic",
    "Wolfsheim": "the associate",
    "Meyer Wolfsheim": "the associate",
    # The Secret Agent / Lord Jim / Nostromo
    "Verloc": "the proprietor",
    "Mr. Verloc": "the proprietor",
    "Mrs. Verloc": "the wife",
    "Winnie": "the wife",
    "Stevie": "the youth",
    "Chief Inspector Heat": "the inspector",
    "Michaelis": "the companion",
    "Ossipon": "the comrade",
    "Vladimir": "the official",
    "Lord Jim": "the young officer",
    "Jim": "the young sailor",
    "Marlow": "the narrator",
    "Nostromo": "the foreman",
    "Charles Gould": "the administrator",
    "Mrs. Gould": "the lady",
    "Gian' Battista": "the boatman",
    # Moby-Dick / Typee
    "Ahab": "the captain",
    "Captain Ahab": "the captain",
    "Queequeg": "the harpooner",
    "Starbuck": "the first mate",
    "Ishmael": "the traveler",
    "Stubb": "the mate",
    "Flask": "the second mate",
    "Fedallah": "the parsee",
    "Tashtego": "the hunter",
    "Daggoo": "the tall sailor",
    "Pip": "the cabin boy",
    "Pequod": "the vessel",
    "Toby": "the companion",
    "Mehevi": "the chief",
    "Fayaway": "the islander",
    # To the Lighthouse / Mrs Dalloway
    "Mrs. Ramsay": "the matriarch",
    "Mr. Ramsay": "the scholar",
    "Lily Briscoe": "the painter",
    "Charles Tansley": "the disciple",
    "William Bankes": "the elder friend",
    "Paul Rayley": "the young suitor",
    "Minta Doyle": "the young guest",
    "Clarissa Dalloway": "the hostess",
    "Mrs. Dalloway": "the hostess",
    "Richard Dalloway": "the statesman",
    "Peter Walsh": "the traveler",
    "Septimus Warren Smith": "the soldier",
    "Septimus": "the veteran",
    "Rezia": "his wife",
    "Lucrezia": "the young wife",
    "Hugh Whitbread": "the courtier",
    "Lady Bruton": "the patroness",
    "Miss Kilman": "the companion",
    # The Portrait of a Lady / The Ambassadors / The Turn of the Screw
    "Isabel Archer": "the young woman",
    "Isabel": "the young woman",
    "Gilbert Osmond": "the connoisseur",
    "Osmond": "the connoisseur",
    "Madame Merle": "the confidante",
    "Ralph Touchett": "her cousin",
    "Lord Warburton": "the nobleman",
    "Caspar Goodwood": "the suitor",
    "Henrietta Stackpole": "the correspondent",
    "Pansy": "the daughter",
    "Lambert Strether": "the envoy",
    "Strether": "the envoy",
    "Chad Newsome": "the young man",
    "Chad": "the heir",
    "Madame de Vionnet": "the countess",
    "Maria Gostrey": "his guide",
    "Waymarsh": "his companion",
    "Miles": "the boy",
    "Flora": "the child",
    "Mrs. Grose": "the housekeeper",
    "Peter Quint": "the valet",
    "Miss Jessel": "the former governess",
    # Dubliners
    "Father Flynn": "the old priest",
    "Lenehan": "the lounger",
    "Corley": "his associate",
    "Mr. Doran": "the clerk",
    "Bob Doran": "the lodger",
    "Polly Mooney": "the daughter",
    "Little Chandler": "the clerk",
    "Gallaher": "the journalist",
    "Mr. Duffy": "the solitary clerk",
    "James Duffy": "the clerk",
    "Mrs. Sinico": "the lady",
    "Gabriel Conroy": "the writer",
    "Gabriel": "the man",
    "Gretta": "his wife",
    "Miss Ivors": "his colleague",
    "Freddy Malins": "the guest",
}

SORTED_ENTITY_KEYS = sorted(CANONICAL_ENTITIES.keys(), key=len, reverse=True)
ENTITY_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in SORTED_ENTITY_KEYS) + r")\b"
)
COURTESY_TITLE_PATTERN = re.compile(
    r"\b(Mr\.|Mrs\.|Miss|Captain|Lord|Lady)\s+[A-Z][a-z]+"
)

_SENTENCE_END_BEFORE_RE = re.compile(r'[.!?]["\u201d\']?\s+$')
_QUOTED_SPAN_RE = re.compile(r'"[^"]*"|\u201c[^\u201d]*\u201d|\u2018[^\u2019]*\u2019')

FIRST_PERSON_PRONOUNS = frozenset(
    {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"}
)
THIRD_PERSON_PRONOUNS = frozenset(
    {
        "he", "him", "his", "himself",
        "she", "her", "hers", "herself",
        "they", "them", "their", "theirs", "themselves",
    }
)


# -----------------------------------------------------------------------------
# Structured Output Schema & System Instruction (v3 Rewrite / De-Slopper)
# -----------------------------------------------------------------------------
if BaseModel is not None and Field is not None:
    class RewriteDPOPair(BaseModel):
        ai_draft: str = Field(
            description=(
                "A clichéd, flat, over-explained AI draft conveying the exact same events, "
                "physical setting, and observations as the master excerpt, written in the "
                "EXACT SAME POV and grammatical tense. Strip out the author's periodic cadence "
                "and dilute or omit rare lexical anchors. Do NOT include labels, brackets, or bullets."
            )
        )
        chosen: str = Field(
            description=(
                "The master stylist excerpt preserved in its ORIGINAL POV and ORIGINAL grammatical "
                "tense (do NOT convert past tense to present tense or vice versa). Ensure complete, "
                "grammatically sound periodic sentences with active finite verbs, preserved rare "
                "anchor words, no book-specific proper character names, and clean terminal punctuation."
            )
        )
        rejected: str = Field(
            description=(
                "A bloated, clichéd AI assistant rewrite of the same scene in the EXACT SAME POV "
                "and grammatical tense, packed with LLM-slop markers ('a testament to', 'poignant "
                "reminder', 'steeped in', 'palpable', 'quiet resolve'), symmetrical rule-of-three "
                "adjective lists, weak copulas ('was', 'felt', 'seemed'), and an unearned moralizing "
                "or explanatory concluding phrase, while omitting or diluting rare anchor words."
            )
        )
else:  # pragma: no cover - fallback when pydantic is not installed
    class RewriteDPOPair:  # type: ignore[no-redef]
        pass


SYSTEM_INSTRUCTION = """You are an expert computational stylistician creating high-contrast DPO training data for a literary prose rewrite / de-slopper model.
Your goal is to teach an LLM to transform flat, clichéd AI drafts into an author's dense, periodic literary prose while preserving the source excerpt's original POV and grammatical tense and suppressing the clichéd corporate AI assistant voice.

Given a scrubbed master prose excerpt, its author label, its detected POV, and its detected grammatical tense:
1. 'ai_draft': Rewrite the excerpt as a flat, over-explained, generic AI draft conveying the same events and concrete details in the EXACT SAME POV and tense. Remove periodic cadence and omit/dilute rare lexical anchors. No headers, brackets, or bullet lists.
2. 'chosen': Preserve the master excerpt faithfully in its ORIGINAL POV and ORIGINAL grammatical tense. NEVER convert past tense to present tense or present tense to past tense. Maintain complete periodic sentences with active finite verbs, preserve rare anchor words, and ensure clean terminal punctuation.
3. 'rejected': Rewrite the scene in the bloated corporate AI assistant voice using the EXACT SAME POV and tense: inject abstract summarizing ('a testament to', 'poignant reminder', 'steeped in', 'palpable', 'quiet resolve'), symmetrical rule-of-three adjective lists, weak copulas, and an unearned thematic summary at the end while diluting rare anchor words."""


# -----------------------------------------------------------------------------
# Pure-Python Helpers
# -----------------------------------------------------------------------------
def _require_dep(module_obj: Any, pkg_name: str, install_hint: str) -> None:
    if module_obj is None:
        raise RuntimeError(
            f"Missing required dependency '{pkg_name}'. Install it with: {install_hint}"
        )


def compute_integer_quotas(percentages: Dict[str, float], total: int) -> Dict[str, int]:
    """Convert percentage shares into exact integer targets via Hamilton-Hare allocation."""
    total_pct = sum(percentages.values())
    if not (99.9 <= total_pct <= 100.1):
        raise ValueError(f"Percentages must sum to 100.0 (current sum: {total_pct:.2f})")
    if total < 0:
        raise ValueError(f"total must be non-negative (got {total})")

    exact_counts = {repo: (pct / 100.0) * total for repo, pct in percentages.items()}
    quotas = {repo: int(count) for repo, count in exact_counts.items()}

    remainder = total - sum(quotas.values())
    fractions = sorted(
        percentages.keys(),
        key=lambda r: exact_counts[r] - quotas[r],
        reverse=True,
    )
    for i in range(remainder):
        quotas[fractions[i]] += 1

    return quotas


def _match_sentence_case(replacement: str, text: str, start_idx: int) -> str:
    """Capitalize replacement if it opens the text or follows sentence-ending punctuation."""
    if start_idx == 0:
        return replacement[0].upper() + replacement[1:]
    prefix = text[:start_idx]
    if _SENTENCE_END_BEFORE_RE.search(prefix):
        return replacement[0].upper() + replacement[1:]
    return replacement


def scrub_entities(text: str) -> str:
    """Replace canonical character names and residual courtesy titles with generic roles.

    Preserves original grammatical tense and sentence-initial capitalization.
    """
    def _sub_canonical(match: re.Match[str]) -> str:
        orig = match.group(0)
        replacement = CANONICAL_ENTITIES.get(orig, orig)
        return _match_sentence_case(replacement, match.string, match.start())

    scrubbed = ENTITY_PATTERN.sub(_sub_canonical, text)

    def _sub_courtesy(match: re.Match[str]) -> str:
        return _match_sentence_case("the traveler", match.string, match.start())

    scrubbed = COURTESY_TITLE_PATTERN.sub(_sub_courtesy, scrubbed)
    return scrubbed


def find_entity_leaks(text: str) -> List[str]:
    """Return any canonical character names or courtesy titles still present in text."""
    leaks = [m.group(0) for m in ENTITY_PATTERN.finditer(text)]
    leaks.extend(m.group(0) for m in COURTESY_TITLE_PATTERN.finditer(text))
    return leaks


def format_rewrite_prompt(author: str, pov: str, tense: str, ai_draft: str) -> str:
    """Format the v3 author-conditioned rewrite prompt contract."""
    return (
        f"[STYLE: {author} | POV: {pov} | TENSE: {tense}]\n"
        f"[AI DRAFT]\n"
        f"{ai_draft.strip()}\n\n"
        f"[REWRITTEN PROSE]\n"
    )


# -----------------------------------------------------------------------------
# Read-Only Linguistic Analysis (spaCy + wordfreq)
# -----------------------------------------------------------------------------
def load_spacy_model(model_name: str = "en_core_web_sm") -> Any:
    """Lazily load spaCy pipeline with NER disabled for syntactic/morph analysis."""
    _require_dep(
        spacy,
        "spacy",
        "pip install spacy && python3 -m spacy download en_core_web_sm",
    )
    return spacy.load(model_name, disable=["ner"])


def detect_pov_and_tense(text: str, nlp: Any) -> Tuple[str, str]:
    """Read-only classification of narrative POV and tense outside quotation marks.

    Does NOT mutate the source text. Returns (pov, tense) where:
      - pov   in {"1st Person", "3rd Person"}
      - tense in {"Past", "Present"}
    """
    narrative_only = _QUOTED_SPAN_RE.sub(" ", text).strip()
    target_text = narrative_only if narrative_only else text
    doc = nlp(target_text)

    first_count = 0
    third_count = 0
    past_count = 0
    present_count = 0

    for token in doc:
        lower = token.lower_
        if token.pos_ == "PRON":
            if lower in FIRST_PERSON_PRONOUNS:
                first_count += 1
            elif lower in THIRD_PERSON_PRONOUNS:
                third_count += 1

        if token.tag_ == "VBD":
            past_count += 1
        elif token.tag_ in ("VBP", "VBZ"):
            present_count += 1

    pov = "1st Person" if (first_count > third_count and first_count >= 1) else "3rd Person"
    tense = "Present" if present_count > past_count else "Past"
    return pov, tense


def is_grammatically_robust(text: str, nlp: Any) -> bool:
    """Ensure a paragraph has complete finite clauses (from notebook Cell 06)."""
    if text.startswith(('"', "'", "\u201c")):
        return False

    doc = nlp(text)
    sentences = [sent for sent in doc.sents if len(sent.text.strip()) > 12]
    if len(sentences) < 2:
        return False

    valid_sentences = 0
    for sent in sentences:
        has_root_verb = any(
            t.pos_ == "VERB" and t.dep_ == "ROOT" and t.morph.get("VerbForm") != ["Inf"]
            for t in sent
        )
        has_subject = any(t.dep_ in ("nsubj", "nsubjpass", "csubj") for t in sent)
        if has_root_verb and has_subject:
            valid_sentences += 1

    return (valid_sentences / len(sentences)) >= 0.70


def extract_rare_anchors(
    text: str,
    nlp: Any,
    max_zipf: float = MAX_ZIPF_SCORE,
) -> List[Tuple[str, float]]:
    """Extract low-Zipf lexical anchors from a passage (from notebook Cell 06)."""
    _require_dep(zipf_frequency, "wordfreq", "pip install wordfreq")
    doc = nlp(text)
    anchors: List[Tuple[str, float]] = []
    for token in doc:
        if token.is_stop or token.is_punct or len(token.text) < 4:
            continue
        if token.pos_ in ("ADJ", "NOUN", "VERB"):
            score = zipf_frequency(token.lemma_.lower(), "en")
            if "-" in token.text or (0.1 < score <= max_zipf):
                anchors.append((token.text, score))
    return anchors


# -----------------------------------------------------------------------------
# Repository Cloning & Passage Extraction (from notebook Cell 06)
# -----------------------------------------------------------------------------
def clone_repo(name: str, url: str, repos_dir: Path) -> Path:
    """Shallow blobless clone of a Standard Ebooks repository."""
    repos_dir.mkdir(parents=True, exist_ok=True)
    p = repos_dir / name
    if not p.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", url, str(p)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return p


def extract_passages_from_repo(repo_path: Path, nlp: Any) -> List[str]:
    """Extract 40-160 word standalone, stitched, or windowed non-dialogue passages."""
    _require_dep(BeautifulSoup, "beautifulsoup4", "pip install beautifulsoup4 lxml")
    if XMLParsedAsHTMLWarning is not None:
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

    src_dir = repo_path / "src"
    if not src_dir.exists():
        src_dir = repo_path

    xhtml_files = sorted(src_dir.rglob("*.xhtml"))
    passages: List[str] = []

    skip_names = ("toc", "colophon", "titlepage", "imprint", "halftitle", "uncopyright")
    for fpath in xhtml_files:
        fname = fpath.name.lower()
        if any(skip in fname for skip in skip_names):
            continue

        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f.read(), "lxml-xml")

        raw_paras: List[str] = []
        for p in soup.find_all("p"):
            if (
                p.find_parent(["header", "footer", "blockquote"])
                or p.get("epub:type") in ("footnote", "epigraph")
            ):
                continue

            txt = re.sub(r"\s+", " ", p.get_text()).strip()
            if not txt.startswith(('"', "'", "\u201c", "\u2014")) and len(txt.split()) >= 12:
                raw_paras.append(txt)

        i = 0
        while i < len(raw_paras):
            curr = raw_paras[i]
            words = len(curr.split())

            # Case 1: Standalone sweet spot (40 to 160 words)
            if 40 <= words <= 160 and is_grammatically_robust(curr, nlp):
                passages.append(curr)
                i += 1
                continue

            # Case 2: Brief (<40 words) -> try stitching with the next paragraph
            if words < 40 and i + 1 < len(raw_paras):
                combined = curr + " " + raw_paras[i + 1]
                comb_words = len(combined.split())
                if 40 <= comb_words <= 160 and is_grammatically_robust(combined, nlp):
                    passages.append(combined)
                    i += 2
                    continue

            # Case 3: Long (>160 words) -> extract cohesive 3-sentence window
            if words > 160:
                doc = nlp(curr)
                sents = [s.text.strip() for s in doc.sents]
                if len(sents) >= 3:
                    chunk = " ".join(sents[:3])
                    chunk_words = len(chunk.split())
                    if 40 <= chunk_words <= 150 and is_grammatically_robust(chunk, nlp):
                        passages.append(chunk)

            i += 1

    return passages


# -----------------------------------------------------------------------------
# Asynchronous Gemini Harvesting (v3)
# -----------------------------------------------------------------------------
async def process_candidate(
    client: Any,
    semaphore: asyncio.Semaphore,
    prose: str,
    anchors: List[str],
    author: str,
    nlp: Any,
    model_id: str = MODEL_ID,
) -> Optional[Dict[str, str]]:
    """Scrub source prose, classify POV/tense read-only, and synthesize a v3 DPO pair."""
    _require_dep(genai_types, "google-genai", 'pip install "google-genai[aiohttp]"')
    _require_dep(BaseModel, "pydantic", "pip install pydantic")

    scrubbed_prose = scrub_entities(prose)
    pov, tense = detect_pov_and_tense(scrubbed_prose, nlp)

    user_prompt = (
        f"Author Style: {author}\n"
        f"Detected POV: {pov}\n"
        f"Detected Tense: {tense}\n\n"
        f"Master Excerpt (already scrubbed of proper character names):\n"
        f'"{scrubbed_prose}"\n\n'
        f"Rare anchors that must be retained in 'chosen' and omitted/diluted in 'ai_draft' and 'rejected':\n"
        f"{', '.join(anchors)}\n\n"
        f"Output strictly valid JSON conforming to the schema."
    )

    async with semaphore:
        for attempt in range(1, 4):
            try:
                res = await client.aio.models.generate_content(
                    model=model_id,
                    contents=user_prompt,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.25,
                        response_mime_type="application/json",
                        response_schema=RewriteDPOPair,
                    ),
                )
                data = json.loads(res.text)

                ai_draft = scrub_entities(data["ai_draft"].strip())
                chosen = scrub_entities(data["chosen"].strip())
                rejected = scrub_entities(data["rejected"].strip())

                return {
                    "prompt": format_rewrite_prompt(author, pov, tense, ai_draft),
                    "chosen": chosen,
                    "rejected": rejected,
                    "author": author,
                    "pov": pov,
                    "tense": tense,
                }
            except Exception:
                await asyncio.sleep(1.5 ** attempt)
        return None


def check_sample_counts(workdir: Path, total_examples: int, nlp: Any) -> None:
    """Verify each Standard Ebooks repository meets its Hamilton-Hare quota."""
    repos_dir = workdir / "repos"
    quotas = compute_integer_quotas(AUTHOR_PERCENTAGES, total_examples)
    print(f"Targeting TOTAL_EXAMPLES = {total_examples}:\n")

    for repo_name, url in REPOSITORIES.items():
        r_path = clone_repo(repo_name, url, repos_dir)
        passages = extract_passages_from_repo(r_path, nlp)
        valid_count = sum(1 for p in passages if len(extract_rare_anchors(p, nlp)) >= 1)
        needed = quotas[repo_name]
        status = "OK" if valid_count >= needed else f"DEFICIT (-{needed - valid_count})"
        print(
            f"  - {repo_name:<30}: Available {valid_count:>4} | Needed {needed:>4} -> {status}"
        )


def inspect_random_samples(path: Path, n: int = 3, seed: Optional[int] = None) -> None:
    """Print random records from a harvested v3 JSONL dataset (from notebook Cell 10)."""
    if not path.exists():
        print(f"File not found: {path}")
        return

    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    total = len(lines)
    print(f"Total dataset entries: {total}")
    if total == 0:
        return

    rng = random.Random(seed)
    indices = rng.sample(range(total), min(n, total))

    for idx, sample_idx in enumerate(indices, 1):
        record = json.loads(lines[sample_idx])
        print("\n" + "=" * 80)
        print(
            f"SAMPLE {idx} (Index {sample_idx}) | "
            f"author={record.get('author', '?')} | "
            f"pov={record.get('pov', '?')} | "
            f"tense={record.get('tense', '?')}"
        )
        print("=" * 80)

        print("\n[PROMPT]")
        print(record.get("prompt", "").strip())

        print("\n" + "-" * 40)
        print("[CHOSEN (Target Prose)]")
        print(record.get("chosen", "").strip())

        print("\n" + "-" * 40)
        print("[REJECTED (Assistant Slop)]")
        print(record.get("rejected", "").strip())
        print("=" * 80 + "\n")


async def run_pipeline(
    workdir: Path,
    output_file: Path,
    total_examples: int = TOTAL_EXAMPLES,
    max_concurrency: int = MAX_CONCURRENCY,
    model_id: str = MODEL_ID,
    seed: int = 42,
    max_zipf: float = MAX_ZIPF_SCORE,
) -> Path:
    """Run the full single-pass v3 harvesting pipeline and write JSONL output."""
    _require_dep(genai, "google-genai", 'pip install "google-genai[aiohttp]"')
    _require_dep(BaseModel, "pydantic", "pip install pydantic")

    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    workdir.mkdir(parents=True, exist_ok=True)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    repos_dir = workdir / "repos"

    nlp = load_spacy_model()
    client = genai.Client()
    semaphore = asyncio.Semaphore(max_concurrency)
    rng = random.Random(seed)

    quotas = compute_integer_quotas(AUTHOR_PERCENTAGES, total_examples)
    selected_pool: List[Tuple[str, List[str], str]] = []

    print(f"Targeting TOTAL_EXAMPLES = {total_examples} across weighted repositories:")
    for repo, count in quotas.items():
        pct = AUTHOR_PERCENTAGES[repo]
        print(f"  - {repo:<28}: {pct:>5.1f}% -> {count:>4} pairs")
    print("-" * 60)

    print("Cloning repositories and extracting grammatically robust candidates...")
    for repo_name, url in REPOSITORIES.items():
        target_count = quotas[repo_name]
        author = REPO_AUTHORS[repo_name]
        r_path = clone_repo(repo_name, url, repos_dir)
        passages = extract_passages_from_repo(r_path, nlp)

        valid_for_repo: List[Tuple[str, List[str], str]] = []
        for p in passages:
            anchors = extract_rare_anchors(p, nlp, max_zipf=max_zipf)
            if len(anchors) >= 1:
                valid_for_repo.append((p, [a[0] for a in anchors[:6]], author))

        rng.shuffle(valid_for_repo)
        if len(valid_for_repo) < target_count:
            print(
                f"  Warning: {repo_name} extracted only {len(valid_for_repo)} valid passages "
                f"(needed {target_count}). Using all available."
            )
            allocated = valid_for_repo
        else:
            allocated = valid_for_repo[:target_count]

        selected_pool.extend(allocated)
        print(
            f"  OK {repo_name:<28}: extracted {len(valid_for_repo):>4} | allocated {len(allocated):>4}"
        )

    rng.shuffle(selected_pool)
    print(f"\nFinal randomized queue: {len(selected_pool)} items")
    print(f"Dispatching to {model_id} under concurrency {max_concurrency}...")

    tasks = [
        process_candidate(client, semaphore, prose, anchors, author, nlp, model_id=model_id)
        for prose, anchors, author in selected_pool
    ]

    iterator = (
        async_tqdm.as_completed(tasks, total=len(tasks), desc="Harvesting v3 Pairs")
        if async_tqdm is not None
        else asyncio.as_completed(tasks)
    )

    saved_count = 0
    with open(output_file, "w", encoding="utf-8") as f:
        for coro in iterator:
            result = await coro
            if result:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                saved_count += 1

    print(f"\nDone. Saved {saved_count} quota-weighted v3 pairs to: {output_file}")
    return output_file


# -----------------------------------------------------------------------------
# CLI Entrypoint
# -----------------------------------------------------------------------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-pass v3 literary prose rewrite / de-slopper dataset harvester."
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("data"),
        help="Working directory for cloned repos and default output (default: data).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path (default: <workdir>/dpo_lit_rewrite_v3.jsonl).",
    )
    parser.add_argument(
        "--total-examples",
        type=int,
        default=TOTAL_EXAMPLES,
        help=f"Total target pairs across all repos (default: {TOTAL_EXAMPLES}).",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=MAX_CONCURRENCY,
        help=f"Maximum concurrent Gemini API calls (default: {MAX_CONCURRENCY}).",
    )
    parser.add_argument(
        "--max-zipf",
        type=float,
        default=MAX_ZIPF_SCORE,
        help=f"Maximum Zipf score for rare lexical anchors (default: {MAX_ZIPF_SCORE}).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=MODEL_ID,
        help=f"Gemini model ID for pair synthesis (default: {MODEL_ID}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for candidate sampling and shuffling (default: 42).",
    )
    parser.add_argument(
        "--check-counts",
        action="store_true",
        help="Only clone repos and report available vs. quota passage counts.",
    )
    parser.add_argument(
        "--inspect",
        type=int,
        default=None,
        metavar="N",
        help="Inspect N random examples from --output (or default output path) and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    output_file = args.output or (args.workdir / "dpo_lit_rewrite_v3.jsonl")

    if args.inspect is not None:
        inspect_random_samples(output_file, n=args.inspect, seed=args.seed)
        return 0

    if args.check_counts:
        nlp = load_spacy_model()
        check_sample_counts(args.workdir, args.total_examples, nlp)
        return 0

    asyncio.run(
        run_pipeline(
            workdir=args.workdir,
            output_file=output_file,
            total_examples=args.total_examples,
            max_concurrency=args.max_concurrency,
            model_id=args.model_id,
            seed=args.seed,
            max_zipf=args.max_zipf,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
