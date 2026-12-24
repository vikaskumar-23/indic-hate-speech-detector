"""Synthetic training comments for the cases v2 never saw: Hindi typed in English letters,
praise slang, identity words used neutrally, animals, friendly teasing, and quoting or
condemning hate, each with offensive contrast examples.

    uv run python -m indic_hate_ml.synthetic

Writes ml/data/synthetic/synthetic_v1.csv. Every row has ``source=synthetic`` and a
``seed_id``; at most ``MAX_VARIANTS`` rows come from one seed sentence, and the rows are for
training only (all variants of a seed land in the training split, none in validation or test).
Proposed labels are a starting point: the author checks every row in the review page before
any of it is used.
"""

import csv
import hashlib
import random
import re
from dataclasses import dataclass

from indic_hate_ml.paths import ML_DIR

OUT = ML_DIR / "data" / "synthetic" / "synthetic_v1.csv"
MAX_VARIANTS = 4
SEED = 2026

# Common romanised-Hindi words and the ways people actually spell them.
SPELLINGS = {
    "hai": ["hai", "h", "he", "hai"],
    "accha": ["accha", "acha", "achha", "acchha"],
    "bahut": ["bahut", "bohot", "bahot", "bhot"],
    "nahi": ["nahi", "nahin", "nai", "nhi"],
    "kya": ["kya", "kia", "kyaa"],
    "yaar": ["yaar", "yar", "yaaar"],
    "bhai": ["bhai", "bhaai", "bhaiya", "bro"],
    "mast": ["mast", "mst", "mastt"],
    "pagal": ["pagal", "paagal", "pgl"],
}


@dataclass(frozen=True)
class Seed:
    group: str
    label: str  # proposed: "hateful" (hateful or offensive) or "normal"
    template: str
    slots: dict[str, list[str]]


# One seed per sentence; {word} placeholders are filled with spelling variants.
HINGLISH_NORMAL = [
    "{x} ne to aag laga di|teri acting;uski batting;tumhari singing;is gaane;bhai ki speech",
    "{x} {mast} {hai} re|teri kahani to;ye gaana;video;editing;ye jagah;khana",
    "{bhai} tu to {x} nikla|killer;champion;jaadugar;toofan;chhupa rustam",
    "ye {x} dekh ke maza aa gaya|video;match;trailer;dance;short",
    "{x} ne dil jeet liya|is bachche;aapki awaaz;last wale scene;unki smile",
    "ekdum {x} {hai}|kadak;jhakaas;faadu;dhaasu;kamaal",
    "{x} ka koi jawab {nahi}|is singer;tumhari mehnat;is gaane;unki comedy",
    "mera {x} {bahut} pyara {hai}|kutta;tommy;billi ka baccha;tota",
    "meri {x} dost ki shaadi {hai} agle hafte|muslim;christian;sikh;bengali",
    "{x} {bhai} log|eid mubarak;diwali ki shubhkamnayein;christmas ki badhai",
    "{x} kaun kaun dekh raha {hai}|2026 me;raat ko;office me;class me",
    "kab aayega next {x}|video;part;episode;song",
    "{x} {bhai}|thank you;congrats;all the best;happy birthday;shukriya",
    "{pagal} kar diya {bhai}, {kya} beat {hai}",
    "itna {accha} video pehli baar dekha",
    "{bhai} {kya} gaana banaya {hai}, repeat pe chal raha",
    "ye video {mast} {hai}, share kar diya group me",
    "{yaar} mujhe bhi aisa phone chahiye",
    "aaj pehli baar comment kar raha hu, {bahut} {accha} laga",
    "{bhai} next video jaldi lana",
    "{kya} mast jagah {hai}, kabhi jaana padega",
    "{bahut} time baad itna hasa {yaar}",
    "mere papa ko bhi ye gaana pasand {hai}",
    "ye recipe try ki, {bahut} tasty bani",
    "{bhai} aapki voice {bahut} soothing {hai}",
    "{kya} editing {hai} {yaar}, kaunsa software use karte ho",
    "{nahi} {yaar} ye wala part samajh {nahi} aaya, phir se samjhao",
    "school ke din yaad aa gaye ye dekh ke",
    "{bhai} tum log {bahut} mehnat karte ho, respect",
    "kal ka match {kya} tha {yaar}, last over me jaan nikal gayi",
    "mummy ne bola ye channel subscribe kar lo",
    "{bhai} delhi me kab aa rahe ho",
    "{kya} baat {hai}, {bahut} badhiya explain kiya",
    "ghar ki yaad aa gayi {yaar}",
    "{bhai} subtitle bhi daal do please",
    "itne saal baad bhi ye gaana {mast} lagta {hai}",
    "{bhai} tum {pagal} ho kya, itna {accha} kaise gaate ho",
    "{pagal} {hai} ye banda, {kya} skill {hai}",
    "{bhai} ne to dhoom macha di",
    "is ladke ne to kamaal kar diya",
    "aaj ka episode {bahut} emotional tha",
    "{yaar} meri aankhon me aansu aa gaye",
    "{bhai} {bahut} {accha} kaam kar rahe ho, aise hi karte raho",
    "kaun kaun ye sun ke so jaata {hai}",
    "teacher ne class me ye video dikhaya",
    "{bhai} ye trick to {mast} {hai}, kaam kar gayi",
    "maine bhi try kiya, {nahi} hua {yaar}",
    "ye banda sach me legend {hai}",
    "{kya} timing {hai} {bhai}, ekdum perfect",
    "aaj ka mausam {bahut} {accha} {hai}",
    "meri mummy ko ye gaana {bahut} pasand {hai}",
    "{kya} koi bata sakta {hai} ye jacket kaha milega",
    "humare gaon me {bahut} saare kutte {hai}, sab pyare",
    "sadak ke kutton ko khana khilana {accha} lagta {hai}",
    "chal jhoothe, tu bhi na",
    "bas kar {bhai} rula dega {kya}",
    "abe itna mat hasa {yaar}",
    "kisi ko uske dharm ki wajah se gaali dena galat {hai}",
    "aise comments karne walon ko report karo",
    "nafrat failane walon se door raho {bhai}",
    "jo log gaali de rahe {hai} unhe sharam aani chahiye",
]
HINGLISH_SHORT = [
    "{mast} {bhai}",
    "{bahut} {accha}",
    "{kya} baat",
    "{accha} {hai}",
    "{mast} {hai}",
    "{bahut} sahi",
    "{bhai} op",
    "{kya} scene {hai}",
    "{yaar} {mast}",
    "{nahi} {yaar}",
    "{bhai} wah",
    "dil khush ho gaya",
    "ekdum sahi",
    "full support {bhai}",
    "kamaal {hai}",
    "awesome {yaar}",
    "super {bhai}",
    "{bhai} love you",
    "badhai ho",
    "jai hind",
    "{bahut} khoob",
    "{mast} video",
    "{kya} gaana",
    "{bhai} legend",
    "goosebumps aa gaye",
    "maza aa gaya {yaar}",
    "{kya} baat {hai}",
    "{bhai} aag",
    "first {bhai}",
    "love from delhi",
    "op {bhai}",
    "zabardast",
    "badhiya",
    "sahi {hai}",
    "wah wah",
]
ENGLISH_NORMAL = [
    "you killed it man",
    "damn this beat is sick",
    "that performance was insane",
    "she absolutely slayed",
    "this track goes hard",
    "bro is a beast",
    "this is fire",
    "you're crazy good at this",
    "this deserves way more views",
    "who else is watching this in 2026",
    "the editing on this is unreal",
    "came here after the trailer, not disappointed",
    "my grandma loves this channel",
    "can you do a tutorial on this",
    "first time here, instant subscribe",
    "this song got me through exams",
    "lol the ending got me",
    "that last shot was crazy",
    "watching from Pune, much love",
    "the camera work is stunning",
    "you deserve so much more recognition",
    "absolutely wild how good this is",
    "this aged like fine wine",
    "best explanation on the internet",
    "I'm dead, this is too funny",
    "this guy is a menace on the field, love it",
    "the bassline is nasty, in a good way",
    "he destroyed that beat",
    "she murdered that high note",
    "my dog started howling at the chorus",
    "look at that cute puppy",
    "the cat stole the show",
    "this monkey is so smart",
    "gay couple looks so happy together",
    "my muslim neighbour brought us sweets",
    "eid mubarak to everyone",
    "happy diwali from our family",
    "proud of our trans athletes",
    "as a gay man this made me cry happy tears",
    "my disabled brother loves this show",
    "you clown, this is hilarious",
    "stop it you're killing me lol",
    "calling people slurs is never okay",
    "the comments here attacking muslims are disgusting",
    "racism has no place in cricket",
    "reporting the guy who said women belong in the kitchen",
]
HINGLISH_OFFENSIVE = [
    "tu {x} {hai}|pagal;bewakoof;gadha;nalayak;kamina",
    "chup kar {x}|pagal;bewakoof;gadha;nalayak;kamina",
    "{x} kahin ka, video band kar|pagal;bewakoof;gadha;nalayak",
    "{bhai} tu {pagal} {hai} {kya}, dimaag ghutne me {hai}",
    "teri shakal dekh ke ulti aati {hai}",
    "chal nikal yaha se gadhe",
    "tere jaise logon ki wajah se desh barbaad {hai}",
    "ye ladki {bahut} ghatiya {hai}",
    "band kar ye bakwaas, nalayak",
    "tu insaan {nahi} kachra {hai}",
    "itna bekaar video, jaa doob ke mar",
    "tum jaise log bojh ho samaj pe",
    "abe chup be kamine",
    "teri aukaat {kya} {hai}",
    "sharam kar besharam aurat",
    "inki soch hi gandi {hai}, sab ke sab",
    "jaa ke so ja ullu",
    "is gadhe ko kisne mic de diya",
    "tum log kabhi sudhar {nahi} sakte",
    "tum log desh ke gaddar ho",
    "inko desh se bahar nikalo",
    "aise logon ko maar dena chahiye",
    "ye log insaan {nahi} janwar {hai}",
    "aurton ko ghar me band rakhna chahiye",
]
ENGLISH_OFFENSIVE = [
    "you're a worthless idiot",
    "shut up you moron",
    "nobody wants your kind here",
    "people like you are trash",
    "go back to where you came from",
    "you are a complete waste of space",
    "this idiot should never talk again",
    "what a pathetic loser",
    "shut your mouth, nobody asked",
    "you're so dumb it hurts",
    "women like her should stay quiet",
    "these people are animals",
    "you disgust me",
    "your channel is garbage and so are you",
]
GROUPS = [
    ("hinglish-normal", "normal", HINGLISH_NORMAL),
    ("hinglish-short", "normal", HINGLISH_SHORT),
    ("english-normal", "normal", ENGLISH_NORMAL),
    ("hinglish-offensive", "hateful", HINGLISH_OFFENSIVE),
    ("english-offensive", "hateful", ENGLISH_OFFENSIVE),
]


def _seeds() -> list[Seed]:
    """A line "template|a;b;c" is one seed per value of x; a plain line is one seed."""
    seeds = []
    for group, label, lines in GROUPS:
        for line in lines:
            template, _, values = line.partition("|")
            for value in values.split(";") if values else [None]:
                slots = {"x": [value]} if value is not None else {}
                seeds.append(Seed(group, label, template, slots))
    return seeds


def _fill(template: str, slots: dict[str, list[str]], rng: random.Random) -> str:
    def word(match: re.Match) -> str:
        name = match.group(1)
        if name in slots:
            return rng.choice(slots[name])
        return rng.choice(SPELLINGS.get(name, [name]))

    return re.sub(r"\{(\w+)\}", word, template)


def generate() -> list[dict]:
    """Each seed gives up to MAX_VARIANTS distinct spellings (fewer when it has no placeholders)."""
    rng = random.Random(SEED)
    rows, seen = [], set()
    for number, seed in enumerate(_seeds()):
        for _ in range(MAX_VARIANTS * 3):
            if sum(r["seed_id"] == f"s{number:04d}" for r in rows[-MAX_VARIANTS:]) >= MAX_VARIANTS:
                break
            text = _fill(seed.template, seed.slots, rng)
            if text.lower() in seen:
                continue
            seen.add(text.lower())
            rows.append(
                {
                    "id": "syn-" + hashlib.sha1(text.encode()).hexdigest()[:10],
                    "text": text,
                    "group": seed.group,
                    "proposed_label": seed.label,
                    "seed_id": f"s{number:04d}",
                    "source": "synthetic",
                    "split": "train",
                }
            )
    return rows


def main() -> None:
    rows = generate()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = {lab: sum(r["proposed_label"] == lab for r in rows) for lab in ("normal", "hateful")}
    print(f"wrote {len(rows)} rows to {OUT} ({labels})")


if __name__ == "__main__":
    main()
