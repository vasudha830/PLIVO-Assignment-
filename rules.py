import re
from typing import List
from rapidfuzz import process, fuzz

# --- EMAIL NORMALIZATION ---
EMAIL_TOKEN_PATTERNS = [(re.compile(p, re.I), r) for p, r in [
    (r'\b\(?(at|@|at the rate|rate)\)?\b', '@'),
    (r'\b(dot|point)\b', '.'),
    (r'\s*@\s*', '@'),
    (r'\s*\.\s*', '.'),
    (r'\s*(dotcom|dot co m|dotcom)\s*', '.com'),
]]


def collapse_spelled_letters(s: str) -> str:
    # Collapse sequences like 'g m a i l' -> 'gmail'
    tokens = s.split()
    out = []
    i = 0
    while i < len(tokens):
        seq = []
        while i < len(tokens) and len(tokens[i]) == 1:
            seq.append(tokens[i])
            i += 1
        if len(seq) >= 3:  # join long letter sequences
            out.append(''.join(seq))
        elif seq:
            out.extend(seq)
        else:
            out.append(tokens[i])
            i += 1
    return ' '.join(out)

def normalize_email_tokens(s: str) -> str:
    s2 = collapse_spelled_letters(s)
    for pat, rep in EMAIL_TOKEN_PATTERNS:
        s2 = pat.sub(rep, s2)

    # Fix spaces inside emails
    s2 = re.sub(r'\s*([@\.])\s*', r'\1', s2)
    # Lowercase email tokens for consistency
    s2 = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
                lambda m: m.group(0).lower(), s2)
    return s2


# --- NUMERIC NORMALIZATION ---
NUM_WORD = {
    'zero': '0', 'oh': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
    'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9'
}

def words_to_digits(seq: List[str]) -> str:
    out = []
    i = 0
    while i < len(seq):
        tok = seq[i].lower()
        if tok in ('double', 'triple') and i + 1 < len(seq):
            times = 2 if tok == 'double' else 3
            nxt = seq[i + 1].lower()
            if nxt in NUM_WORD:
                out.append(NUM_WORD[nxt] * times)
                i += 2
                continue
        if tok in NUM_WORD:
            out.append(NUM_WORD[tok])
            i += 1
        else:
            i += 1
    return ''.join(out)

def normalize_numbers_spoken(s: str) -> str:
    tokens = s.split()
    digits = []
    for tok in tokens:
        tok_l = tok.lower()
        if tok_l in NUM_WORD:
            digits.append(NUM_WORD[tok_l])
        elif tok_l == "double" and digits:
            digits[-1] = digits[-1] * 2
        elif tok_l == "triple" and digits:
            digits[-1] = digits[-1] * 3
        else:
            digits.append(tok)
    s2 = ' '.join(digits)
    s2 = re.sub(r'(\d\s+){3,}\d', lambda m: m.group(0).replace(' ', ''), s2)
    return s2


# --- CURRENCY NORMALIZATION ---
def normalize_currency(s: str) -> str:
    s = re.sub(r'\brupees?\b', '₹', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(inr|rs\.?|rupee)\b', '₹', s, flags=re.IGNORECASE)
    # Indian grouping
    def indian_group(num):
        x = str(num)
        if len(x) <= 3:
            return x
        last3 = x[-3:]
        rest = x[:-3]
        parts = []
        while len(rest) > 2:
            parts.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.insert(0, rest)
        return ','.join(parts + [last3])
    def repl(m):
        raw = re.sub('[^0-9]', '', m.group(0))
        if not raw:
            return m.group(0)
        return '₹' + indian_group(int(raw))
    s = re.sub(r'₹\s*[0-9][0-9,\.]*', repl, s)
    return s


# --- NAME CORRECTION USING FUZZY MATCH ---
def correct_names_with_lexicon(s: str, names_lex: List[str], threshold: int = 88) -> str:
    tokens = s.split()
    out = []
    for t in tokens:
        if len(t) > 2:  # skip single letters
            best = process.extractOne(t, names_lex, scorer=fuzz.ratio, score_cutoff=threshold)
            if best:
                out.append(best[0])
                continue
        out.append(t)

    return ' '.join(out)


# --- CANDIDATE GENERATION PIPELINE ---
def generate_candidates(text: str, names_lex: List[str]) -> List[str]:
    cands = set()
    base = text.strip()

    # 1️⃣ Base normalization: email + numbers + currency
    t1 = normalize_currency(normalize_numbers_spoken(normalize_email_tokens(base)))
    cands.add(t1)

    # 2️⃣ Add fuzzy-corrected name version (applied once only)
    t2 = correct_names_with_lexicon(t1, names_lex)
    cands.add(t2)

    # 3️⃣ Add lightweight punctuation restoration
    t3 = re.sub(r'\s*([,\.!?])\s*', r'\1 ', base)
    cands.add(t3.strip())

    # Always include original text
    cands.add(base)

    out = list(cands)
    # Keep only 3 shortest/cleanest candidates
    out = sorted(out, key=lambda x: len(x))[:3]
    return out
