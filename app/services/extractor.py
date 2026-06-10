"""
Field Extractor — pulls discovery field values out of free-text user messages.

Two modes:
  - first_pass:  no pending question — extract whatever is confidently said
                 ("семьёй на 10 дней в Италию, бюджет 5к" → 4 fields).
  - answer_mode: when the orchestrator just asked about a specific field,
                 the message is interpreted as an answer to that field.

Lives outside AIOrchestrator so it can be:
  - exercised from tests directly,
  - run synchronously before any LLM round-trip to populate the UI fast,
  - shared between the rule-based fallback and the streaming chat path.

Determinism is the point: this module never calls an LLM. All extraction is
pattern-based with strong-signal gates so a stray "11" in a duration message
doesn't accidentally become the budget.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from app.services.discovery_schema import DISCOVERY_STR_FIELDS


# ─────────────────────────────────────────────────────────────────────────────
# Country name index
#
# Russian declensions + English common forms. Order matters slightly: longer
# stems before shorter ones to avoid prefix collisions ("ботсван" vs "ботс").
# ─────────────────────────────────────────────────────────────────────────────

_COUNTRY_STEMS: list[tuple[str, str]] = [
    # ── Europe ──────────────────────────────────────────────────────────
    ("итали", "Italy"), ("испани", "Spain"), ("франци", "France"),
    ("португали", "Portugal"), ("гречи", "Greece"), ("греци", "Greece"),
    ("хорвати", "Croatia"), ("германи", "Germany"), ("нидерланд", "Netherlands"),
    ("польш", "Poland"), ("черногори", "Montenegro"), ("турци", "Turkey"),
    ("австри", "Austria"), ("швейцари", "Switzerland"), ("бельги", "Belgium"),
    ("чехи", "Czech Republic"), ("венгри", "Hungary"), ("румыни", "Romania"),
    ("болгари", "Bulgaria"), ("сербии", "Serbia"), ("сербию", "Serbia"),
    ("словени", "Slovenia"), ("словаки", "Slovakia"), ("финлянди", "Finland"),
    ("швеци", "Sweden"), ("норвеги", "Norway"), ("дании", "Denmark"),
    ("данию", "Denmark"), ("исланди", "Iceland"), ("ирланди", "Ireland"),
    ("кипр", "Cyprus"), ("мальт", "Malta"), ("эстони", "Estonia"),
    ("латви", "Latvia"), ("литв", "Lithuania"), ("беларус", "Belarus"),
    ("украин", "Ukraine"), ("грузи", "Georgia"), ("армени", "Armenia"),
    ("азербайджан", "Azerbaijan"), ("молдов", "Moldova"),
    # ── Asia ────────────────────────────────────────────────────────────
    ("таиланд", "Thailand"), ("индонези", "Indonesia"), ("вьетнам", "Vietnam"),
    ("японии", "Japan"), ("японию", "Japan"), ("японя", "Japan"),
    ("китай", "China"), ("китае", "China"), ("китаю", "China"),
    ("индии", "India"), ("индию", "India"), ("бали", "Indonesia"),
    ("сингапур", "Singapore"), ("малайзи", "Malaysia"), ("филиппин", "Philippines"),
    ("камбодж", "Cambodia"), ("мьянм", "Myanmar"), ("шри-ланк", "Sri Lanka"),
    ("шриланк", "Sri Lanka"), ("непал", "Nepal"), ("бутан", "Bhutan"),
    ("монголи", "Mongolia"), ("корей", "South Korea"), ("корею", "South Korea"),
    ("тайван", "Taiwan"), ("гонконг", "Hong Kong"), ("макао", "Macao"),
    ("израил", "Israel"), ("иордани", "Jordan"), ("ливан", "Lebanon"),
    ("оаэ", "UAE"), ("дубай", "UAE"), ("абу-даби", "UAE"),
    ("катар", "Qatar"), ("кувейт", "Kuwait"), ("бахрейн", "Bahrain"),
    ("оман", "Oman"), ("саудовск", "Saudi Arabia"),
    ("узбекистан", "Uzbekistan"), ("казахстан", "Kazakhstan"),
    ("кыргызстан", "Kyrgyzstan"), ("таджикистан", "Tajikistan"),
    # ── Africa ──────────────────────────────────────────────────────────
    ("кени", "Kenya"), ("египт", "Egypt"), ("марокк", "Morocco"),
    ("тунис", "Tunisia"), ("танзани", "Tanzania"), ("занзибар", "Tanzania"),
    ("намибии", "Namibia"), ("намибию", "Namibia"),
    ("ботсван", "Botswana"), ("зимбабв", "Zimbabwe"), ("замби", "Zambia"),
    ("угандии", "Uganda"), ("угандию", "Uganda"), ("руанд", "Rwanda"),
    ("эфиопии", "Ethiopia"), ("эфиопию", "Ethiopia"),
    ("сенегал", "Senegal"), ("ганы", "Ghana"), ("гану", "Ghana"),
    ("нигери", "Nigeria"), ("мадагаскар", "Madagascar"),
    ("маврики", "Mauritius"), ("сейшел", "Seychelles"),
    ("южн", "South Africa"),  # matches "Южная Африка"
    # ── Americas ────────────────────────────────────────────────────────
    ("мексик", "Mexico"), ("куб", "Cuba"), ("аргентин", "Argentina"),
    ("бразили", "Brazil"), ("чили", "Chile"), ("перу", "Peru"),
    ("колумби", "Colombia"), ("венесуэл", "Venezuela"), ("эквадор", "Ecuador"),
    ("боливии", "Bolivia"), ("боливию", "Bolivia"), ("уругвай", "Uruguay"),
    ("парагвай", "Paraguay"), ("панам", "Panama"), ("коста-рик", "Costa Rica"),
    ("костарик", "Costa Rica"), ("гватемал", "Guatemala"), ("канад", "Canada"),
    ("сша", "USA"), ("америк", "USA"), ("флорид", "USA"), ("нью-йорк", "USA"),
    ("доминикан", "Dominican Republic"), ("ямайк", "Jamaica"), ("барбадос", "Barbados"),
    # ── Oceania ─────────────────────────────────────────────────────────
    ("австрали", "Australia"), ("новой зеланд", "New Zealand"), ("новозеланд", "New Zealand"),
    ("папуа", "Papua New Guinea"), ("фиджи", "Fiji"), ("мальдив", "Maldives"),
    # ── English names ────────────────────────────────────────────────────
    ("italy", "Italy"), ("spain", "Spain"), ("france", "France"),
    ("portugal", "Portugal"), ("greece", "Greece"), ("croatia", "Croatia"),
    ("germany", "Germany"), ("kenya", "Kenya"), ("egypt", "Egypt"),
    ("morocco", "Morocco"), ("thailand", "Thailand"), ("japan", "Japan"),
    ("china", "China"), ("india", "India"), ("turkey", "Turkey"),
    ("mexico", "Mexico"), ("brazil", "Brazil"), ("australia", "Australia"),
    ("maldives", "Maldives"), ("bali", "Indonesia"), ("dubai", "UAE"),
]

# Words that look like destinations to the regex heuristic but aren't
# countries (continents, regions, question words, navigation verbs). Without
# this guard, "хочу в Африку" gets accepted as destination_country="Африку"
# and the user can never proceed because no real country is set.
_NON_COUNTRY_WORDS: frozenset[str] = frozenset({
    # Continents / large regions (all common Russian declensions)
    "африка", "африку", "африке", "африки", "африкой",
    "европа", "европу", "европе", "европы", "европой",
    "азия", "азию", "азии", "азией",
    "антарктида", "антарктику", "антарктики",
    "скандинавия", "скандинавию", "скандинавии",
    "балканы", "балканах", "карибы", "карибах",
    # Generic
    "куда", "когда", "сколько", "что", "как", "зачем",
    "поездка", "путешествие", "тур",
    # Activities / amenities — "на пляже" / "на море" / "в горы" trips
    # should NOT set destination_country. Vibe handlers pick these up instead.
    "пляж", "пляже", "пляжа", "пляжи", "пляжах",
    "море", "моря", "морю", "морем",
    "горы", "горах", "горам", "горами",
    "природа", "природу", "природе",
    "город", "городе", "городу", "городом",
    # Quantifiers / nouns that the heuristic regex sometimes catches as
    # destinations. "одна страна" → destination=Страна; "несколько стран" →
    # destination=Стран. Block these so country_count handles them instead.
    "страна", "страны", "страну", "стран", "странам",
    # Per-person phrases — "800 на человека" must not become destination=Человека.
    "человека", "человек", "человеку", "человеком", "людей", "людям",
    # Other "на X" gotchas
    "выходные", "выходных", "недели", "месяц", "дней", "сутки",
    "всех", "всю", "всё", "все", "всем", "всеми",
})

_DEST_HEURISTIC_RE = re.compile(
    r'(?:в|во|на|поехать в|лечу в|едем в|хочу в)\s+([а-яёА-ЯЁ][а-яёА-ЯЁ]{3,})'
)


def extract_destination(msg_lower: str) -> Optional[str]:
    """
    Country from a lowercased message, or None.

    Match on word starts only — "оман" is a country stem, but it lives inside
    "к*оман*дировка" too. Without a word boundary we'd misread "командировка
    в Берлин" as a trip to Oman. We accept stems that begin a token (start of
    string or after a non-word char), since Russian declensions vary the END
    but not the START.
    """
    for stem, canonical in _COUNTRY_STEMS:
        pos = msg_lower.find(stem)
        while pos != -1:
            # Stem must start a word: prev char is start-of-string or non-letter.
            prev_ok = pos == 0 or not msg_lower[pos - 1].isalpha()
            if prev_ok:
                return canonical
            pos = msg_lower.find(stem, pos + 1)

    m = _DEST_HEURISTIC_RE.search(msg_lower)
    if m:
        captured = m.group(1).lower()
        if captured not in _NON_COUNTRY_WORDS:
            return m.group(1).capitalize()
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Duration
# ─────────────────────────────────────────────────────────────────────────────

_WEEK_RE = re.compile(r'\b(\d+)\s*(?:недел|week)')
_MONTH_RE = re.compile(r'\b(\d+)\s*(?:месяц|month)')
_DAY_RE = re.compile(r'\b(\d+)\s*(?:дн|день|day)')
_BARE_MONTH_RE = re.compile(r'месяц[.!,]?')
_BARE_WEEK_RE = re.compile(r'(?:недел[яюию]|неделю|неделя)[.!,]?')
_BARE_NUM_RE = re.compile(r'(\d{1,3})[.!,]?')


def extract_duration(msg_lower: str, *, allow_bare_number: bool) -> Optional[int]:
    """Days. Bare numbers ("11") only count when explicitly asked about duration."""
    if m := _WEEK_RE.search(msg_lower):
        return int(m.group(1)) * 7
    if m := _MONTH_RE.search(msg_lower):
        return int(m.group(1)) * 30
    if m := _DAY_RE.search(msg_lower):
        return int(m.group(1))
    if _BARE_MONTH_RE.fullmatch(msg_lower):
        return 30
    if _BARE_WEEK_RE.fullmatch(msg_lower):
        return 7
    if allow_bare_number:
        m = _BARE_NUM_RE.fullmatch(msg_lower)
        if m and 1 <= int(m.group(1)) <= 365:
            return int(m.group(1))
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Travelers
# ─────────────────────────────────────────────────────────────────────────────

_TRAVELERS_KEYWORD_RE = re.compile(r'(взрослых|детей|ребёнок|дети|adult|child)')
_NUMS_RE = re.compile(r'\b(\d+)\b')
_NAS_N_RE = re.compile(r'нас\s+(\d{1,2})')
_N_PEOPLE_RE = re.compile(r'(\d{1,2})\s*человек')
_BARE_TRAVELERS_RE = re.compile(r'(\d{1,2})[.!,]?')

_WORD_NUMS: dict[str, int] = {
    # "один"/"одна" by itself is too greedy — "одна страна" / "одна неделя"
    # would set travelers=1. Require an explicit travel-context phrase. The
    # bare-pill case ("Один") is handled by allow_bare_number below.
    "один человек": 1, "одна со мной": 1,
    "соло": 1, "solo": 1, "alone": 1,
    "я один": 1, "еду один": 1, "лечу один": 1,
    "еду одна": 1, "лечу одна": 1, "сам ": 1, "сама ": 1,
    "двое": 2, "вдвоём": 2, "вдвоем": 2, "нас двое": 2, "два человека": 2,
    "с другом": 2, "с подругой": 2, "с партнёром": 2, "с партнером": 2,
    "с мужем": 2, "с женой": 2, "два": 2, "two": 2,
    "трое": 3, "втроём": 3, "втроем": 3, "нас трое": 3, "three": 3,
    "четверо": 4, "вчетвером": 4, "four": 4,
    "пятеро": 5, "five": 5, "вшестером": 6, "шестеро": 6, "six": 6,
    "семеро": 7, "seven": 7,
}


def extract_travelers(
    msg_lower: str, *, allow_bare_number: bool, allow_keyword_sum: bool = True
) -> Optional[int]:
    """
    Group size. Priority:
      1. "нас 4" / "4 человека" — strongest intent.
      2. Word forms — "вдвоём", "соло".
      3. "взрослых + детей" itemization → sum (gated by allow_keyword_sum;
         disabled when the user is answering a string question like kids_ages
         where numbers in the reply are ages, not people).
      4. Bare number — only when answering the travelers question.
    """
    # 1. Strong intent forms
    if m := _NAS_N_RE.search(msg_lower):
        if 1 <= int(m.group(1)) <= 50:
            return int(m.group(1))
    if m := _N_PEOPLE_RE.search(msg_lower):
        if 1 <= int(m.group(1)) <= 50:
            return int(m.group(1))

    # 2. Word forms
    for phrase, n in _WORD_NUMS.items():
        if phrase in msg_lower:
            return n

    # 3. Itemization sum (last resort with keyword present)
    if allow_keyword_sum:
        nums = list(map(int, _NUMS_RE.findall(msg_lower)))
        if _TRAVELERS_KEYWORD_RE.search(msg_lower) and nums:
            # Only sum when EVERY number is plausibly a person count (≤10).
            if all(n <= 10 for n in nums):
                total = sum(nums)
                if 1 <= total <= 50:
                    return total

    # 4. Bare "да" / "Один" / "5" — only when asking the travelers question
    if allow_bare_number:
        if re.fullmatch(r'(?:да|один|одна|соло)[.!,]?\s*', msg_lower):
            return 1
        m = _BARE_TRAVELERS_RE.fullmatch(msg_lower)
        if m and 1 <= int(m.group(1)) <= 50:
            return int(m.group(1))

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Budget
# ─────────────────────────────────────────────────────────────────────────────

_BUDGET_CURRENCY_KW: tuple[str, ...] = ("eur", "€", "usd", "$", "руб", "бюджет", "budget", "тыс", "к ", "k ")

# Thousand suffix: "5к" / "3.5к" / "5k" / "5K" — colloquial shorthand
_BUDGET_K_RE = re.compile(r'(\d+(?:[.,]\d+)?)\s*[кk]\b')

# "до X" / "~X" — keep narrow: 3+ digit numbers OR multi-digit with internal space
_BUDGET_UP_RE = re.compile(r'(?:до|~)\s*(\d[\d\s]*\d|\d{3,})')
_BUDGET_RANGE_RE = re.compile(r'(\d[\d\s]*\d|\d{3,})\s*[-–—]\s*(\d[\d\s]*\d|\d{3,})')
# Plain budget figure: at least 3 digits — filters out 2-digit ages and small counts
_BUDGET_PLAIN_RE = re.compile(r'\b(\d{3}[\d\s]*\d|\d{3,})\b')

# Match "бюджет X" / "X EUR" / "X €" — so we can pick the budget number even
# when the message contains other smaller numbers ("10 дней... бюджет 5000")
_BUDGET_NEAR_KW_RE = re.compile(
    r'(?:бюджет(?:\s+на\w*)?|budget|на\s+поездку)\s*(?:до\s+|~)?(\d[\d\s]*\d|\d{3,})'
    r'|(\d[\d\s]*\d|\d{3,})\s*(?:eur|€|usd|\$|руб)',
)


def extract_budget(msg_lower: str, *, allow_bare_number: bool) -> Optional[tuple[float, str]]:
    """
    Returns (amount, currency) or None.

    Order matters when the message has many numbers ("10 дней в Италию,
    бюджет 5к"): we want the BUDGET number, not the duration.
      1. "без ограничений" / "компания платит" → cap at 10k.
      2. "5к" / "3.5k" — thousand-suffix shorthand (multiplied by 1000).
      3. Number adjacent to a budget keyword ("бюджет N", "N eur").
      4. "до N" / "~N".
      5. Range "X-Y" → upper bound.
      6. Plain ≥3-digit number — only if a currency hint is present.
      7. Bare 1-2 digit numbers — only when answering the budget question.
    """
    if "без ограничений" in msg_lower or "no limit" in msg_lower or "компания платит" in msg_lower:
        return (10000.0, "EUR")

    has_currency_kw = any(kw in msg_lower for kw in _BUDGET_CURRENCY_KW)
    currency = "USD" if any(k in msg_lower for k in ("usd", "$")) else "EUR"

    # 2. Thousand-suffix shorthand — "5к" → 5000
    if m := _BUDGET_K_RE.search(msg_lower):
        amount = float(m.group(1).replace(",", ".")) * 1000
        if amount >= 100:  # sanity: "0.5к" = 500 is fine, "0к" isn't
            return (amount, currency)

    # 3. Range — explicit upper bound wins over single-value keyword match
    # ("бюджет 2000-4000" → 4000, not 2000)
    if m := _BUDGET_RANGE_RE.search(msg_lower):
        if has_currency_kw:
            raw = re.sub(r'\s', '', m.group(2))
            return (float(raw), currency)

    # 4. Adjacent to budget keyword — most reliable when keyword present
    if m := _BUDGET_NEAR_KW_RE.search(msg_lower):
        raw = re.sub(r'\s', '', m.group(1) or m.group(2))
        return (float(raw), currency)

    if not (has_currency_kw or allow_bare_number):
        return None

    # 4-7. Other patterns
    raw: Optional[str] = None
    if m := _BUDGET_UP_RE.search(msg_lower):
        raw = re.sub(r'\s', '', m.group(1))
    elif m := _BUDGET_RANGE_RE.search(msg_lower):
        raw = re.sub(r'\s', '', m.group(2))
    elif m := _BUDGET_PLAIN_RE.search(msg_lower):
        raw = re.sub(r'\s', '', m.group(1))

    if not raw:
        return None
    return (float(raw), currency)


# ─────────────────────────────────────────────────────────────────────────────
# Date / season
#
# We don't try to parse exact dates here — that's a job for the LLM (Claude
# normalizes "10-20 марта 2027" into a structured date) or a downstream
# parser. The extractor's job is just to capture WHEN-ish signal so the UI
# can show "Когда: август" while we wait for refinement.
# ─────────────────────────────────────────────────────────────────────────────

# Russian month stems → canonical name. Stems work with declensions:
# "август", "августе", "августа" all map to "август".
_MONTH_STEMS: list[tuple[str, str]] = [
    ("январ", "январь"), ("феврал", "февраль"), ("март", "март"),
    ("апрел", "апрель"), ("мая", "май"), ("мае", "май"), ("ма ", "май"),
    ("июн", "июнь"), ("июл", "июль"), ("август", "август"),
    ("сентябр", "сентябрь"), ("октябр", "октябрь"), ("ноябр", "ноябрь"),
    ("декабр", "декабрь"),
]
_SEASON_STEMS: list[tuple[str, str]] = [
    ("летом", "лето"), ("зимой", "зима"), ("весной", "весна"), ("осенью", "осень"),
    ("этим летом", "лето"), ("этой зимой", "зима"),
    ("следующим летом", "следующее лето"), ("следующей зимой", "следующая зима"),
]
_YEAR_RE = re.compile(r'\b(202[6-9]|203[0-5])\b')


def extract_date(msg_lower: str) -> Optional[str]:
    """Return a human-readable date phrase like "август" / "лето 2027", or None."""
    year = None
    if m := _YEAR_RE.search(msg_lower):
        year = m.group(1)

    for stem, canonical in _MONTH_STEMS:
        # Word-start boundary so "май" doesn't match inside "майдан"
        pos = msg_lower.find(stem)
        while pos != -1:
            prev_ok = pos == 0 or not msg_lower[pos - 1].isalpha()
            if prev_ok:
                return f"{canonical} {year}" if year else canonical
            pos = msg_lower.find(stem, pos + 1)

    for stem, canonical in _SEASON_STEMS:
        if stem in msg_lower:
            return f"{canonical} {year}" if year else canonical

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Free-text discovery fields
# ─────────────────────────────────────────────────────────────────────────────

# Lightweight keyword matchers for soft fields. When the user's message is
# short and on-topic, we can recognize "пляж" / "переговоры" / "комфорт"
# without an LLM. When ambiguous, we leave it for the LLM.

_FIELD_KEYWORD_HINTS: dict[str, list[tuple[tuple[str, ...], str]]] = {
    # Universal trip-vibe vocabulary — same options across family/solo/friends/business.
    # Order matters: more specific stems first ("приключени" before "активн" so
    # "приключения" doesn't degrade to "Активный отдых").
    "vibe": [
        (("пляж", "море", "купаться", "побережь", "курорт"), "Пляж и море"),
        (("город", "культур", "музе", "архитектур", "истори",
          "исследова", "explor"), "Город и культура"),
        (("природ", "горы", "поход", "лес", "озер", "национальн"), "Природа и горы"),
        (("приключени", "adventure", "адреналин", "экстрим",
          "активн", "велик", "сёрфинг", "серфинг"), "Активный отдых"),
        (("микс", "разное", "всего понемногу", "и то и другое"), "Микс"),
        # "Отдохнуть" / "релакс" without other context defaults to beach.
        # Caught last so "отдых в горах" goes to nature first.
        (("отдохн", "релакс", "выспа", "ничего не делать"), "Пляж и море"),
    ],
    "comfort_level": [
        (("бэкпек", "хостел", "дёшево", "минимально"), "Бэкпекинг"),
        (("средн", "комфорт-средн"), "Средне"),
        (("комфорт", "удобно"), "Комфорт"),
        (("премиум", "люкс", "роскош", "5 звёзд", "5-звёзд"), "Премиум"),
    ],
    "country_count": [
        (("одну страну", "одна страна", "только в одну", "одну"), "Одна страна"),
        # Note: deliberately NOT matching plain "тур" / "тура" — they match
        # inside "Турция" / "тураген..." and trigger false positives. Real
        # multi-country intent is signalled with longer phrases.
        (("2-3", "2 - 3", "две-три", "несколько стран", "тур по", "мини-тур"), "2-3 страны"),
        (("открыт", "не знаю", "посоветуй"), "Открыты к предложению"),
    ],
    "meeting_purpose": [
        (("переговор",), "Переговоры"),
        (("конференц",), "Конференция"),
        (("тренинг", "обучен"), "Тренинг"),
        (("клиент", "визит"), "Визит к клиенту"),
    ],
    # group_vibe captures social pace (different from vibe). Demoted to shaping
    # in friends profile — only fires on explicit signals. Stems chosen to
    # survive Russian declension: "вечерин" matches вечеринка/вечеринки/
    # вечеринок (the о/0 fleeting-vowel alternation breaks longer stems).
    "group_vibe": [
        (("вечерин", "клуб", "party", "ночн"), "Вечеринки"),
        (("чилл", "релакс", "спокойн"), "Чилл"),
        (("активно вместе", "активн", "поход"), "Активно вместе"),
        (("микс", "всего понемногу"), "Микс"),
    ],
}


def _word_match(needle: str, haystack: str) -> bool:
    """
    Word-start match — needle must begin a word (start-of-string or non-letter
    boundary on the LEFT). The right side is free, so Russian conjugation works:
    "пляж" matches "пляж" / "пляже" / "пляжа", but NOT "сплях" (mid-word).

    Use this instead of `needle in haystack` for short keyword hints — plain
    substring matching turns a stem like "тур" into a false positive on
    "Турцию" and lights up country_count when the user actually said "Turkey".
    For that reason we also drop ultra-short ambiguous stems from the
    keyword tables; word-start boundary alone isn't enough for 3-letter ones.

    `str.isalpha()` handles Cyrillic correctly, no regex needed.
    """
    if not needle:
        return False
    pos = haystack.find(needle)
    while pos != -1:
        prev_ok = pos == 0 or not haystack[pos - 1].isalpha()
        if prev_ok:
            return True
        pos = haystack.find(needle, pos + 1)
    return False


def extract_discovery_string(field: str, msg: str, msg_lower: str) -> Optional[str]:
    """
    Try to map a free-text answer to a canonical option. Word-bounded match
    so e.g. "тур" doesn't match inside "Турция".
    """
    for keywords, canonical in _FIELD_KEYWORD_HINTS.get(field, ()):
        if any(_word_match(kw, msg_lower) for kw in keywords):
            return canonical
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def extract_fields(
    message: str,
    *,
    travel_style: Optional[str] = None,
    pending_field: Optional[str] = None,
) -> dict[str, Any]:
    """
    Extract whatever discovery fields we can from a single user message.

    Args:
        message:        the raw user reply (text or transcribed voice).
        travel_style:   currently unused but reserved for type-specific hints.
        pending_field:  the field the orchestrator just asked about. Two effects:
            1) bare numbers ("11", "5000") only count for the field they're an
               answer to, never spilling into adjacent fields.
            2) for free-text fields (kids_ages, meeting_purpose, …) the entire
               message becomes the answer when no keyword match fires.

    Returns a flat patch dict with only the fields we extracted. Empty if
    nothing was confidently recognized.
    """
    if not message or not message.strip():
        return {}

    msg = message.strip()
    msg_lower = msg.lower()
    patch: dict[str, Any] = {}

    # ── 1. destination (country names) ────────────────────────────────────
    if dest := extract_destination(msg_lower):
        patch["destination_country"] = dest

    # ── 3. duration ──────────────────────────────────────────────────────
    duration = extract_duration(msg_lower, allow_bare_number=(pending_field == "duration_days"))
    if duration is not None:
        patch["duration_days"] = duration

    # ── 4. travelers ─────────────────────────────────────────────────────
    # When answering a free-text question (e.g., kids_ages), numbers in the
    # reply are usually ages — disable the keyword-sum path that would
    # mistake "5, 7 и 9 лет" for a 21-person group.
    travelers = extract_travelers(
        msg_lower,
        allow_bare_number=(pending_field == "travelers"),
        allow_keyword_sum=(pending_field not in DISCOVERY_STR_FIELDS),
    )
    if travelers is not None:
        patch["travelers"] = travelers

    # ── 5. budget ────────────────────────────────────────────────────────
    budget = extract_budget(msg_lower, allow_bare_number=(pending_field == "budget_amount"))
    if budget is not None:
        amount, currency = budget
        patch["budget_amount"] = amount
        patch["budget_currency"] = currency

    # ── 5b. date / season ────────────────────────────────────────────────
    if date := extract_date(msg_lower):
        patch["date_start"] = date

    # ── 6. free-text fields by keyword ───────────────────────────────────
    for field in DISCOVERY_STR_FIELDS:
        if field in patch:
            continue
        match = extract_discovery_string(field, msg, msg_lower)
        if match is not None:
            patch[field] = match

    # ── 7. answer fallback ───────────────────────────────────────────────
    # If the user is answering a free-text question with a short reply that
    # no pattern recognized, take the raw message as the answer. Three guards:
    #   - the message must be short (long inputs are overviews, not answers)
    #   - no other field matched (otherwise the user gave structured info,
    #     and storing the full message as the pending field would mis-tag it
    #     — e.g. "хочу поехать в турцию" should set destination=Turkey, not
    #     trip_driver="хочу поехать в турцию")
    #   - the pending field must be a free-text discovery field
    is_short_reply = len(msg.split()) <= 8
    if (
        pending_field in DISCOVERY_STR_FIELDS
        and pending_field not in patch
        and is_short_reply
        and not patch
    ):
        patch[pending_field] = msg[:200]

    return patch
