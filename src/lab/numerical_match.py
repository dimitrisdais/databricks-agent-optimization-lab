# Ported unchanged from financial-agent-harness-lab (scripts/numerical_match.py, commit 184f7e8, MIT licence).
# Part of the scoring-v1 contract: do not edit here; change it upstream and re-port.
"""Pure numerical parsing and matching for the offline scorer."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import re

SCALES = {"thousand": 3, "million": 6, "billion": 9, "k": 3, "M": 6, "B": 9}
CURRENCIES = {"$": "USD", "€": "EUR", "£": "GBP", "usd": "USD", "eur": "EUR",
              "gbp": "GBP", "cad": "CAD", "dollar": "USD", "dollars": "USD"}
CURRENCY = r"USD|EUR|GBP|CAD|dollars?|[$€£]"
NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+"
SCALAR = re.compile(
    rf"(?P<sign>[+-])?\s*(?P<currency>{CURRENCY})?\s*(?P<inner>[+-])?\s*"
    rf"(?P<number>(?:{NUMBER})(?:[eE][+-]?[0-9]{{1,3}})?)"
    rf"\s*(?P<suffix>[^0-9]*|:\s*1)?", re.I
)


@dataclass(frozen=True)
class Number:
    value: Decimal
    family: str = "bare"
    scale: int = 0


def parse_unit(text, *, metadata=False):
    text = (text or "").strip()
    folded = text.lower()
    if not text:
        return "bare", 0
    if folded in ("ratio", "x", "×") or re.fullmatch(r":\s*1", folded) or metadata and folded.startswith("ratio "):
        return "ratio", 0
    if folded in ("%","percent","percentage") or metadata and folded.startswith("percent "):
        return "ratio", -2
    # The release's parenthetical text expands a unit; it does not supply
    # a second numerical value.
    if metadata:
        text = text.split(" (", 1)[0].strip()
    scale = 0
    tokens = text.split()
    for token in tokens[:]:
        if token in ("M", "B", "k"):
            if scale:
                raise ValueError("conflicting_scales")
            scale = SCALES[token]
            tokens.remove(token)
        elif token.lower().rstrip("s") in ("thousand", "million", "billion"):
            if scale:
                raise ValueError("conflicting_scales")
            scale = SCALES[token.lower().rstrip("s")]
            tokens.remove(token)
    units = " ".join(tokens).lower()
    if units in CURRENCIES:
        return CURRENCIES[units], scale
    if not units and scale:
        return "quantity", scale
    if units in ("usd per square foot", "dollars per square foot"):
        return "USD/sqft", scale
    physical = {"mw": "MW", "megawatts": "MW", "mwh": "MWh", "gwh": "GWh", "kwh": "kWh",
                "miles": "miles", "mile": "miles", "barrels": "barrels", "barrel": "barrels",
                "shares": "shares", "share": "shares", "units": "count", "count": "count",
                "people": "count", "employees": "count", "years": "years", "year": "years"}
    if units in physical:
        return physical[units], scale
    raise ValueError("unknown_or_conflicting_unit")


def parse_scalar(text):
    text = re.sub(r"^(?:final answer|answer)\s*:\s*", "", text.strip(), flags=re.I)
    text = re.sub(r"(?<=%)\s+(?:increase|decrease|decline)$", "", text, flags=re.I)
    if text.endswith("."):
        text = text[:-1]
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1].strip()
    m = SCALAR.fullmatch(text)
    if not m or (m["sign"] and m["inner"]) or (negative and (m["sign"] or m["inner"])):
        raise ValueError("not_one_numeric_answer")
    suffix = (m["suffix"] or "").strip()
    family, scale = parse_unit(suffix)
    if m["currency"]:
        currency = CURRENCIES[m["currency"].lower()]
        if family not in ("bare", "quantity", currency):
            raise ValueError("conflicting_units")
        family = currency
    value = Decimal(m["number"].replace(",", ""))
    if abs(value.adjusted()) > 60 or len(value.as_tuple().digits) > 60:
        raise ValueError("numeric_range")
    return Number(-value if negative or (m["sign"] or m["inner"]) == "-" else value, family, scale)


def _parse_number(answer):
    if answer is None or isinstance(answer, str) and not answer.strip():
        raise ValueError("missing_prediction")
    if type(answer) not in (str, int, float, Decimal):
        raise ValueError("not_one_numeric_answer")
    text = str(answer).strip().replace("−", "-").replace("\u00a0", " ").replace("\u202f", " ")
    try:
        return parse_scalar(text)
    except ValueError as exc:
        # Keep a secondary display only if it is an equivalent representation,
        # such as a decimal followed by a rounded parenthesized percentage.
        pair = re.fullmatch(r"(.+?)\s+\((?:about\s+|approximately\s+)?([^()]+)\)", text, re.I)
        if not pair:
            raise exc
        first, second = map(parse_scalar, pair.groups())
        if second.family != "ratio" or first.family not in ("bare", "ratio"):
            raise ValueError("not_one_numeric_answer")
        with localcontext() as context:
            context.prec = 130
            raw = first.value.scaleb(first.scale)
            other = second.value.scaleb(second.scale)
            quantum = Decimal(1).scaleb(other.as_tuple().exponent)
            if raw.quantize(quantum, rounding=ROUND_HALF_EVEN) != other:
                raise ValueError("conflicting_numeric_answers")
        return Number(first.value, "ratio", first.scale)


def _parse_reference(answer, unit):
    parsed = _parse_number(answer)
    if not unit:
        return parsed
    family, scale = parse_unit(unit, metadata=True)
    if parsed.family != "bare":
        raise ValueError("reference_number_already_has_units")
    return Number(parsed.value, family, scale)


def candidate_representations(pred, ref, policy):
    """Yield comparable values, tolerance scale, and recorded transformations."""
    pf, rf = pred.family, ref.family
    if pf == rf and pf == "bare":
        yield pred.value, ref.value, "quantity", ()
        if policy["allow_single_bare_percent_conversion"]:
            yield pred.value.scaleb(-2), ref.value, "ratio", ("percent_conversion",)
            yield pred.value, ref.value.scaleb(-2), "ratio", ("percent_conversion",)
        return
    if pf in ("bare", "ratio") and rf in ("bare", "ratio"):
        pv, rv = pred.value.scaleb(pred.scale), ref.value.scaleb(ref.scale)
        ops = ("percent_conversion",) if pred.scale != ref.scale or pf != rf else ()
        yield pv, rv, "ratio", ops
        if policy["allow_single_bare_percent_conversion"]:
            if pf == "bare":
                yield pred.value.scaleb(-2), rv, "ratio", ("percent_conversion",)
            if rf == "bare":
                yield pv, ref.value.scaleb(-2), "ratio", ("percent_conversion",)
        return
    if rf == "bare":
        yield pred.value, ref.value, "count" if pf in ("count", "shares") else "quantity", ("unqualified_reference",)
        return
    if pf == "bare":
        yield pred.value, ref.value, "count" if rf in ("count", "shares") else "typed", ()
        return
    compatible = pf == rf or ("quantity" in (pf, rf) and
                              any(f in ("USD", "EUR", "GBP", "CAD") for f in (pf, rf)))
    if compatible and (pred.scale == ref.scale or policy["allow_explicit_magnitude_conversion"]):
        converted = pred.scale != ref.scale
        yield (pred.value.scaleb(pred.scale - ref.scale), ref.value,
               "count" if rf in ("count", "shares") else "quantity" if converted else "typed",
               ("explicit_unit_conversion",) if converted else ())


def _base_match(pred, ref, policy):
    for pv, rv, family, ops in candidate_representations(pred, ref, policy):
        if pv < 0 < rv or rv < 0 < pv:
            if not policy["allow_opposite_signs"]:
                continue
            pv, rv = abs(pv), abs(rv)
            ops += ("sign_ignored",)
        if pv == rv:
            yield ops
            continue
        if family == "count":
            continue
        allowance = Decimal(policy["ratio_absolute_tolerance" if family == "ratio" else "quantity_absolute_tolerance"])
        delta = abs(pv - rv)
        if delta <= allowance:
            yield ops + ("rounding",)
        elif (family in ("typed", "ratio") and pv
              and (family != "typed" or abs(rv) >= 1)
              and delta <= Decimal(policy["ratio_max_display_rounding" if family == "ratio"
                                          else "typed_quantity_max_rounding"])):
            quantum = Decimal(1).scaleb(min(0, pv.as_tuple().exponent))
            if family == "ratio" and quantum >= 1:
                continue
            if rv.quantize(quantum, rounding=ROUND_HALF_EVEN) == pv:
                yield ops + ("display_rounding",)

SPEED_UNIT = re.compile(r"(?:mph|mi\s*/\s*h|miles?\s+per\s+hour)", re.IGNORECASE)
SPEED_SUFFIX = re.compile(rf"(.+?)\s*({SPEED_UNIT.pattern})\.?", re.IGNORECASE)


def _parse_speed(answer):
    if isinstance(answer, str) and (match := SPEED_SUFFIX.fullmatch(answer.strip())):
        number = _parse_number(match[1])
        if number.family != "bare":
            raise ValueError("conflicting_units")
        return Number(number.value, "mph")
    return _parse_number(answer)


def parse_reference(answer, unit):
    if not unit:
        return parse_answer(answer)
    if SPEED_UNIT.fullmatch(unit.strip()):
        number = _parse_number(answer)
        if number.family != "bare":
            raise ValueError("reference_number_already_has_units")
        return Number(number.value, "mph")
    return _parse_reference(answer, unit)


YEAR = r"(?:19|20)[0-9]{2}"
PERIOD = re.compile(
    rf"(.+?)\s+\(({YEAR})\s*[-–—]\s*({YEAR})(?:,\s*using\s+({YEAR})\s+as\s+the\s+baseline)?\)",
    re.IGNORECASE,
)
DIRECTION = re.compile(r"(increase[ds]?|decrease[ds]?|decline[ds]?)\s+by\s+(.+)", re.IGNORECASE)
DESCRIPTION = re.compile(r"(.+?)\s+\(\s*(?:an?\s+)?(increase|decrease|decline)\s*\)", re.IGNORECASE)


def parse_answer(answer):
    if isinstance(answer, str):
        text = answer.strip()
        if match := PERIOD.fullmatch(text):
            value, first, last, baseline = match.groups()
            if first >= last or baseline not in (None, first):
                raise ValueError("invalid_period_qualifier")
            return _parse_speed(value)
        if match := DIRECTION.fullmatch(text):
            direction, value = match.groups()
            number = _parse_speed(value)
            if number.value < 0:
                raise ValueError("conflicting_direction")
            sign = 1 if direction.lower().startswith("inc") else -1
            return Number(sign * number.value, number.family, number.scale)
        if match := DESCRIPTION.fullmatch(text):
            value, direction = match.groups()
            number = _parse_speed(value)
            increases = direction.lower().startswith("inc")
            if number.value != 0 and increases != (number.value > 0):
                raise ValueError("conflicting_direction")
            return number
    return _parse_speed(answer)


def numeric_match(pred, ref, policy):
    existing = list(_base_match(pred, ref, policy))
    yield from existing
    if existing:
        return
    for pv, rv, family, ops in candidate_representations(pred, ref, policy):
        if (pv == 0 or rv == 0 or pv.is_signed() != rv.is_signed()
                or ops not in ((), ("unqualified_reference",))):
            continue
        p_exp = min(0, pv.as_tuple().exponent)
        r_exp = min(0, rv.as_tuple().exponent)
        delta = abs(pv - rv)
        if (family == "quantity" and ref.family == "bare" and abs(rv) >= 1
                and p_exp > r_exp and delta <= Decimal(policy["typed_quantity_max_rounding"])
                and rv.quantize(Decimal(1).scaleb(p_exp), rounding=ROUND_HALF_EVEN) == pv):
            yield ops + ("display_rounding",)
        elif (family == "typed" and r_exp < 0 and p_exp < r_exp
              and abs(rv) >= 1 and delta <= Decimal(policy["max_reference_rounding"])
              and pv.quantize(Decimal(1).scaleb(r_exp), rounding=ROUND_HALF_EVEN) == rv):
            yield ops + ("display_rounding",)
