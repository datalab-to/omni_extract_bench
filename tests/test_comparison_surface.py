#!/usr/bin/env python3
"""Which value differences are free, and which are not: the two lists in METRIC_SPEC section 2, asserted, so
the spec can't promise a fold the code doesn't do.

The second list, differences that look like formatting but score as disagreements, is a list of candidate
scorer gaps: look here before blaming a vendor for misses that look like formatting.

Run: python3 tests/test_comparison_surface.py
"""
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from omni_extract_bench.scorers.field_matching.values import canon_key, cmp_leaf                  # noqa: E402

FAILS = []


def report(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"\n          {detail}" if not ok else ""))
    if not ok:
        FAILS.append(name)


def note(text):
    print(f"          {text}")


FOLDED = [
    ("1,234", 1234, "thousands comma"),
    ("$1,234.56", 1234.56, "currency symbol"),
    ("1 234.56", 1234.56, "space as thousands separator"),
    ("12.34%", 12.34, "percent sign"),
    ("5.00", 5, "trailing zeros"),
    ("1.0", 1, "decimal spelling of an integer"),
    ("(1,234.56)", -1234.56, "accounting negative"),
    ("1234.56-", -1234.56, "trailing minus"),
    ("−1234.56", -1234.56, "unicode minus"),
    ("31/10/2024", "2024-10-31", "day-first date"),
    ("10/31/24", "2024-10-31", "two-digit year"),
    ("Oct 31, 2024", "2024-10-31", "abbreviated month"),
    ("ACME CORP", "Acme Corp", "case"),
    ("Acme  Corp.", "Acme Corp", "double space and trailing period"),
    ("TRUE", True, "boolean spelling"),
    ("2024-10-31T00:00:00Z", "2024-10-31", "ISO timestamp at midnight, against a date"),
    ("2024-10-31 00:00:00", "2024-10-31", "datetime at midnight, against a date"),
    ("2024-10-31T00:00:00+00:00", "2024-10-31", "explicit UTC offset at midnight"),
    ("2024-10-31T00:00:00.000Z", "2024-10-31", "milliseconds at midnight"),
    ("2024-10-31T09:00:00Z", "2024-10-31 09:00:00", "two spellings of one instant"),
    ("2024-10-31T09:00:00Z", "2024-10-31T09:00:00+00:00", "Z against an explicit offset"),
]
CHARGED = [
    ("USD 1234.56", 1234.56, "currency code prefix"),
    ("1234.56 USD", 1234.56, "currency code suffix"),
    ("1.234,56", 1234.56, "European decimal notation"),
    ("2024-10-31T09:00:00Z", "2024-10-31", "a timestamp with a real time is not a date"),
    ("2024-10-31T09:00:00Z", "2024-10-31T17:00:00Z", "two different times on one date"),
    ("yes", True, "'yes' as a boolean"),
]

print("\nFormat differences the comparator folds")
for a, b, why in FOLDED:
    report(f"{why}: {a!r} == {b!r}", cmp_leaf(a, b) >= 1.0)

print("\nAnd the ones it does not -- candidate scorer gaps, not vendor errors")
for a, b, why in CHARGED:
    report(f"{why}: {a!r} != {b!r}", cmp_leaf(a, b) < 1.0,
           "this now folds -- update METRIC_SPEC section 2, it lists this as charged")
note("if one of these starts folding, the spec's second list is stale, not this test")

print("\nA timestamp at midnight is a date; any other time is a time")
report("midnight folds to the date, so a vendor spelling a date as a timestamp is not charged",
       cmp_leaf("2024-10-31T00:00:00Z", "2024-10-31") >= 1.0)
report("a real time of day is kept, so two different times still differ",
       cmp_leaf("2024-10-31T09:00:00Z", "2024-10-31T17:00:00Z") < 1.0)
report("...and a timed value does not match a bare date",
       cmp_leaf("2024-10-31T09:00:00Z", "2024-10-31") < 1.0)
report("two spellings of one instant agree",
       cmp_leaf("2024-10-31T09:00:00Z", "2024-10-31 09:00:00") >= 1.0
       and cmp_leaf("2024-10-31T09:00:00Z", "2024-10-31T09:00:00.000Z") >= 1.0)
report("nothing that merely contains digits is swallowed as a date",
       all(not str(canon_key(x)).startswith(("#d", "#t"))
           for x in ("Q1", "1/2", "2-3-13", "12:00", "2024", "1.2.3")),
       str([canon_key(x) for x in ("Q1", "1/2", "2-3-13", "12:00", "2024", "1.2.3")]))
note("the offset is dropped rather than converted: extraction reads the printed wall clock")

print("\nPrecision belongs to the fraction, not to the whole number")
report("the same printed rate at two precisions matches -- the case leniency is for",
       cmp_leaf(33.33333333, 33.3333333) >= 1.0)
report("...and a fraction agreeing to 7 figures matches however small it is",
       cmp_leaf(0.12345678, 0.12345679) >= 1.0 and cmp_leaf(0.052500001, 0.0525) >= 1.0)
report("cents are compared at every magnitude",
       all(cmp_leaf(a, b) < 1.0 for a, b in
           ((12345.67, 12345.68), (123456.78, 123456.79),
            (1234567.89, 1234567.91), ("12222222.78", "12222222.79"))),
       "the last three of these used to be false matches")
report("...while the fraction stays lenient at those same magnitudes",
       cmp_leaf("1.7800000001", "1.7800000002") >= 1.0
       and cmp_leaf("12222222.7800000001", "12222222.7800000002") >= 1.0,
       "this is the pairing a whole-number rule could not express")
report("a ten-millionth apart is a difference, not a reformatting a model would make",
       cmp_leaf(1.0, 1.0000001) < 1.0)
report("rounding the fraction can carry into the integer part -- that is what rounding is",
       cmp_leaf("1.9999999999", 2) >= 1.0, f"1.9999999999 keys as {canon_key('1.9999999999')!r}")
report("...but the integer part is never a rounding target, so it cannot be eroded",
       cmp_leaf("0.99999994", "1.00000004") < 1.0,
       f"{canon_key('0.99999994')!r} vs {canon_key('1.00000004')!r}")
report("every formatting difference folds by parsing, independently of the rounding",
       all(cmp_leaf(a, b) >= 1.0 for a, b in
           ((5, "5.00"), (1, "1.0"), (1234.5, "1234.50"),
            (1234.56, "$1,234.56"), (12.34, "12.34%"), (-1234.56, "(1,234.56)"))))
report("and no collision is introduced across the decimal point",
       cmp_leaf(1234.5, 12345) < 1.0 and cmp_leaf(0.5, 5) < 1.0,
       f"{canon_key(1234.5)!r} vs {canon_key(12345)!r}")
note("rounding is a bucket, not a tolerance: a comparison cannot be written as a key")

print("\nSign value is never free, however the sign is spelled")
report("every negative spelling folds to the same key",
       len({canon_key(x) for x in ("(98.2)", "-98.2", "−98.2", "98.2-")}) == 1)
report("...and a disagreement about the sign is a mismatch",
       cmp_leaf(98.2, -98.2) < 1.0)

print("\nAn ID keys the same whether it arrives as an integer or a float")
report("the same ID as an int and as a float agree",
       cmp_leaf(8303911426, 8303911426.0) >= 1.0
       and cmp_leaf(8303911426, "8303911426.0") >= 1.0,
       f"keys {canon_key(8303911426)!r} vs {canon_key(8303911426.0)!r}")
report("two IDs differing only in their last three digits still differ, as floats",
       cmp_leaf(8303911426.0, 8303911400.0) < 1.0,
       f"keys {canon_key(8303911426.0)!r} vs {canon_key(8303911400.0)!r}")
report("...and the integral-float rule does not disturb decimals",
       cmp_leaf(5, "5.00") >= 1.0 and cmp_leaf(1, "1.0") >= 1.0
       and cmp_leaf(1234.5, "1234.50") >= 1.0 and cmp_leaf(1234.5, 1234.6) < 1.0)
note("only values containing a '.' are parsed at all -- that is the whole ID protection")

print("\nID-like integers stay exact")
report("one digit different in an account number is a mismatch",
       cmp_leaf("8303911426", "8303511426") < 1.0)
report("...and an integer is never rounded into a neighbour",
       cmp_leaf(1234567891, 1234567892) < 1.0)
report("...even past float64's 2^53 exact integer limit",
       cmp_leaf("9007199254740993", "9007199254740992") < 1.0
       and cmp_leaf(9007199254740993, 9007199254740992) < 1.0
       and cmp_leaf("9007199254740993.0", "9007199254740992.0") < 1.0,
       f"keys {canon_key('9007199254740993')!r} vs {canon_key('9007199254740992')!r}")
report("large decimals keep their exact integer part and 7-digit fraction",
       cmp_leaf("123456789012.1234567", "123456789012.1234568") < 1.0
       and cmp_leaf("10000000000000000.1", "10000000000000000") < 1.0
       and cmp_leaf("123456789012345678901234567891.5", "123456789012345678901234567892.5") < 1.0,
       f"{canon_key('123456789012.1234567')!r}, {canon_key('10000000000000000.1')!r}")
report("small floats in scientific notation match their decimal string and not a positive exponent",
       cmp_leaf(0.00001, "0.00001") >= 1.0
       and cmp_leaf(0.00001, 0.0000100000001) >= 1.0
       and cmp_leaf(0.00001, "1e05") < 1.0,
       f"keys {canon_key(0.00001)!r} vs {canon_key('0.00001')!r}")
note("only values containing a '.' are parsed as decimals, so IDs cannot be fuzzed")

print(f"\n{'Comparison surface is as documented' if not FAILS else 'Failures:'}")
for f in FAILS:
    print(f"   {f}")

print("\nA verdict carries both forms, and `None` means one thing")
from omni_extract_bench.scorers.field_matching.compare import score, Verdict  # noqa: E402
from omni_extract_bench.scorers.field_matching.documents import show            # noqa: E402

def verdicts_of(pred, gt, schema):
    """Per-address verdicts. `score` is the only entry point; the list comes off it."""
    return score(pred, gt, schema, verdicts=True)["verdicts"]
from omni_extract_bench.scorers.field_matching.values import states_nothing, canon_trace, canon_key    # noqa: E402

_SCH = {"type": "object", "properties": {
    "a": {"type": "string"}, "b": {"type": "string"}, "c": {"type": "string"},
    "g": {"type": "object", "additionalProperties": {"type": "string"}}}}
_V = {v.result: v for v in verdicts_of({"a": "X", "c": "Z", "g": {"k": "v"}},
                                    {"a": "X", "b": "Y", "g": {"k": "v"}}, _SCH)}

report("Verdict carries raw and canon for each side, plus optional note",
       Verdict._fields == ("address", "gold_raw", "pred_raw",
                           "gold_canon", "pred_canon", "result", "note"), f"{Verdict._fields}")
report("a missing address has no pred side",
       _V["unfound"].pred_raw is None and _V["unfound"].pred_canon is None
       and _V["unfound"].gold_raw == "Y")
report("a fabricated address has no gold side",
       _V["fabricated"].gold_raw is None and _V["fabricated"].gold_canon is None
       and _V["fabricated"].pred_raw == "Z")
report("a skipped open map carries neither side",
       all(x is None for x in (_V["skipped_open_map"].gold_raw,
                               _V["skipped_open_map"].pred_raw,
                               _V["skipped_open_map"].gold_canon,
                               _V["skipped_open_map"].pred_canon)))

_cases = [({"a": "X", "c": "Z"}, {"a": "X", "b": "Y"}),
          ({"a": None, "b": ""}, {"a": "Y", "b": "Z"}),
          ({"a": "  ", "b": []}, {"a": "Y", "b": {}}),
          ({}, {"a": "Y"}), ({"a": "Y"}, {})]
_bad = []
for _p, _g in _cases:
    for v in verdicts_of(_p, _g, _SCH):
        if (v.gold_raw is None) != (v.gold_canon is None): _bad.append(("gold disagree", v))
        if (v.pred_raw is None) != (v.pred_canon is None): _bad.append(("pred disagree", v))
        if v.gold_raw is not None and states_nothing(v.gold_raw): _bad.append(("gold blank", v))
        if v.pred_raw is not None and states_nothing(v.pred_raw): _bad.append(("pred blank", v))
        if v.gold_canon == "" or v.pred_canon == "": _bad.append(("canon empty", v))
report("raw and canon are None together, and a set value is never blank", not _bad,
       f"{_bad[:3]}")
note("`flatten` gates on states_nothing before an address exists, so None on a Verdict means")
note("'no value at this address' -- never 'a value that happened to be empty'.")

_carry = []
for _p, _g in _cases + [
        ({"a": "31-1440073", "b": "\u2022 x", "c": "03/31/2024"},
         {"a": "311440073", "b": "x", "c": "2024-03-31"}),
        ({"a": "NIKE, Inc.", "b": "12.90", "c": "\u00bd"},
         {"a": "Nike", "b": "12.9", "c": "1/2"})]:
    for v in verdicts_of(_p, _g, _SCH):
        if v.gold_raw is not None and v.gold_canon != canon_key(v.gold_raw):
            _carry.append(("gold", v.gold_raw, v.gold_canon, canon_key(v.gold_raw)))
        if v.pred_raw is not None and v.pred_canon != canon_key(v.pred_raw):
            _carry.append(("pred", v.pred_raw, v.pred_canon, canon_key(v.pred_raw)))
        if v.gold_raw is not None and v.pred_raw is not None:
            want = "matched" if v.gold_canon == v.pred_canon else "misread"
            if v.result != want:
                _carry.append(("result", v.address, v.result, want))
report("gold_canon/pred_canon are exactly canon_key of the raw values", not _carry,
       f"{_carry[:3]}")
report("...and the verdict follows from comparing them", not [c for c in _carry if c[0] == "result"])

_m = _V["matched"]
report("canon_trace explains a match between two raw forms",
       canon_trace(_m.pred_raw).canon == _m.pred_canon == _m.gold_canon,
       f"{canon_trace(_m.pred_raw)}")
report("canon_trace agrees with the Verdict on every raw value it carries",
       all(canon_trace(r).canon == c
           for _p, _g in _cases for v in verdicts_of(_p, _g, _SCH)
           for r, c in ((v.gold_raw, v.gold_canon), (v.pred_raw, v.pred_canon))
           if r is not None))


print("\nA number too absurd to be printed is compared as text")
from omni_extract_bench.scorers.field_matching.recognise import _asdecimal, _fraction_places   # noqa: E402
from decimal import Decimal                                             # noqa: E402

for _v in ("1.0e1000000000", "-1.0e1000000000", "1e400", "nan", "inf", "-inf", "NaN"):
    report(f"{_v!r} is not a number to compare", _asdecimal(_v) is None,
           f"_asdecimal returned {_asdecimal(_v)!r}")
report("...and such a value still produces a short key, promptly",
       all(isinstance(canon_key(v), str) and len(canon_key(v)) < 100
           for v in ("1.0e1000000000", "nan", "inf")),
       "a key of a billion digits means the guard stopped firing")
note("they fall through to text comparison, which is exact and cheap. The failure this")
note("prevents is a hang, not a wrong answer, so it cannot be caught by a score check.")

print("\nPrecision is a property of the fraction, not of the number")
for _v, _want, _why in (("0.5", 7, "no leading zeros, 7 places"),
                        ("0.0025", 9, "two leading zeros, so 7 significant digits start later"),
                        ("9825.000082185", 11, "a wide integer part spends none of the budget"),
                        ("123.4567890123", 7, "no leading zeros"),
                        ("5.00", 0, "integral, nothing to round")):
    report(f"{_v} keeps {_want} decimal places ({_why})",
           _fraction_places(Decimal(_v)) == _want,
           f"got {_fraction_places(Decimal(_v))}")
report("so cents survive at any magnitude",
       canon_key("123456.78") != canon_key("123456.79"))
report("...while a re-derived rate agreeing to 7 figures still agrees",
       canon_key("33.33333333") == canon_key("33.3333333"))


_sys.exit(1 if FAILS else 0)
