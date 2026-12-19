"""Does the test named for a rule exercise the case the rule describes? Simplified from Bonsai Studio's done gate.

A coding agent can say "rule 3 is covered by test_x" when test_x would pass even if rule 3 were broken. Asking the same
model again rarely helps, so these are plain text checks on the test itself.

    python spec_check.py
"""

from __future__ import annotations

import ast
import re

THREADED_RULE = re.compile(r"(?i)\b(?:threads?|concurren\w*|parallel|simultaneous\w*)\b")
THREADED_TEST = re.compile(r"\b(?:Thread|ThreadPoolExecutor|ProcessPoolExecutor|multiprocessing|Barrier)\b")
TRUE_RULE = re.compile(r"(?i)\bis (?:not )?(?:true|false)\b")
TRUTHY_VALUE = re.compile(r"""['"](?:yes|no|true|false|on|off)['"]|[:=(,]\s*1\b""", re.I)


def functions(source: str) -> dict[str, str]:
    return {node.name: ast.get_source_segment(source, node) for node in ast.walk(ast.parse(source))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}


def named_cases(rule: str) -> list[str]:
    """What the rule names and a test should therefore mention: `code`, SomeError, and numbers of 3 or more."""
    numbers = [n for n in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", rule) if float(n) >= 3]
    return re.findall(r"`([^`]+)`", rule) + re.findall(r"\b[A-Z]\w*(?:Error|Exception)\b", rule) + numbers


def problems(rules: dict[int, str], claims: dict[int, str], tests: str) -> list[str]:
    """rules: number -> text. claims: number -> test the agent named. tests: source of the test file."""
    bodies, found = functions(tests), []
    for number, rule in rules.items():
        name = claims.get(number)
        body = bodies.get(name or "")
        if body is None:
            found.append(f"rule {number}: no test named {name}")
            continue
        cases = named_cases(rule)
        if cases and not any(case.lower() in body.lower() for case in cases):
            found.append(f"rule {number}: {name} never uses {', '.join(cases)}")
        if THREADED_RULE.search(rule) and not THREADED_TEST.search(body):
            found.append(f"rule {number}: about concurrent use, but {name} starts no threads")
        if TRUE_RULE.search(rule) and not TRUTHY_VALUE.search(body):
            found.append(f'rule {number}: {name} never tries a value such as "yes" or 1, which is truthy but not True')
    return found


if __name__ == "__main__":
    RULES = {
        1: "Withdrawing from an unknown account raises KeyError.",
        2: "Delete the record when consent is not true.",
        3: "Deposits from several threads are never lost.",
        4: "A transfer above 5000 needs approval.",
    }
    CLAIMS = {1: "test_unknown", 2: "test_consent", 3: "test_deposits", 4: "test_transfer"}
    WEAK = '''
def test_unknown():
    with pytest.raises(KeyError): bank.withdraw("nobody", 10)
def test_consent():
    assert purge({"consent": False}) == []
def test_deposits():
    for _ in range(100): bank.deposit("a", 10)
    assert bank.balance("a") == 1000
def test_transfer():
    assert bank.transfer("a", "b", 20) == "done"
'''
    result = problems(RULES, CLAIMS, WEAK)
    print("\n".join(result))
    assert [int(line.split()[1].rstrip(":")) for line in result] == [2, 3, 4]
    print("checks passed")
