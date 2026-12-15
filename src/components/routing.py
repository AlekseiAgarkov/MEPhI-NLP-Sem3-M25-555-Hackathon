import re

TRANSFER = re.compile(r"\btransfer(?:red|ring|s)?\b|\bescalat\w*|\breferred\b")
# слово transfer бывает и про перенос номера, данных или денег, это не перевод клиента
NOT_TRANSFER = re.compile(
    r"number transfer|transfer of|transfer request|data transfer|balance transfer"
    r"|device transfer|transfers tab|applied transfer|transferred \w+ number"
)
TARGET = re.compile(
    r"(?:transfer\w*|escalat\w*|referred)"
    r"(?: the)?(?: call| issue| customer| case| request| ticket| matter| it)*\s*to\s+"
    r"(?:the |a |an |our )?(.+)$"
)
# порядок важен: первое совпавшее правило задаёт отдел
DEPARTMENTS = [
    ("iot support", r"iot"),
    ("technical support", r"technical"),
    ("billing", r"billing"),
    ("international", r"international"),
    ("security and fraud", r"security|fraud"),
    ("sales and retention", r"sales|retention|loyalty|rewards"),
    ("devices and repair", r"repair|device protection|accessor"),
    ("account management", r"account manag"),
    ("business", r"business"),
]


def is_transfer(action: str) -> bool:
    action = action.lower()
    return bool(TRANSFER.search(action)) and not NOT_TRANSFER.search(action)


def transfer_target(action: str) -> str | None:
    found = TARGET.search(action.lower().strip())
    return found.group(1).strip() if found else None


def department(target: str) -> str:
    for name, pattern in DEPARTMENTS:
        if re.search(pattern, target):
            return name
    return "other"
