import re
from collections.abc import Sequence

LABELS = ("low", "medium", "high")
HIGH_SIGNALS = (
    "account_risk",
    "essential_outage",
    "blocking_deadline",
    "immediate_safety",
)
SIGNALS = HIGH_SIGNALS + (
    "service_impact",
    "billing_dispute",
    "retry",
    "urgent_wording",
    "confirmed_resolution",
    "routine_request",
)


def _pattern(*alternatives: str) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in alternatives), re.IGNORECASE)


_ACCOUNT_RISK = _pattern(
    r"\b(?:account|wallet|sim|device|phone|card|(?:personal )?information|data)\b.{0,30}"
    r"\b(?:has been|was|were|is|got|been)\s+(?:hacked|stolen|compromised|taken over)\b",
    r"\b(?:my|our)\s+(?:\w+\s+){0,3}(?:phone|device|sim|wallet)\s+(?:(?:is|was|got|went)\s+)?(?:missing|stolen|lost)\b",
    r"\b(?:lost|misplaced)\s+(?:my|our)\s+(?:\w+\s+){0,3}(?:phone|device|sim(?: card)?)\b",
    r"\breport(?:ing)?\s+(?:a |my )?(?:lost|stolen)\b.{0,24}\b(?:phone|device|sim)\b",
    r"\b(?:unauthori[sz]ed|unrecognized|suspicious|strange)\s+(?:transactions?|logins?|(?:sign|log)[ -]?in attempts?|transfers?|purchases?|activity)\b",
    r"\b(?:victim of (?:fraud|a scam)|funds (?:were |are )?(?:gone|missing|stolen)|(?:wallet|bank account) (?:was |is )?drained)\b",
    r"\b(?:someone|somebody)\b.{0,15}\b(?:logged into|took over|accessed|used)\s+(?:my|our)\b",
    r"\bunauthori[sz]ed use of (?:my|our|the)\b",
    r"\b(?:unexpected|unrecognized|unauthori[sz]ed) (?:apps?|programs?)\b.{0,36}\b(?:running|installed)\b",
    r"\b(?:suspicious|unfamiliar) (?:apps?|programs?) (?:are )?running\b",
)
_HYPOTHETICAL = _pattern(
    r"\bwhat if\b",
    r"\b(?:in (?:the )?case|if) (?:i|my|a|the|our|it|you|there|someone|somebody)\b",
    r"\b(?:prevent|avoid|protect against)\b",
    r"\b(?:my|our)\b.{0,25}\b(?:might|could|may) (?:be|get)\b",
    r"\b(?:no sign|no evidence|haven.t noticed|hasn.t been|wasn.t|was not|not been|not actually)\b",
)
_NETWORK_OUTAGE = _pattern(
    r"\b(?:my |our )?(?:whole |entire )?(?:mobile |phone |cell )?(?:service|line)\s+"
    r"(?:is |has gone |went |has been )?(?:completely |totally )?(?:down|dead|out)\b",
    r"\b(?:can.t|cannot|unable to|not able to|couldn.t)\s+(?:make|place)\s+"
    r"(?:or receive\s+|any\s+)?(?:(?:emergency|phone|outgoing|any)\s+)?calls?\b",
    r"\b(?:none of|all (?:of )?(?:our|my))\b.{0,38}\b(?:lines|phones|devices)\b.{0,22}\b(?:down|offline|no service)\b",
    r"\b(?:can.t|cannot|unable to|not able to) (?:send|receive)\b.{0,35}\b(?:and|or) calls?\b",
    r"\b(?:no|without(?: any)?) (?:other )?way to (?:communicate|contact|call)\b",
)
_IMMEDIATE_SAFETY = _pattern(
    r"\b(?:i.m|we.re|i am|we are) (?:in (?:a |an )?(?:bit of an )?(?:emergency|immediate danger)|(?:currently )?trapped)\b",
    r"\b(?:serious accident|medical emergency|life.threatening situation)\b",
    r"\b(?:can.t|unable to|cannot) (?:get|call) (?:for )?(?:emergency services|an ambulance|emergency help)\b",
)
_SAFETY_RESOLVED = _pattern(r"\b(?:i.m|we.re|i am|we are) safe (?:now|again)\b")
_SECONDARY_SERVICE = _pattern(
    r"\b(?:hotspot|projector|headset|earbuds|smartwatch|game|app)\b",
)
_PRIMARY_SERVICE = _pattern(
    r"\b(?:my mobile service|my phone (?:shows|says)|mobile line|main line|cell(?:ular)? service)\b",
)
_NO_SERVICE = _pattern(r"\b(?:no|zero)\s+(?:cell(?:ular)? |mobile |phone )?service\b")
_INTERMITTENT = _pattern(
    r"\b(?:sometimes|occasionally|intermittently|certain (?:numbers|calls)|only (?:one|some|at)|"
    r"a lot of|keeps? (?:showing|getting)|(?:signal|reception)(?: strength)? is (?:really |very )?low)\b",
)
_INFORMATION_ONLY = _pattern(
    r"\b(?:trouble|difficulty) (?:understanding|choosing|deciding)\b",
    r"\b(?:going over|exceeded) (?:our|my|the) (?:data )?limit\b",
)
_SERVICE_IMPACT = _pattern(
    r"\b(?:issues?|problems?|trouble|difficulty|difficulties|struggling)\b",
    r"\b(?:not working|doesn.t work|won.t (?:work|connect|load|open|charge)|didn.t work|still down)\b",
    r"\b(?:can.t|cannot|unable to|not able to) (?:connect|access|use|load|receive|send|make|open|log|sign|pay|activate|update)\b",
    r"\b(?:keeps? (?:dropping|disconnecting|crashing|buffering|failing|freezing)|slow (?:data|speed|internet|connection)|dropped calls|poor (?:signal|reception|coverage)|error message)\b",
    r"\b(?:not receiving|not getting|can.t (?:hear|find)|stopped working|not available|not responding|not (?:syncing|charging|showing up)|no sound)\b",
    r"\b(?:not (?:arrived|received)|never arrived|didn.t (?:receive|arrive)|overcharg\w*|charged twice|charged double)\b",
    r"\b(?:barely holding a charge|crash(?:es|ing)|stop(?:ped|s)? working|password is incorrect|false alarms|not fitting)\b",
)
_BILLING = _pattern(
    r"\b(?:unexpected|incorrect|duplicate|double|unrecognized|unrecognised|unexplained|unauthorized) (?:charges?|payments?|fees?)\b",
    r"\b(?:charged|billed)\b.{0,32}\b(?:twice|in error|wrong|didn.t (?:buy|order|use|authorize)|did not (?:buy|order|use|authorize))\b",
    r"\b(?:dispute|refund)\b.{0,35}\b(?:charge|bill|fee|payment)\b",
)
_RETRY = _pattern(
    r"\b(?:tried (?:everything|that already|several|multiple|both)|the issue persists|"
    r"calling (?:back|again)|called (?:earlier|before|several times)|still (?:can.t|not working)|for (?:days|weeks))\b",
)
_URGENT_WORDING = _pattern(
    r"\b(?:as soon as possible|asap|urgent(?:ly)?|immediately|right now|hurry up|need it today)\b",
)
_IMPACT_NEAR = _pattern(
    r"\b(?:emergency|critical|medical (?:device|alert)|sole line|only (?:line|phone)|"
    r"stranded|on[ -]call|business (?:is down|operations (?:are|have) stop)|safety system)\b",
    r"\b(?:for (?:work|my job|a client|a deadline)|clients? (?:today|waiting)|"
    r"(?:important|customer|business|job) (?:calls?|meeting|deadline)|"
    r"(?:meeting|appointment|deadline|flight|departure|travel(?:ing|ling)?)\b.{0,27}"
    r"\b(?:now|today|tonight|tomorrow|soon|in \w+ (?:minutes?|hours?)))\b",
)
_IMMEDIATE = _pattern(
    r"\b(?:now|today|tonight|tomorrow|in \w+ (?:minutes?|hours?)|can.t (?:afford to )?wait)\b",
)
_RESOLVED = _pattern(
    r"\b(?:that worked|it worked|(?:it|everything) (?:is |seems to be |looks like it(?:'s| is) )?working (?:now|again)|works (?:now|again)|"
    r"i can (?:connect|access|log in|make calls) (?:now|again)|service (?:is )?(?:restored|back)|"
    r"(?:issue|problem) (?:is |was |has been )?(?:resolved|fixed)|fixed (?:it|the issue))\b",
)
_SECURITY_RESOLVED = _pattern(
    r"\b(?:found|recovered) (?:my|our|the) (?:phone|device|sim)\b",
    r"\b(?:account|phone|device|sim|wallet) (?:is |has been |was )?(?:secured|recovered|found|locked down)\b",
    r"\b(?:unauthorized|fraudulent) (?:payment|transaction|transfer) (?:is |has been |was )?(?:reversed|blocked)\b",
)
_UNRESOLVED = _pattern(
    r"\b(?:if|whether|hope|would|did|not|never)\b.{0,24}(?:work|resolv|fix)"
)
_ROUTINE = _pattern(
    r"\b(?:inqu(?:ire|iry)|questions? about|options|what (?:are|is)|how (?:do i|does it work|much)|"
    r"thinking about|looking to|planning to|interested in|want to (?:upgrade|compare|learn)|"
    r"want to know|can you (?:tell|explain)|want to make sure)\b",
)
_CLAUSE = re.compile(r"[.!?;]+|\b(?:but|however|and now)\b", re.IGNORECASE)


def priority_evidence(turns: Sequence[str]) -> frozenset[str]:
    """Track unresolved evidence across the available client turns."""
    evidence: set[str] = set()
    secondary_context = False
    for turn in turns:
        if _PRIMARY_SERVICE.search(turn):
            secondary_context = False
        elif _SECONDARY_SERVICE.search(turn):
            secondary_context = True
        for clause in _CLAUSE.split(turn):
            hypothetical = bool(_HYPOTHETICAL.search(clause))
            if (
                _SECURITY_RESOLVED.search(clause)
                and not hypothetical
                and not _UNRESOLVED.search(clause)
            ):
                evidence.discard("account_risk")
                evidence.discard("billing_dispute")
                evidence.add("confirmed_resolution")
                continue
            if (
                _RESOLVED.search(clause)
                and not hypothetical
                and not _UNRESOLVED.search(clause)
            ):
                evidence.difference_update(
                    (
                        "essential_outage",
                        "blocking_deadline",
                        "service_impact",
                        "retry",
                        "urgent_wording",
                    )
                )
                evidence.add("confirmed_resolution")
                continue

            if _SAFETY_RESOLVED.search(clause) and not hypothetical:
                evidence.discard("immediate_safety")
                evidence.add("confirmed_resolution")
            if _IMMEDIATE_SAFETY.search(clause) and not hypothetical:
                evidence.add("immediate_safety")

            if _ACCOUNT_RISK.search(clause) and not hypothetical:
                evidence.add("account_risk")
            total_loss = _NETWORK_OUTAGE.search(clause)
            no_service = _NO_SERVICE.search(clause)
            if not hypothetical and (total_loss or no_service):
                if (
                    not secondary_context or _PRIMARY_SERVICE.search(clause)
                ) and not _INTERMITTENT.search(clause):
                    evidence.add("essential_outage")
                evidence.add("service_impact")
            if (
                _SERVICE_IMPACT.search(clause)
                and not hypothetical
                and not _INFORMATION_ONLY.search(clause)
            ):
                evidence.add("service_impact")
            if _BILLING.search(clause) and not hypothetical:
                evidence.add("billing_dispute")
            if _RETRY.search(clause):
                evidence.add("retry")
            if _URGENT_WORDING.search(clause):
                evidence.add("urgent_wording")
            if _ROUTINE.search(clause):
                evidence.add("routine_request")

            if (
                not hypothetical
                and _IMPACT_NEAR.search(clause)
                and _IMMEDIATE.search(clause)
                and evidence.intersection(
                    ("service_impact", "essential_outage", "billing_dispute")
                )
            ):
                evidence.add("blocking_deadline")
    return frozenset(evidence)


def rule_priority(evidence: frozenset[str]) -> str:
    if evidence.intersection(HIGH_SIGNALS):
        return "high"
    if evidence.intersection(("service_impact", "billing_dispute")):
        return "medium"
    return "low"
