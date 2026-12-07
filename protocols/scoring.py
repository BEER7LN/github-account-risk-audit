from collections import Counter
from typing import Literal

Scheme = Literal["general", "paper"]
GENERAL_LABELS = {x.casefold(): x for x in ("trusted", "Likely Malicious", "untrusted")}
PAPER_LABELS = {x.casefold(): x for x in ("Benign", "Likely Malicious", "Malicious")}

def final_answer(raw_text: str) -> str:
    text = raw_text.strip()
    _, separator, conclusion = text.rpartition('</think>')
    return (conclusion if separator else text).strip()

def parse_label(raw_text: str, scheme: Scheme) -> str | None:
    labels = GENERAL_LABELS if scheme == 'general' else PAPER_LABELS
    return labels.get(final_answer(raw_text).casefold())

def majority_label(votes: list[str]) -> str | None:
    return Counter(votes).most_common(1)[0][0] if votes else None

def build_paper_target_user_content(row: dict) -> str:
    block = row.get('prompt_details_block', '')
    login = str(row.get('login') or '').strip()
    if login and '- Username: ' in block:
        for line in block.splitlines():
            stripped = line.strip()
            if stripped == '- Username: <REDACTED>':
                identifier = 'an anonymized user'
                break
            if stripped.startswith(f'- Username: {login}'):
                identifier = f"user '{login}'"
                break
        else:
            identifier = 'an unspecified user'
    elif login:
        identifier = 'an unspecified user'
    else:
        identifier = 'the user below'
    return f'Evaluate the following user based on the above mentioned examples:\n\nDetails for {identifier}:\n{block}\n\nBased on the provided information, please annotate with one option:\nMalicious, Likely Malicious, or Benign;\nindicating the potential maliciousness of the user.\nNo explanation is needed.'
