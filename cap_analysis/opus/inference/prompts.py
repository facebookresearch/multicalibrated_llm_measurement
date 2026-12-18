# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Prompt templates for the Claude Opus 4.6 Law & Crime classification (SI Section S1.9)."""

CAP_CODEBOOK_DEFINITION = (
    "Law and Crime includes: general law, crime, and family issues; law "
    "enforcement agencies including border, customs, and specialized "
    "enforcement agencies; white collar crime, organized crime, "
    "counterfeiting, fraud, cyber-crime, and money laundering; illegal drug "
    "crime and enforcement, criminal penalties for drug crimes, and "
    "international efforts to combat drug trafficking; court administration, "
    "bail, pre-release, fines, and legal representation; prisons, jails, "
    "and parole systems; juvenile crime and justice, and efforts to reduce "
    "juvenile crime and recidivism; child abuse, child pornography, sexual "
    "exploitation of children, and parental kidnapping; family issues, "
    "domestic violence, child welfare, and family law; domestic criminal and "
    "civil codes; crime control, prevention, and impact of crime; and "
    "police and domestic security responses to terrorism."
)

# --- Campaign 1: Binary Yes/No ---
# The model classifies each document with a simple Yes or No.
BINARY_PROMPT_TEMPLATE = (
    'The following text is in {language}. '
    'Does it primarily fall under the policy topic "Law and Crime" '
    'as defined by the Comparative Agendas Project? '
    '{codebook}\n\n'
    'Text: {text}\n\n'
    'Answer Yes or No.'
)

# --- Campaign 2: Direct P(Y/N) probability elicitation ---
# The model estimates P(Yes) and P(No) directly, WITHOUT first committing
# to a Yes/No answer. This avoids the anchoring effect where committing to
# an answer biases the subsequent probability toward 0 or 1.
PYN_PROMPT_TEMPLATE = (
    'The following text is in {language}. '
    'Consider whether it primarily falls under the policy topic "Law and Crime" '
    'as defined by the Comparative Agendas Project. '
    '{codebook}\n\n'
    'Text: {text}\n\n'
    'Without first deciding Yes or No, directly estimate the probability that '
    'this text is about Law and Crime. Provide P(Yes) and P(No) as your true '
    'belief probabilities, summing to 1.0.\n\n'
    'Respond in exactly this format:\n'
    'P(Yes): [0.XX]\n'
    'P(No): [0.XX]'
)

PROMPT_TEMPLATES = {
    "binary": BINARY_PROMPT_TEMPLATE,
    "pyn": PYN_PROMPT_TEMPLATE,
}


def format_prompt(campaign, doc):
    text = doc["text"]
    if len(text) > 4000:
        text = text[:4000]
    return PROMPT_TEMPLATES[campaign].format(
        language=doc["language"],
        text=text,
        codebook=CAP_CODEBOOK_DEFINITION,
    )


