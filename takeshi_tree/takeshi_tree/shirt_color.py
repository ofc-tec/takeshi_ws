"""Shirt-specific question and accepted answer vocabulary."""

COLORS = frozenset('black white gray red orange yellow green blue purple pink brown beige'.split())

QUESTION = (
    'What is the main color of the shirt of the person in this image? '
    'If there is no clear shirt, reply unknown. '
    'Reply with just one word: ' + ', '.join(sorted(COLORS)) + ', or unknown.'
)


def normalize_color(text):
    value = text.strip().lower().rstrip('.!').strip()
    if value == 'grey':
        value = 'gray'
    return value if value in COLORS else 'unknown'
