from text_preprocessing import clean_text

# Use a single dictionary for common Egyptian variants.
DIALECT = {
    'عاوز': 'عايز', 'عاوزة': 'عايزة', 'عاوزه': 'عايزة',
    'عايزه': 'عايزة', 'بكره': 'بكرة', 'بكرا': 'بكرة',
    'دلوقت': 'دلوقتي', 'مبارح': 'امبارح', 'النهارده': 'النهاردة',
    'انهارده': 'النهاردة', 'علشان': 'عشان', 'كدا': 'كده'
}

def normalize_text(text):
    text = clean_text(text)
    text = text.translate(str.maketrans('أإآٱى٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹', 'ااااي01234567890123456789'))
    return ' '.join(DIALECT.get(w, w) for w in text.split())
