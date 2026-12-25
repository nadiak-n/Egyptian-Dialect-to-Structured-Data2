import json
from text_preprocessing import entities_from_bio

def evaluate(df):
    result = df.copy()
    result['Text_Changed'] = result['Sentence'] != result['Normalized_Sentence']
    def valid(row):
        tokens = json.loads(row['Normalized_Tokens'])
        tags = json.loads(row['Normalized_BIO_Tags'])
        entities = json.loads(row['Normalized_Entities'])
        try:
            return entities_from_bio(tokens, tags) == entities
        except ValueError:
            return False
    result['BIO_Aligned'] = result.apply(valid, axis=1)
    return result
