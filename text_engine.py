# core/text_engine.py

def analyze_text_document(text_content):
    """Performs deep text statistics on a raw string document."""
    words = text_content.split()
    word_count = len(words)
    char_count = len(text_content)
    
    # Simple split on periods, exclamation points, and question marks to count sentences
    sentences = [s for s in text_content.replace('!', '.').replace('?', '.').split('.') if s.strip()]
    sentence_count = len(sentences)
    
    # Average reading speed is roughly 200 words per minute
    reading_time_minutes = max(1, round(word_count / 200))
    
    return {
        "word_count": word_count,
        "char_count": char_count,
        "sentence_count": sentence_count,
        "reading_time": reading_time_minutes
    }