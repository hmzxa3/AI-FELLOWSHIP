def analyze_sentiment(text: str) -> str:
    """
    Analyze the sentiment of the given text.
    Returns 'Positive', 'Negative', or 'Neutral'.
    """
    positive_words = ['good', 'great', 'excellent', 'happy', 'positive']
    negative_words = ['bad', 'terrible', 'sad', 'negative', 'poor']

    score = 0
    for word in text.split():
        if word.lower() in positive_words:
            score += 1
        elif word.lower() in negative_words:
            score -= 1

    if score > 0:
        return 'Positive'
    elif score < 0:
        return 'Negative'
    else:
        return 'Neutral'
