def validate_input(text: str):
    if not text:
        raise ValueError("Input text cannot be empty")

    if len(text.strip()) < 5:
        raise ValueError("Input text too short")

    return True