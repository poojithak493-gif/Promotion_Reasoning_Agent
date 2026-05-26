from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

from utils.config import config
from utils.logger import logger
from utils.validators import validate_input


class GemmaPredictor:

    def __init__(self):

        logger.info("Loading tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            config["model"]["base_model"]
        )

        logger.info("Loading model...")

        self.model = AutoModelForCausalLM.from_pretrained(
            config["model"]["base_model"],
            torch_dtype=torch.float32
        )

        logger.info("Model loaded successfully")

    def predict(self, prompt: str):

        validate_input(prompt)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        )

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=50
        )

        response = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return response


if __name__ == "__main__":

    predictor = GemmaPredictor()

    sample_prompt = """
    Employee has:
    - 6 years experience
    - excellent leadership
    - strong performance rating
    - consistent delivery

    Should this employee be promoted?
    """

    result = predictor.predict(sample_prompt)

    print("\nMODEL RESPONSE:\n")
    print(result)