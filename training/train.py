from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments
)

from peft import (
    LoraConfig,
    get_peft_model
)

from trl import SFTTrainer

from utils.config import config
from utils.logger import logger


class GemmaTrainer:

    def __init__(self):

        logger.info("Loading tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            config["model"]["base_model"]
        )

        logger.info("Loading base model...")

        self.model = AutoModelForCausalLM.from_pretrained(
            config["model"]["base_model"],
            device_map="auto"
        )

        logger.info("Preparing LoRA config...")

        peft_config = LoraConfig(
            r=config["training"]["lora_r"],
            lora_alpha=config["training"]["lora_alpha"],
            lora_dropout=config["training"]["lora_dropout"],
            bias="none",
            task_type="CAUSAL_LM"
        )

        self.model = get_peft_model(
            self.model,
            peft_config
        )

    def train(self):

        logger.info("Loading dataset...")

        dataset = load_dataset(
            "json",
            data_files="data/jsonl/training_data.jsonl"
        )

        training_args = TrainingArguments(
            output_dir=config["paths"]["checkpoints"],
            per_device_train_batch_size=config["training"]["batch_size"],
            learning_rate=config["training"]["learning_rate"],
            num_train_epochs=config["training"]["num_epochs"],
            logging_steps=10,
            save_steps=50
        )

        trainer = SFTTrainer(
            model=self.model,
            train_dataset=dataset["train"],
            args=training_args
        )

        logger.info("Starting training...")

        trainer.train()

        logger.info("Saving fine-tuned model...")

        trainer.save_model(
            config["model"]["fine_tuned_path"]
        )

        logger.info("Training completed successfully")


if __name__ == "__main__":

    trainer = GemmaTrainer()
    trainer.train()