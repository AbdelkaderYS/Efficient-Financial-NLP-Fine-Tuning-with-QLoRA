"""
QLoRA Model Wrapper
Gère le chargement du modèle avec quantization et LoRA
"""

import torch
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer
import yaml


class QLoRAModel:
    """QLoRA Model Manager"""

    def __init__(self, model_config_path: str = "configs/model_config.yaml"):
        with open(model_config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.model_name = self.config["model_name"]
        self.model = None
        self.tokenizer = None

    def create_quantization_config(self):
        """Create BitsAndBytes config for 4-bit quantization"""
        qconfig = self.config["quantization"]

        return BitsAndBytesConfig(
            load_in_4bit=qconfig["load_in_4bit"],
            bnb_4bit_quant_type=qconfig["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=getattr(torch, qconfig["bnb_4bit_compute_dtype"]),
            bnb_4bit_use_double_quant=qconfig["bnb_4bit_use_double_quant"]
        )

    def create_lora_config(self, task_config: dict):
        """Create LoRA config for a specific task"""
        lora_params = task_config["lora"]
        lora_common = self.config["lora_common"]

        return LoraConfig(
            r=lora_params["r"],
            lora_alpha=lora_params["lora_alpha"],
            # A task may override the common target modules (NER and SMP adapt all linear layers).
            target_modules=lora_params.get("target_modules", lora_common["target_modules"]),
            lora_dropout=lora_params.get("lora_dropout", lora_common["lora_dropout"]),
            bias=lora_common["bias"],
            task_type=TaskType.CAUSAL_LM
        )

    def load_model(self, task_config: dict):
        """Load model with quantization and LoRA"""
        print(f"\n[INFO] Loading model: {self.model_name}")

        # Quantization config
        bnb_config = self.create_quantization_config()

        # Load base model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )

        # Prepare for training
        self.model.gradient_checkpointing_enable()
        self.model = prepare_model_for_kbit_training(self.model)
        self.model.config.use_cache = False

        # Add LoRA adapters
        lora_config = self.create_lora_config(task_config)
        self.model = get_peft_model(self.model, lora_config)

        print("[OK] Model loaded successfully")
        self.model.print_trainable_parameters()

        return self.model

    def load_tokenizer(self):
        """Load tokenizer"""
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"[OK] Tokenizer loaded")
        return self.tokenizer
