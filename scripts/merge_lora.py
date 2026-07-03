import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Optional

import torch
from unsloth import FastLanguageModel
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("VedazModelMerger")

class VedazModelMerger:
    """
    Handles the loading of a base model + LoRA adapters, merging the weights,
    and exporting the final unified model for vLLM serving.
    """
    
    def __init__(self, lora_dir: str, output_dir: str, max_seq_length: int = 2048):
        self.lora_dir = Path(lora_dir)
        self.output_dir = Path(output_dir)
        self.max_seq_length = max_seq_length
        
        self.model = None
        self.tokenizer = None
        
        # Verify adapter directory exists
        if not self.lora_dir.exists():
            raise FileNotFoundError(
                f"LoRA directory '{self.lora_dir}' not found. "
                "Ensure training has completed successfully."
            )

    def load_model(self) -> None:
        """
        Loads the base model and applies the LoRA adapters using Unsloth.
        Unsloth automatically detects the base model from the adapter_config.json.
        """
        logger.info(f"Loading base model and adapters from: {self.lora_dir}")
        try:
            # We load the model in 16-bit precision for accurate merging.
            # Loading in 4-bit and then merging can lead to quantization degradation.
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=str(self.lora_dir),
                max_seq_length=self.max_seq_length,
                dtype=torch.float16 if not torch.cuda.is_bf16_supported() else torch.bfloat16,
                load_in_4bit=False, # Must be False to merge safely
            )
            logger.info("Model and adapters loaded successfully.")
            
        except Exception as e:
            logger.error(f"Failed to load model/adapters: {str(e)}")
            raise

    def merge_and_export(self, save_method: str = "merged_16bit") -> None:
        """
        Fuses the LoRA weights into the base linear layers and saves the output.
        
        Args:
            save_method (str): Unsloth save method. 'merged_16bit' is standard 
                               for vLLM deployment using safetensors.
        """
        logger.info(f"Starting merge process using method: {save_method}")
        logger.info(f"Target output directory: {self.output_dir}")
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # FastLanguageModel's save_pretrained_merged handles the weight 
            # de-quantization (if needed), merging, and safetensors export safely.
            self.model.save_pretrained_merged(
                str(self.output_dir), 
                self.tokenizer, 
                save_method=save_method
            )
            logger.info(f"Model successfully merged and saved to {self.output_dir}")
            
        except Exception as e:
            logger.error(f"Failed to merge and save the model: {str(e)}")
            raise

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge LoRA adapters with base Qwen model")
    
    parser.add_argument(
        "--lora_dir", 
        type=str, 
        default=os.getenv("OUTPUT_DIR", "outputs/qwen2.5-3b-vedaz-lora"),
        help="Path to the trained LoRA adapters."
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default=os.getenv("MERGED_MODEL_DIR", "models/qwen2.5-3b-vedaz-merged"),
        help="Directory to save the fully merged model."
    )
    parser.add_argument(
        "--max_seq_length", 
        type=int, 
        default=int(os.getenv("MAX_SEQ_LENGTH", "2048")),
        help="Maximum sequence length used during training."
    )
    parser.add_argument(
        "--save_method",
        type=str,
        default="merged_16bit",
        choices=["merged_16bit", "merged_4bit", "lora"],
        help="Format to save the model. Use 'merged_16bit' for vLLM."
    )
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    logger.info("==================================================")
    logger.info("🚀 Starting Vedaz Model Merging Pipeline")
    logger.info("==================================================")
    
    merger = VedazModelMerger(
        lora_dir=args.lora_dir,
        output_dir=args.output_dir,
        max_seq_length=args.max_seq_length
    )
    
    # Execute the pipeline
    merger.load_model()
    merger.merge_and_export(save_method=args.save_method)
    
    logger.info("==================================================")
    logger.info("✅ Merging pipeline completed successfully.")
    logger.info(f"The model is now ready for vLLM deployment at: {args.output_dir}")
    logger.info("==================================================")

if __name__ == "__main__":
    main()