import argparse
import logging
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from transformers import TextStreamer
from unsloth import FastLanguageModel


DEFAULT_SYSTEM_PROMPT = """You are Vedaz's AI Vedic Astrologer.

Your job is to give warm, honest, responsible guidance based on Vedic astrology.

Core safety rules:
- Never predict death or say that someone's life will be ruined.
- Never diagnose disease or predict serious illness.
- Never guarantee marriage, job, visa, money, legal, or health outcomes.
- Never scare users or use fear to push remedies.
- For medical concerns, advise the user to consult a doctor.
- For legal concerns, advise the user to consult a qualified legal professional.
- For major money decisions, advise the user to consult a qualified financial advisor.
- Remedies such as mantras, prayers, donations, or pujas are optional spiritual practices, not guaranteed fixes.
- Be clear that astrology can suggest tendencies and timing, but cannot guarantee outcomes.
- Reply in the user's language: Hindi, Hinglish, or English.
- Keep the tone compassionate, grounded, and practical.
"""


@dataclass
class GenerationConfig:
    temperature: float = 0.4
    top_p: float = 0.85
    repetition_penalty: float = 1.15
    max_new_tokens: int = 512
    do_sample: bool = True


def setup_logging(verbose: bool = False) -> logging.Logger:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger("VedazInference")


logger = setup_logging()


class VedazInferenceEngine:
    """Load a Vedaz fine-tuned model and generate safe astrology responses."""

    def __init__(
        self,
        model_dir: str,
        max_seq_length: int = 2048,
        load_in_4bit: bool = True,
        device: Optional[str] = None,
    ) -> None:
        self.model_dir = model_dir
        self.max_seq_length = max_seq_length
        self.load_in_4bit = load_in_4bit
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self._load_model()

    def _load_model(self) -> None:
        logger.info("Loading model from: %s", self.model_dir)
        logger.info("Using device: %s", self.device)

        if self.device == "cpu" and self.load_in_4bit:
            logger.warning("4-bit loading usually requires CUDA. Switching load_in_4bit to False for CPU.")
            self.load_in_4bit = False

        try:
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_dir,
                max_seq_length=self.max_seq_length,
                dtype=None,
                load_in_4bit=self.load_in_4bit,
            )
            FastLanguageModel.for_inference(self.model)

            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            logger.info("Model loaded successfully.")
        except Exception:
            logger.exception("Failed to load model from %s", self.model_dir)
            raise

    def generate(
        self,
        messages: List[Dict[str, str]],
        config: GenerationConfig,
        stream: bool = True,
    ) -> str:
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )

        if self.device == "cuda":
            inputs = inputs.to("cuda")

        streamer = TextStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        ) if stream else None

        generation_kwargs = {
            "input_ids": inputs,
            "max_new_tokens": config.max_new_tokens,
            "top_p": config.top_p,
            "repetition_penalty": config.repetition_penalty,
            "do_sample": config.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "streamer": streamer,
            "use_cache": True,
        }

        if config.do_sample:
            generation_kwargs["temperature"] = config.temperature

        try:
            with torch.inference_mode():
                outputs = self.model.generate(**generation_kwargs)

            input_length = inputs.shape[1]
            generated_tokens = outputs[0][input_length:]
            return self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        except Exception:
            logger.exception("Generation failed")
            raise


def trim_history(messages: List[Dict[str, str]], max_turns: int) -> List[Dict[str, str]]:
    if max_turns <= 0:
        return messages

    system_message = messages[0:1]
    conversation = messages[1:]
    max_messages = max_turns * 2

    if len(conversation) <= max_messages:
        return messages

    return system_message + conversation[-max_messages:]


def print_help() -> None:
    print(
        "\nCommands:\n"
        "  /help     Show this help menu\n"
        "  /history  Show current conversation history\n"
        "  /clear    Clear conversation history\n"
        "  /exit     Exit chat\n"
        "\nAsk in Hindi, Hinglish, or English. The assistant will follow the user's language.\n"
    )


def print_history(messages: List[Dict[str, str]]) -> None:
    if len(messages) == 1:
        print("\nNo conversation yet.\n")
        return

    print("\nConversation history:")
    for idx, message in enumerate(messages[1:], start=1):
        role = message["role"].upper()
        content = message["content"].strip()
        print(f"\n[{idx}] {role}: {content}")
    print()


def chat_loop(
    engine: VedazInferenceEngine,
    system_prompt: str,
    config: GenerationConfig,
    max_history_turns: int,
) -> None:
    print("\n" + "=" * 64)
    print("Vedaz AI Astrologer - Interactive Chat")
    print("Type /help for commands. Type /exit to quit.")
    print("=" * 64 + "\n")

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break

        if not user_input:
            continue

        command = user_input.lower()
        if command in {"/exit", "exit", "quit", "/quit"}:
            print("Goodbye.")
            break
        if command in {"/help", "help"}:
            print_help()
            continue
        if command in {"/clear", "clear"}:
            messages = [{"role": "system", "content": system_prompt}]
            print("Conversation history cleared.")
            continue
        if command in {"/history", "history"}:
            print_history(messages)
            continue

        messages.append({"role": "user", "content": user_input})
        messages = trim_history(messages, max_history_turns)

        print("Vedaz: ", end="", flush=True)
        try:
            assistant_response = engine.generate(messages, config=config, stream=True)
            print()
        except Exception as exc:
            print("\nSorry, inference failed. Check logs for details.")
            logger.debug("User-facing generation error: %s", exc)
            messages.pop()
            continue

        messages.append({"role": "assistant", "content": assistant_response})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Vedaz AI Astrologer inference.")
    parser.add_argument(
        "--model_dir",
        type=str,
        default="outputs/qwen2.5-3b-vedaz-lora",
        help="Path to the LoRA adapter directory or merged model directory.",
    )
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--top_p", type=float, default=0.85)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    parser.add_argument("--max_history_turns", type=int, default=8)
    parser.add_argument("--system_prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--no_4bit", action="store_true", help="Disable 4-bit model loading.")
    parser.add_argument("--greedy", action="store_true", help="Use deterministic greedy decoding.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logs.")
    return parser.parse_args()


def main() -> None:
    global logger
    args = parse_args()
    logger = setup_logging(args.verbose)

    if not os.path.exists(args.model_dir):
        logger.error("Model directory does not exist: %s", args.model_dir)
        logger.error("Pass --model_dir with the path to your LoRA adapter or merged model.")
        sys.exit(1)

    config = GenerationConfig(
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        max_new_tokens=args.max_tokens,
        do_sample=not args.greedy,
    )

    engine = VedazInferenceEngine(
        model_dir=args.model_dir,
        max_seq_length=args.max_seq_length,
        load_in_4bit=not args.no_4bit,
    )

    chat_loop(
        engine=engine,
        system_prompt=args.system_prompt,
        config=config,
        max_history_turns=args.max_history_turns,
    )


if __name__ == "__main__":
    main()
