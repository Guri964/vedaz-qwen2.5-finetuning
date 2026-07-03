set -e
set -o pipefail

echo "=========================================="
echo " Vedaz Qwen Fine-Tuning Workspace Setup"
echo "=========================================="
echo ""

echo "[INFO] Creating project directories..."

DIRECTORIES=(
    "data"
    "dataset"
    "scripts"
    "src"
    "training"
    "inference"
    "deployment"
    "docs"
    "outputs"
    "logs"
    "models"
)

for DIR in "${DIRECTORIES[@]}"; do
    mkdir -p "$DIR"
    echo "✔ Created: $DIR/"
done

echo ""
echo "[INFO] Initializing Python packages..."

PYTHON_MODULES=(
    "src"
    "training"
    "inference"
)

for MODULE in "${PYTHON_MODULES[@]}"; do
    touch "$MODULE/__init__.py"
    echo "✔ Initialized: $MODULE/__init__.py"
done

echo ""
echo "[INFO] Creating .gitignore..."

cat > .gitignore <<EOF
# Python
__pycache__/
*.py[cod]
*.so

# Virtual Environment
.env
.venv/
venv/
ENV/

# Models
models/*
!models/.gitkeep

# Outputs
outputs/*
!outputs/.gitkeep

# Logs
logs/*
!logs/.gitkeep

# Dataset
dataset/*
!dataset/.gitkeep

# Data
data/*
!data/.gitkeep

# Training
wandb/
checkpoints/
*.pt
*.bin
*.safetensors
EOF

touch data/.gitkeep
touch dataset/.gitkeep
touch models/.gitkeep
touch outputs/.gitkeep
touch logs/.gitkeep

echo "✔ .gitignore created."

echo ""
echo "[INFO] Creating .env.example..."

cat > .env.example <<EOF
# Hugging Face
HF_TOKEN=

# Weights & Biases
WANDB_API_KEY=

# Model
MODEL_NAME=Qwen/Qwen2.5-3B-Instruct

# Dataset
RAW_DATA_PATH=data/vedaz_astrologer_finetune.jsonl

TRAIN_PATH=dataset/train.jsonl
VAL_PATH=dataset/validation.jsonl

# Output
OUTPUT_DIR=outputs/qwen2.5-vedaz-lora

# Training
MAX_SEQ_LENGTH=2048
BATCH_SIZE=4
GRAD_ACCUM_STEPS=4
LEARNING_RATE=2e-4
NUM_EPOCHS=3
SEED=42
EOF

echo "✔ .env.example created."

echo ""
echo "[INFO] Creating requirements.txt..."

cat > requirements.txt <<EOF
unsloth
torch
transformers
trl
datasets
accelerate
bitsandbytes
peft
sentencepiece
protobuf
huggingface_hub
wandb
python-dotenv
pandas
tqdm
rich
scikit-learn
EOF

echo "✔ requirements.txt created."

echo ""
echo "[INFO] Creating README..."

cat > README.md <<EOF
# Vedaz Qwen Fine-Tuning

Production-ready project for fine-tuning Qwen2.5 using LoRA on the Vedaz astrology dataset.

## Structure

- data/
- dataset/
- training/
- inference/
- deployment/
- docs/
- outputs/
- models/

## Setup

\`\`\`bash
python -m venv .venv
\`\`\`

Linux/macOS

\`\`\`bash
source .venv/bin/activate
\`\`\`

Windows

\`\`\`powershell
.venv\\Scripts\\activate
\`\`\`

Install dependencies

\`\`\`bash
pip install -r requirements.txt
\`\`\`
EOF

echo "✔ README.md created."

echo ""
echo "=========================================="
echo " Workspace Created Successfully!"
echo "=========================================="
echo ""
echo "Next Steps:"
echo "1. Copy your dataset into data/"
echo "2. Copy .env.example to .env"
echo "3. Create a virtual environment"
echo "4. Install dependencies"
echo "5. Start preprocessing and training"
echo ""