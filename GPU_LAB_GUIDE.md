# GPU Lab Deployment Guide for SemEval Project

## 1. Prepare your files
I have updated your code to use **relative paths**. This means you can zip the entire `Sem_eval` folder, extract it anywhere in your lab machine, and it will work without modification.

**Files to include in your zip:**
- `train.py`, `dataset.py`, `requirements.txt`
- `task_b_training_set.parquet`, `task_b_validation_set.parquet`
- `saved_model/` (contains your current best weights and configs)

## 2. Environment Setup (In the GPU Lab)
Once you extract the files, run the following commands to set up the environment:

```bash
# Create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 3. Running the Model
To continue training or start a new run on the GPU:

```bash
# To resume training from your current saved_model:
python train.py --checkpoint_path saved_model --epochs 2 --batch_size 16

# To start fresh with CodeBERT-base:
python train.py --epochs 5 --batch_size 16

## 4. Generate Predictions (Submission)
Once you are happy with your trained model in `saved_model`, run the prediction script:

```bash
python predict.py --test_file task_b_test_set_sample.parquet --output_file submission.csv
```
```

> [!TIP]
> If the GPU has high memory, you can increase `--batch_size` to 32 or 64 to speed up training.

---

## Is this the "Best" Model?
**CodeBERT (`microsoft/codebert-base`) is currently one of the best models for this task.**
- **Why it's good:** Unlike standard BERT, CodeBERT was pre-trained on millions of lines of code. It understands structure, variables, and logic better than a natural language model.
- **Can it be better?** 
  - **GraphCodeBERT:** A slightly more advanced version that considers "Data Flow" (how variables change). It might give a 1-2% boost in accuracy.
  - **StarCoder / CodeLlama:** These are much larger models. They might perform better but require significantly more GPU memory (VRAM).
- **Recommendation:** Stick with CodeBERT first as it is very stable, fast, and highly effective for Authorship Attribution (Task B).

## Important Checklist before running:
- [ ] Check if `nvidia-smi` works to ensure GPU drivers are installed.
- [ ] Ensure you have enough disk space for the `.parquet` files.
- [ ] If the lab has no internet, you must manually transfer the `microsoft/codebert-base` files (or ensure they are already in `saved_model`).
