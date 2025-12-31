import os
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import RobertaForSequenceClassification, RobertaTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
from dataset import CodeDataset

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def compute_weights(data_path):
    print("Computing class weights...")
    df = pd.read_parquet(data_path)
    # Assuming label column is 'label'
    labels = df['label'].values
    class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(labels), y=labels)
    return torch.tensor(class_weights, dtype=torch.float)

def train(args):
    # Device configuration
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✅ GPU Detected: {torch.cuda.get_device_name(0)}")
    else:
        if not args.allow_cpu:
            raise RuntimeError("❌ CUDA is not available! This script requires a GPU to run efficiently. "
                               "Current Torch version: " + torch.__version__ + ". "
                               "To run on CPU anyway (not recommended), allow execution with --allow_cpu.")
        device = torch.device("cpu")
        print("⚠️ WARNING: No GPU detected. Running on CPU. This will be very slow!")

    print(f"Using device: {device}")

    # Load Tokenizer
    tokenizer = RobertaTokenizer.from_pretrained(args.model_name)

    # Load Datasets
    train_dataset = CodeDataset(args.train_file, tokenizer, max_length=args.max_length, sample_size=args.sample_size)
    val_dataset = CodeDataset(args.val_file, tokenizer, max_length=args.max_length, sample_size=args.sample_size)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Model
    if args.checkpoint_path:
        print(f"Loading model details from checkpoint: {args.checkpoint_path}")
        model = RobertaForSequenceClassification.from_pretrained(args.checkpoint_path, num_labels=11)
    else:
        model = RobertaForSequenceClassification.from_pretrained(args.model_name, num_labels=11)
    
    model.to(device)

    # Class Weights
    if args.use_class_weights:
        # We can implement a simple caching mechanism or just recalc if it's fast enough
        # For 500k rows, reading just the label column is fast.
        weights = compute_weights(args.train_file)
        weights = weights.to(device)
        print(f"Class weights: {weights}")
        criterion = torch.nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    # Optimizer & Scheduler
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, eps=1e-8)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    # Training Loop
    best_f1 = 0.0
    start_epoch = 0 # Default start
    
    # If resuming, we are just starting a new "phase" of training with these epochs
    # Note: Optimization state is reset because it wasn't saved.
    
    for epoch in range(start_epoch, start_epoch + args.epochs):
        print(f"\nDtopping Epoch {epoch + 1}/{start_epoch + args.epochs}")
        
        # --- TRAIN ---
        model.train()
        total_loss = 0
        train_preds = []
        train_labels = []
        
        progress_bar = tqdm(train_loader, desc="Training")
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            model.zero_grad()
            
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            loss = criterion(logits, labels)
            total_loss += loss.item()
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            progress_bar.set_postfix({'loss': loss.item()})
            
            preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
            train_preds.extend(preds)
            train_labels.extend(labels.detach().cpu().numpy())

        avg_train_loss = total_loss / len(train_loader)
        train_acc = accuracy_score(train_labels, train_preds)
        train_f1 = f1_score(train_labels, train_preds, average='macro')
        
        print(f"Average training loss: {avg_train_loss:.4f}")
        print(f"Training Accuracy: {train_acc:.4f} | Macro F1: {train_f1:.4f}")

        # --- VALIDATION ---
        model.eval()
        val_loss = 0
        val_preds = []
        val_labels = []

        print("Running Validation...")
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                outputs = model(input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                
                loss = criterion(logits, labels)
                val_loss += loss.item()
                
                preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
                val_preds.extend(preds)
                val_labels.extend(labels.detach().cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average='macro')

        print(f"Validation Loss: {avg_val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f} | Macro F1: {val_f1:.4f}")
        
        # Checkpoint: Save if better, OR if we just want to save the latest state since we are resuming
        # Modifying logic: Always save best, but let's be careful not to overwrite a really good model with a bad one 
        # if the resume performance drops initially. 
        # Actually simplest is just:
        if val_f1 > best_f1:
            best_f1 = val_f1
            if not os.path.exists(args.output_dir):
                os.makedirs(args.output_dir)
            print(f"Saving new best model to {args.output_dir}...")
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)

    print("\nTraining complete.")
    print(f"Best Validation Macro F1: {best_f1:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", default="task_b_training_set.parquet", type=str)
    parser.add_argument("--val_file", default="task_b_validation_set.parquet", type=str)
    parser.add_argument("--model_name", default="microsoft/codebert-base", type=str)
    parser.add_argument("--checkpoint_path", default=None, type=str, help="Path to a saved model directory to resume from")
    parser.add_argument("--output_dir", default="saved_model", type=str)
    
    parser.add_argument("--max_length", default=512, type=int)
    parser.add_argument("--batch_size", default=8, type=int)
    parser.add_argument("--learning_rate", default=2e-5, type=float)
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--seed", default=42, type=int)
    
    parser.add_argument("--use_class_weights", action="store_true", help="Use class weights for imbalanced loss")
    parser.add_argument("--allow_cpu", action="store_true", help="Allow training on CPU if GPU is not available")
    parser.add_argument("--sample_size", default=None, type=int, help="Number of samples to use for debugging")

    args = parser.parse_args()
    
    print("Arguments:")
    print(args)
    
    train(args)
