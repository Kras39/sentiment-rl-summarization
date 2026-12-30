"""
Two-phase training protocol for sentiment-preserving multilingual summarization.
Implements Section 3.4 from the paper:
- Phase 1: Supervised Fine-Tuning (SFT)
- Phase 2: PPO Reinforcement Learning
"""
import yaml
import torch
from torch.utils.data import DataLoader
from transformers import (
    MT5ForConditionalGeneration,
    AutoTokenizer,
    get_linear_schedule_with_warmup
)
from peft import get_peft_model, LoraConfig, TaskType
from trl import PPOTrainer, PPOConfig, AutoModelForSeq2SeqLM
from accelerate import Accelerator
from datasets import load_from_disk
from typing import Dict, Any, Optional
import os
from ..reward.composite_reward import CompositeRewardFunction


class SFTTrainer:
    """Phase 1: Supervised Fine-Tuning trainer."""
    
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.accelerator = Accelerator(
            mixed_precision=self.config['hardware']['mixed_precision']
        )
        
        # Initialize model and tokenizer
        self.model = MT5ForConditionalGeneration.from_pretrained(
            self.config['model']['base']
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config['model']['base']
        )
        
        # Add language-specific adapters if configured
        if self.config['model'].get('adapters', False):
            peft_config = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["q", "v"],
                lora_dropout=0.1,
                bias="none",
                task_type=TaskType.SEQ_2_SEQ_LM
            )
            self.model = get_peft_model(self.model, peft_config)
            self.model.print_trainable_parameters()
    
    def train(self):
        """Execute Phase 1: Supervised Fine-Tuning."""
        cfg = self.config['training']['phase1_sft']
        
        # Load datasets
        datasets = []
        for ds_name in cfg['datasets']:
            ds_path = f"data/{ds_name}"
            if os.path.exists(ds_path):
                datasets.append(load_from_disk(ds_path))
        
        if not datasets:
            raise FileNotFoundError("No datasets found. Run prepare_data.py first.")
        
        # Combine datasets
        from datasets import concatenate_datasets
        train_dataset = concatenate_datasets(datasets)
        
        # Tokenize
        def tokenize_function(examples):
            model_inputs = self.tokenizer(
                examples['text'],
                max_length=self.config['model']['max_length'],
                truncation=True,
                padding='max_length'
            )
            labels = self.tokenizer(
                examples['summary'],
                max_length=128,
                truncation=True,
                padding='max_length'
            )
            model_inputs['labels'] = labels['input_ids']
            return model_inputs
        
        tokenized_dataset = train_dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=train_dataset.column_names
        )
        
        # Create DataLoader
        dataloader = DataLoader(
            tokenized_dataset,
            batch_size=cfg['batch_size'],
            shuffle=True
        )
        
        # Optimizer and scheduler
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg['learning_rate']
        )
        
        num_training_steps = len(dataloader) * cfg['epochs']
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=cfg['warmup_steps'],
            num_training_steps=num_training_steps
        )
        
        # Prepare for distributed training
        self.model, optimizer, dataloader, scheduler = self.accelerator.prepare(
            self.model, optimizer, dataloader, scheduler
        )
        
        # Training loop
        self.model.train()
        global_step = 0
        patience_counter = 0
        best_loss = float('inf')
        
        for epoch in range(cfg['epochs']):
            epoch_loss = 0.0
            for batch in dataloader:
                outputs = self.model(**batch)
                loss = outputs.loss
                self.accelerator.backward(loss)
                
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                epoch_loss += loss.item()
                global_step += 1
            
            avg_loss = epoch_loss / len(dataloader)
            print(f"Epoch {epoch+1}/{cfg['epochs']} - Loss: {avg_loss:.4f}")
            
            # Early stopping
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                # Save checkpoint
                self.model.save_pretrained("models/sft_checkpoint")
                self.tokenizer.save_pretrained("models/sft_checkpoint")
            else:
                patience_counter += 1
                if patience_counter >= cfg['patience']:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        print("Phase 1 (SFT) completed successfully!")


class PPOTrainer:
    """Phase 2: PPO Reinforcement Learning trainer."""
    
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.accelerator = Accelerator(
            mixed_precision=self.config['hardware']['mixed_precision']
        )
        
        # Load SFT checkpoint
        sft_path = "models/sft_checkpoint"
        if not os.path.exists(sft_path):
            raise FileNotFoundError("SFT checkpoint not found. Run SFT training first.")
        
        # Initialize PPO model
        self.model = AutoModelForSeq2SeqLM.from_pretrained(sft_path)
        self.tokenizer = AutoTokenizer.from_pretrained(sft_path)
        self.ref_model = AutoModelForSeq2SeqLM.from_pretrained(sft_path)
        
        # Initialize reward function
        device = self.accelerator.device
        self.reward_fn = CompositeRewardFunction(
            weights=self.config['training']['phase2_rl']['reward_weights'],
            device=str(device)
        )
        
        # PPO configuration
        ppo_cfg = self.config['training']['phase2_rl']
        self.ppo_config = PPOConfig(
            learning_rate=self.config['training']['phase1_sft']['learning_rate'],
            mini_batch_size=4,
            batch_size=8,
            kl_coef=ppo_cfg['kl_beta'],
            gamma=ppo_cfg['lambda_gae'],
            cliprange=0.2,
            target_kl=0.1,
            ppo_epochs=4
        )
        
        self.ppo_trainer = PPOTrainer(
            self.ppo_config,
            self.model,
            ref_model=self.ref_model,
            tokenizer=self.tokenizer
        )
    
    def train(self):
        """Execute Phase 2: PPO Reinforcement Learning."""
        # Load dataset
        ds_path = "data/mlsum_de"
        if not os.path.exists(ds_path):
            raise FileNotFoundError("Dataset not found. Run prepare_data.py first.")
        
        dataset = load_from_disk(ds_path)
        
        # Training loop
        self.model.train()
        max_steps = 10000  # Adjust based on your needs
        
        for step in range(max_steps):
            # Sample batch
            batch = dataset[step % len(dataset)]
            source_text = batch['text']
            
            # Generate summary
            inputs = self.tokenizer(
                source_text,
                return_tensors="pt",
                max_length=self.config['model']['max_length'],
                truncation=True
            ).to(self.accelerator.device)
            
            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_length=128,
                    num_beams=4,
                    early_stopping=True
                )
            
            summary_text = self.tokenizer.decode(
                output_ids[0], skip_special_tokens=True
            )
            
            # Compute reward
            rewards = self.reward_fn.compute_reward(
                [source_text],
                [summary_text],
                lang='de'
            )
            
            # PPO update
            query_tensor = inputs['input_ids']
            response_tensor = output_ids
            
            stats = self.ppo_trainer.step(
                query_tensor,
                response_tensor,
                [rewards.item()]
            )
            
            if step % 100 == 0:
                print(f"Step {step}/{max_steps} - Reward: {rewards.item():.4f}")
            
            # Save checkpoint periodically
            if step % 1000 == 0:
                self.model.save_pretrained(f"models/ppo_checkpoint_{step}")
                self.tokenizer.save_pretrained(f"models/ppo_checkpoint_{step}")
        
        # Save final model
        self.model.save_pretrained("models/final")
        self.tokenizer.save_pretrained("models/final")
        print("Phase 2 (PPO) completed successfully!")
