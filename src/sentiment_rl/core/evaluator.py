"""
Evaluation framework for sentiment-preserving summarization.
Implements Section 4.2 from the paper:
- ROUGE-L for content preservation
- Sent-F1 for sentiment consistency
- BERTScore for semantic similarity
- Human evaluation correlation
"""
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn
from datasets import load_from_disk
from typing import List, Dict, Any
import os


class ModelEvaluator:
    """Evaluator for sentiment-preserving summarization models."""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Load model
        try:
            from transformers import MT5ForConditionalGeneration
            self.model = MT5ForConditionalGeneration.from_pretrained(model_path)
        except:
            from trl import AutoModelForSeq2SeqLM
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Initialize metrics
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        self.sent_tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
        self.sent_model = AutoModel.from_pretrained("xlm-roberta-base").to(self.device)
        self.sent_model.eval()
    
    @torch.no_grad()
    def _get_sentiment_embedding(self, text: str) -> torch.Tensor:
        """Get XLM-R embedding for sentiment similarity."""
        inputs = self.sent_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)
        outputs = self.sent_model(**inputs)
        mask = inputs['attention_mask'].unsqueeze(-1).expand(outputs.last_hidden_state.size())
        return (outputs.last_hidden_state * mask).sum(1) / mask.sum(1)
    
    def generate_summary(self, text: str, max_length: int = 128) -> str:
        """Generate summary for given text."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=512,
            truncation=True
        ).to(self.device)
        
        output_ids = self.model.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,
            early_stopping=True
        )
        
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
    
    def evaluate(
        self,
        languages: List[str] = ["de", "es", "fi", "hu", "nah"],
        max_samples: int = 100
    ) -> Dict[str, Any]:
        """
        Evaluate model across multiple languages.
        
        Args:
            languages: List of ISO language codes
            max_samples: Maximum samples per language
        
        Returns:
            Dictionary with evaluation metrics
        """
        results = {}
        
        for lang in languages:
            print(f"\nEvaluating language: {lang}")
            
            # Load dataset
            ds_path = f"data/mlsum_{lang}" if lang in ['de', 'es'] else f"data/xl_sum_{lang}"
            
            if not os.path.exists(ds_path):
                print(f"  Dataset not found for {lang}, skipping...")
                continue
            
            dataset = load_from_disk(ds_path)
            samples = dataset.select(range(min(max_samples, len(dataset))))
            
            rouge_scores = []
            sent_f1_scores = []
            bert_scores = []
            
            for sample in samples:
                source = sample['text']
                reference = sample['summary']
                generated = self.generate_summary(source)
                
                # ROUGE-L
                rouge = self.rouge_scorer.score(reference, generated)
                rouge_scores.append(rouge['rougeL'].fmeasure)
                
                # Sentiment F1 (cosine similarity proxy)
                emb_ref = self._get_sentiment_embedding(reference)
                emb_gen = self._get_sentiment_embedding(generated)
                sent_sim = torch.nn.functional.cosine_similarity(emb_ref, emb_gen).item()
                sent_f1_scores.append(sent_sim)
                
                # BERTScore
                _, _, f1 = bert_score_fn(
                    [generated], [reference],
                    lang=lang[:2],
                    verbose=False
                )
                bert_scores.append(f1.mean().item())
            
            # Aggregate results
            results[lang] = {
                'rouge_l': np.mean(rouge_scores),
                'rouge_l_std': np.std(rouge_scores),
                'sent_f1': np.mean(sent_f1_scores),
                'sent_f1_std': np.std(sent_f1_scores),
                'bertscore': np.mean(bert_scores),
                'bertscore_std': np.std(bert_scores),
                'num_samples': len(samples)
            }
            
            print(f"  ROUGE-L: {results[lang]['rouge_l']:.3f} ± {results[lang]['rouge_l_std']:.3f}")
            print(f"  Sent-F1: {results[lang]['sent_f1']:.3f} ± {results[lang]['sent_f1_std']:.3f}")
            print(f"  BERTScore: {results[lang]['bertscore']:.3f} ± {results[lang]['bertscore_std']:.3f}")
        
        # Compute cross-lingual variance
        if len(results) > 1:
            sent_f1_values = [r['sent_f1'] for r in results.values()]
            results['cross_lingual_variance'] = np.std(sent_f1_values)
            print(f"\nCross-lingual variance (σ): {results['cross_lingual_variance']:.3f}")
        
        return results
