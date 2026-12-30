"""
Composite Reward Function for Sentiment-Preserving Summarization
Implements Eq. 1 from Section 3.2:
R = 0.4*R_sent + 0.3*R_cont + 0.2*R_flu + 0.1*R_div
"""
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn

class CompositeRewardFunction:
    def __init__(self, weights=None, morph_complexity=None):
        self.weights = weights or {
            'sentiment': 0.4, 'content': 0.3, 
            'fluency': 0.2, 'diversity': 0.1
        }
        # Morphological complexity scores (MPW) from Section 3.3
        self.morph_complexity = morph_complexity or {
            'fi': 6.2, 'hu': 5.1, 'es': 3.4, 'de': 3.8
        }
        
        # Initialize XLM-R for sentiment embedding similarity
        self.sent_tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
        self.sent_model = AutoModel.from_pretrained("xlm-roberta-base")
        self.sent_model.eval()
        
        # ROUGE scorer for content retention
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    
    @torch.no_grad()
    def _get_embedding(self, text):
        inputs = self.sent_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        outputs = self.sent_model(**inputs)
        # Mean pooling over token embeddings
        mask = inputs['attention_mask'].unsqueeze(-1).expand(outputs.last_hidden_state.size())
        return (outputs.last_hidden_state * mask).sum(1) / mask.sum(1)
    
    def compute_reward(self, source_texts, summaries, lang='en'):
        rewards = []
        for src, sum_text in zip(source_texts, summaries):
            # R_sentiment: Cosine similarity of XLM-R embeddings
            emb_src = self._get_embedding(src)
            emb_sum = self._get_embedding(sum_text)
            r_sent = torch.nn.functional.cosine_similarity(emb_src, emb_sum).item()
            
            # R_content: Average of ROUGE-L and BERTScore
            rouge_scores = self.rouge_scorer.score(src, sum_text)
            r_rouge = rouge_scores['rougeL'].fmeasure
            
            _, _, f1_bert = bert_score_fn([sum_text], [src], lang=lang[:2], verbose=False)
            r_bert = f1_bert.mean().item()
            r_content = (r_rouge + r_bert) / 2.0
            
            # R_fluency: Inverse perplexity proxy (simplified)
            # In production, use a pretrained LM; here we approximate via length ratio
            len_ratio = min(len(sum_text.split()) / max(len(src.split()), 1), 1.0)
            r_fluency = len_ratio
            
            # R_diversity: Unique trigram ratio
            tokens = sum_text.lower().split()
            if len(tokens) < 3:
                r_diversity = 0.0
            else:
                trigrams = set(zip(tokens, tokens[1:], tokens[2:]))
                r_diversity = len(trigrams) / max(len(tokens) - 2, 1)
            
            # Dynamic weight adjustment for agglutinative languages (Section 3.3)
            mpw = self.morph_complexity.get(lang[:2], 3.0)
            sent_weight_adj = self.weights['sentiment'] * (mpw / 4.0)
            total_weight = sent_weight_adj + self.weights['content'] + \
                          self.weights['fluency'] + self.weights['diversity']
            
            r_total = (
                sent_weight_adj * r_sent + 
                self.weights['content'] * r_content + 
                self.weights['fluency'] * r_fluency + 
                self.weights['diversity'] * r_diversity
            ) / total_weight
            
            rewards.append(r_total)
        
        return torch.tensor(rewards, dtype=torch.float32)
