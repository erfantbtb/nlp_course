import pandas as pd 
import numpy as np 
from typing import List


class NGram:
    def __init__(self,
                 N: int,
                 start_token: str = "<s> ", 
                 end_token: str = " </s>"):
        self.N = N
        self.start_token = start_token 
        self.end_token = end_token
        
        self.mode = "unigram" if N == 1 else "bigram"  
        self.counts = {}
        self.probabilities = {} 
        
    def train(self, sentences: List[str]): 
        if self.mode == "unigram":
            num_tokens = 0
            
            for sentence in sentences:
                sentence = self.start_token + sentence + self.end_token
                for token in sentence.split(" "):
                    num_tokens += 1
                    self.counts[token] = self.counts.get(token, 0) + 1 
            
            for key, value in self.counts.items():
                self.probabilities[key] = value / num_tokens
                    
        elif self.mode == "bigram":
            num_tokens = 0 
            
            for sentence in sentences:
                sentence = self.start_token + sentence + self.end_token 
                
                for i in range(len(sentence.split(" "))):
                    if i+1 == len(sentence.split(" ")):
                        break
                     
                    else:
                        num_tokens += 1
                        token = sentence.split(" ")[i: i+2]
                        token = token[0] + " " + token[1]
                        self.counts[token] = self.counts.get(token, 0) + 1
                        
            for key, value in self.counts.items():
                self.probabilities[key] = value / num_tokens        
                
        return self.counts, self.probabilities
             
    def predict(self, sentence: str):
        prob = 1
        if self.mode == "unigram":
            sentence = self.start_token + sentence + self.end_token
            for token in sentence.split(" "):
                prob = prob*self.probabilities[token]
                  
        elif self.mode == "bigram":
            sentence = self.start_token + sentence + self.end_token
            for i in range(len(sentence.split(" "))):
                if i+1 == len(sentence.split(" ")):
                    break
                    
                else:
                    token = sentence.split(" ")[i: i+2]
                    token = token[0] + " " + token[1]
                    prob = prob*self.probabilities[token]
        
        return prob 
    
    def perplexity(self, test):
        if self.mode == "unigram":
            pass
        
        elif self.mode == "bigram":
            pass
        
    def generate_random_sentences():
        pass
    
    def __str__(self):
        return 'NGram(N=' + str(self.N) + ", start_token=" + self.start_token + ", end_token=" + self.end_token + ")"
    

sentences = [
    "I am Sam",
    "Sam I am",
    "I am Sam",
    "I do not like green eggs and Sam"
]
example = "I am Sam"

model = NGram(N=2)

model_counts, model_probs = model.train(sentences)
model_predictions = model.predict(example)

print("=== COUNTS ===")
print(model_counts)

print("\n=== PROBABILITIES ===")
print(model_probs)

print("\n=== PREDICTION ===")
print(model_predictions)