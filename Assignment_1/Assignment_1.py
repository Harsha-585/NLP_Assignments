"""
NLP Assignment 1: N-Gram Language Models
Implementation following standard n-gram modeling practices
"""

import os
import re
import time
import json
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Set
import math
import numpy as np

# NLTK for preprocessing
try:
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    import nltk
    # Ensure required data is available
    try:
        stopwords.words('english')
    except:
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
except ImportError:
    print("Warning: NLTK not found. Install with: pip install nltk")
    stopwords = None
    WordNetLemmatizer = None


class TextPreprocessor:
    """Handles text preprocessing including cleaning, tokenization, and lemmatization"""
    
    def __init__(self):
        # Initialize NLTK components
        if stopwords:
            self.stop_words = set(stopwords.words('english'))
        else:
            self.stop_words = set()
        
        if WordNetLemmatizer:
            self.lemmatizer = WordNetLemmatizer()
        else:
            self.lemmatizer = None
    
    def clean(self, text: str) -> str:
        """Clean text: lowercase, remove non-ASCII and punctuation"""
        text = text.lower()
        # Remove non-ASCII characters
        text = text.encode('ascii', 'ignore').decode('ascii')
        # Remove punctuation
        import string
        text = text.translate(str.maketrans('', '', string.punctuation))
        # Normalize whitespace
        text = ' '.join(text.split())
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize and process: clean, remove stopwords, lemmatize"""
        # Clean text
        text = self.clean(text)
        
        # Split into tokens
        tokens = text.split()
        
        # Filter and process tokens
        processed = []
        for token in tokens:
            # Keep only alphabetic tokens
            if token.isalpha():
                # Skip stopwords
                if token not in self.stop_words:
                    # Apply lemmatization
                    if self.lemmatizer:
                        token = self.lemmatizer.lemmatize(token)
                    processed.append(token)
        
        return processed
    
    def load_articles_from_directory(self, directory: str) -> List[List[str]]:
        """Load and preprocess articles from text files"""
        articles = []
        files = sorted([f for f in os.listdir(directory) if f.endswith('.txt')])
        
        for filename in files:
            filepath = os.path.join(directory, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    text = f.read()
                    tokens = self.tokenize(text)
                    if tokens:
                        articles.append(tokens)
            except Exception as e:
                print(f"Error reading {filename}: {e}")
        
        return articles


def apply_rare_word_replacement(articles: List[List[str]], min_frequency: int = 2) -> Tuple[List[List[str]], Set[str]]:
    """
    Replace rare words with <UNK> token.
    Words appearing fewer than min_frequency times are replaced.
    
    Returns: (processed_articles, vocabulary)
    """
    # Count word frequencies
    word_freq = Counter()
    for article in articles:
        word_freq.update(article)
    
    # Build vocabulary of frequent words
    vocabulary = {word for word, count in word_freq.items() if count >= min_frequency}
    vocabulary.add('<UNK>')
    
    # Replace rare words
    processed_articles = []
    for article in articles:
        processed_article = [word if word in vocabulary else '<UNK>' for word in article]
        processed_articles.append(processed_article)
    
    print(f"Total unique words: {len(word_freq)}")
    print(f"Vocabulary (freq >= {min_frequency}): {len(vocabulary)}")
    
    return processed_articles, vocabulary


class NGramVocabularyBuilder:
    """Builds vocabulary of n-grams appearing in at least X% of articles"""
    
    def __init__(self, n: int, min_article_percent: float = 0.01):
        self.n = n
        self.min_article_percent = min_article_percent
        self.vocabulary = set()
    
    def extract_ngrams_from_tokens(self, tokens: List[str]) -> List[Tuple[str, ...]]:
        """Extract n-grams with appropriate padding"""
        # For unigrams: no padding
        # For bigrams/trigrams: pad with (n-1) start tokens and end token
        if self.n == 1:
            return [tuple([token]) for token in tokens]
        else:
            padded = ['<s>'] * (self.n - 1) + tokens + ['</s>']
            ngrams = []
            for i in range(len(padded) - self.n + 1):
                ngrams.append(tuple(padded[i:i + self.n]))
            return ngrams
    
    def build(self, articles: List[List[str]]) -> Set[Tuple[str, ...]]:
        """Build vocabulary from articles"""
        # Track which articles contain each n-gram
        ngram_article_count = defaultdict(int)
        
        for article in articles:
            # Get unique n-grams in this article
            article_ngrams = set(self.extract_ngrams_from_tokens(article))
            # Count article occurrence
            for ngram in article_ngrams:
                ngram_article_count[ngram] += 1
        
        # Filter by minimum article percentage
        min_articles = int(self.min_article_percent * len(articles))
        
        for ngram, count in ngram_article_count.items():
            if count >= min_articles:
                self.vocabulary.add(ngram)
        
        print(f"{self.n}-gram vocabulary built:")
        print(f"  Total unique n-grams: {len(ngram_article_count)}")
        print(f"  Selected (>= {min_articles} articles): {len(self.vocabulary)}")
        
        return self.vocabulary


class NGramCounter:
    """Counts n-gram occurrences within a filtered vocabulary"""
    
    def __init__(self, n: int, vocabulary: Set[Tuple[str, ...]]):
        self.n = n
        self.vocabulary = vocabulary
        self.ngram_counts = Counter()
        self.context_counts = Counter()
        self.total_count = 0
    
    def extract_ngrams(self, tokens: List[str]) -> List[Tuple[str, ...]]:
        """Extract n-grams with appropriate padding"""
        if self.n == 1:
            return [tuple([token]) for token in tokens]
        else:
            padded = ['<s>'] * (self.n - 1) + tokens + ['</s>']
            ngrams = []
            for i in range(len(padded) - self.n + 1):
                ngrams.append(tuple(padded[i:i + self.n]))
            return ngrams
    
    def count(self, articles: List[List[str]]):
        """Count n-grams in articles (only those in vocabulary)"""
        for article in articles:
            ngrams = self.extract_ngrams(article)
            
            for ngram in ngrams:
                # Only count if in vocabulary
                if ngram in self.vocabulary:
                    self.ngram_counts[ngram] += 1
                    self.total_count += 1
                    
                    # Track context for conditional probability  
                    if self.n > 1:
                        context = ngram[:-1]
                        self.context_counts[context] += 1
        
        print(f"Counted {self.total_count} n-grams from vocabulary")


class LaplaceSmoothing:
    """Laplace (Add-k) Smoothing Language Model"""
    
    def __init__(self, n: int, counter: NGramCounter, vocab_size: int, k: float = 1.0):
        self.n = n
        self.counter = counter
        self.k = k
        # Vocabulary size is the number of n-grams in the filtered vocabulary
        self.V = vocab_size
    
    def probability(self, ngram: Tuple[str, ...]) -> float:
        """Calculate smoothed probability of n-gram"""
        count = self.counter.ngram_counts.get(ngram, 0)
        
        if self.n == 1:
            # Unigram: P(w) = (C(w) + k) / (N + k*V)
            numerator = count + self.k
            denominator = self.counter.total_count + (self.k * self.V)
        else:
            # Higher-order: P(w|h) = (C(h,w) + k) / (C(h) + k*V)
            context = ngram[:-1]
            context_count = self.counter.context_counts.get(context, 0)
            numerator = count + self.k
            denominator = context_count + (self.k * self.V)
        
        return numerator / denominator if denominator > 0 else 0.0


class GoodTuringSmoothing:
    """Good-Turing Smoothing Language Model"""
    
    def __init__(self, n: int, counter: NGramCounter, vocab_size: int):
        self.n = n
        self.counter = counter
        self.V = vocab_size
        
        # Calculate frequency of frequencies
        self.freq_of_freq = Counter(counter.ngram_counts.values())
        self.total_ngrams = counter.total_count
        
        # N1 for unseen probability mass
        self.N1 = self.freq_of_freq.get(1, 1)
    
    def probability(self, ngram: Tuple[str, ...]) -> float:
        """Calculate probability using Good-Turing estimation"""
        count = self.counter.ngram_counts.get(ngram, 0)
        
        if count == 0:
            # Unseen n-gram
            if self.n == 1:
                # Unigram: P(unseen) = N1 / (N * V)
                return self.N1 / (self.total_ngrams * self.V)
            else:
                # Higher-order: P(unseen|context) = N1 / (C(context) * V)
                context = ngram[:-1]
                context_count = self.counter.context_counts.get(context, 0)
                if context_count == 0:
                    return 1e-10  # Unseen context
                return self.N1 / (context_count * self.V)
        else:
            # Seen n-gram: use Good-Turing discounting
            c = count
            nc = self.freq_of_freq.get(c, 0)
            nc_plus_1 = self.freq_of_freq.get(c + 1, 0)
            
            if nc_plus_1 > 0 and nc > 0:
                # Standard GT formula: c* = (c+1) * N(c+1) / N(c)
                c_star = (c + 1) * nc_plus_1 / nc
            else:
                # Fallback: use MLE count
                c_star = c
            
            # Normalize
            if self.n == 1:
                # Unigram: P(w) = c* / N
                return c_star / self.total_ngrams
            else:
                # Higher-order: P(w|h) = c* / C(h)
                context = ngram[:-1]
                context_count = self.counter.context_counts.get(context, 0)
                if context_count == 0:
                    return 1e-10
                return c_star / context_count


class PerplexityEvaluator:
    """Evaluates language model perplexity"""
    
    def __init__(self, n: int, model):
        self.n = n
        self.model = model
    
    def extract_ngrams(self, tokens: List[str]) -> List[Tuple[str, ...]]:
        """Extract n-grams for evaluation"""
        if self.n == 1:
            return [tuple([token]) for token in tokens]
        else:
            padded = ['<s>'] * (self.n - 1) + tokens + ['</s>']
            ngrams = []
            for i in range(len(padded) - self.n + 1):
                ngrams.append(tuple(padded[i:i + self.n]))
            return ngrams
    
    def calculate_perplexity(self, tokens: List[str]) -> float:
        """Calculate perplexity for a single article"""
        ngrams = self.extract_ngrams(tokens)
        
        if not ngrams:
            return float('inf')
        
        log_prob_sum = 0.0
        
        for ngram in ngrams:
            prob = self.model.probability(ngram)
            
            # Avoid log(0)
            if prob > 0:
                log_prob_sum += math.log(prob)
            else:
                log_prob_sum += math.log(1e-10)
        
        # Perplexity = exp(-1/N * sum(log P))
        perplexity = math.exp(-log_prob_sum / len(ngrams))
        return perplexity
    
    def evaluate_corpus(self, articles: List[List[str]]) -> float:
        """Calculate average perplexity across articles"""
        perplexities = []
        
        for article in articles:
            pp = self.calculate_perplexity(article)
            if not math.isinf(pp):
                perplexities.append(pp)
        
        return np.mean(perplexities) if perplexities else float('inf')


def main():
    """Main execution flow"""
    
    # Configuration
    train_dir = os.path.join('data', 'train', 'wikipedia')
    test_dirs = {
        'wikipedia': os.path.join('data', 'test', 'wikipedia'),
        'financial': os.path.join('data', 'test', 'financial'),
        'arxiv': os.path.join('data', 'test', 'arxiv')
    }
    
    # Check data availability
    if not os.path.exists(train_dir):
        print(f"Error: Training directory not found: {train_dir}")
        return
    
    print("="*80)
    print("N-GRAM LANGUAGE MODEL TRAINING AND EVALUATION")
    print("="*80)
    
    # Step 1: Load and preprocess training data
    print("\n[1] Loading training data...")
    preprocessor = TextPreprocessor()
    all_train_articles = preprocessor.load_articles_from_directory(train_dir)
    print(f"Loaded {len(all_train_articles)} training articles")
    
    # Step 2: Create validation split (first 100 articles)
    print("\n[2] Creating validation split...")
    val_size = 100
    val_articles = all_train_articles[:val_size]
    train_articles = all_train_articles[val_size:]
    print(f"Training: {len(train_articles)} articles")
    print(f"Validation: {len(val_articles)} articles")
    
    # Step 3: Apply rare word handling
    print("\n[3] Handling rare words...")
    train_articles, word_vocab = apply_rare_word_replacement(train_articles, min_frequency=2)
    print(f"Word vocabulary size: {len(word_vocab)}")
    
    # Step 4: Load test data
    print("\n[4] Loading test data...")
    test_data = {}
    for domain, test_dir in test_dirs.items():
        if os.path.exists(test_dir):
            articles = preprocessor.load_articles_from_directory(test_dir)
            # Apply UNK to test data
            processed = []
            for article in articles:
                proc_article = [w if w in word_vocab else '<UNK>' for w in article]
                processed.append(proc_article)
            test_data[domain] = processed
            print(f"  {domain}: {len(processed)} articles")
    
    # Add validation to test sets
    val_processed = []
    for article in val_articles:
        proc_article = [w if w in word_vocab else '<UNK>' for w in article]
        val_processed.append(proc_article)
    test_data['validation'] = val_processed
    
    # Step 5: Train models
    print("\n" + "="*80)
    print("TRAINING MODELS")
    print("="*80)
    
    results = {}
    
    for n in [1, 2, 3]:
        print(f"\n{'='*60}")
        print(f"{n}-GRAM MODELS")
        print(f"{'='*60}")
        
        # Build vocabulary
        print(f"\nBuilding {n}-gram vocabulary...")
        vocab_builder = NGramVocabularyBuilder(n=n, min_article_percent=0.01)
        start_time = time.time()
        ngram_vocab = vocab_builder.build(train_articles)
        vocab_time = time.time() - start_time
        print(f"Vocabulary built in {vocab_time:.2f}s")
        
        # Count n-grams
        print(f"\nCounting {n}-grams...")
        counter = NGramCounter(n=n, vocabulary=ngram_vocab)
        start_time = time.time()
        counter.count(train_articles)
        count_time = time.time() - start_time
        print(f"Counting completed in {count_time:.2f}s")
        
        # Train Laplace model
        print(f"\nTraining Laplace model (k=1.0)...")
        laplace_model = LaplaceSmoothing(
            n=n,
            counter=counter,
            vocab_size=len(ngram_vocab),
            k=1.0
        )
        
        # Train Good-Turing model
        print(f"Training Good-Turing model...")
        gt_model = GoodTuringSmoothing(
            n=n,
            counter=counter,
            vocab_size=len(word_vocab)  # Use word vocab for GT
        )
        
        # Evaluate models
        print(f"\nEvaluating models...")
        laplace_eval = PerplexityEvaluator(n=n, model=laplace_model)
        gt_eval = PerplexityEvaluator(n=n, model=gt_model)
        
        for domain, articles in test_data.items():
            print(f"\n  Evaluating on {domain}...")
            
            # Laplace
            start_time = time.time()
            laplace_pp = laplace_eval.evaluate_corpus(articles)
            laplace_time = time.time() - start_time
            
            # Good-Turing
            start_time = time.time()
            gt_pp = gt_eval.evaluate_corpus(articles)
            gt_time = time.time() - start_time
            
            results[f"{n}gram_laplace_{domain}"] = {
                'perplexity': laplace_pp,
                'time': laplace_time
            }
            results[f"{n}gram_good_turing_{domain}"] = {
                'perplexity': gt_pp,
                'time': gt_time
            }
            
            print(f"    Laplace:      {laplace_pp:12.2f} ({laplace_time:.2f}s)")
            print(f"    Good-Turing:  {gt_pp:12.2f} ({gt_time:.2f}s)")
    
    # Print summary table
    print("\n" + "="*80)
    print("PERPLEXITY RESULTS SUMMARY")
    print("="*80)
    print(f"\n{'Model':<25} {'Validation':<15} {'Wikipedia':<15} {'Financial':<15} {'ArXiv':<15}")
    print("-"*95)
    
    for n in [1, 2, 3]:
        for smoothing in ['laplace', 'good_turing']:
            model_name = f"{n}gram_{smoothing}"
            
            perps = []
            for domain in ['validation', 'wikipedia', 'financial', 'arxiv']:
                key = f"{model_name}_{domain}"
                if key in results:
                    perps.append(results[key]['perplexity'])
                else:
                    perps.append(float('inf'))
            
            print(f"{model_name:<25} {perps[0]:<15.2f} {perps[1]:<15.2f} {perps[2]:<15.2f} {perps[3]:<15.2f}")
    
    # Save results
    results_file = 'results.json'
    with open(results_file, 'w') as f:
        # Convert to serializable format
        serializable_results = {}
        for key, value in results.items():
            serializable_results[key] = {
                'perplexity': float(value['perplexity']),
                'time': float(value['time'])
            }
        json.dump(serializable_results, f, indent=2)
    
    print(f"\nResults saved to {results_file}")
    print("\nExecution complete!")


if __name__ == "__main__":
    main()
