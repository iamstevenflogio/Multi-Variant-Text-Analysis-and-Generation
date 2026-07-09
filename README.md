# Multi-Variant Text Analysis and Generation

This project explores **three NLP approaches** on a large YouTube comments dataset: weakly supervised multi-label classification with BERT, autoregressive text generation with GPT, and adversarial text generation with a Text-GAN.[1] The pipeline starts with automatic label generation for `nostalgia`, `views`, and `korea`, then compares how different model families behave on classification and generation tasks.[1]

## Project Overview

The dataset was loaded from a personally scraped `youtube_comments.csv`, cleaned by removing empty text entries, and reduced to 99,998 valid comments with the columns `id`, `author`, and `text`.[1] Weak supervision was used to auto-label comments into three categories, producing 21,538 nostalgia labels, 3,132 views labels, and 8,332 korea labels before splitting the data into 79,998 training rows, 10,000 validation rows, and 10,000 test rows.[1]

## Objectives

- Build a **multi-label classifier** that detects nostalgia, views-related, and Korea-related comments.[1]
- Fine-tune a **GPT-based language model** to generate YouTube-style comments.[1]
- Implement a **Text-GAN** and compare its outputs against GPT.[1]
- Analyze the tradeoff between coherence, diversity, and training stability across model families.[1]

## Models Used

### 1. BERT for Multi-Label Classification

The classification model uses `bert-base-uncased` with 3 output labels in `multi_label_classification` mode.[1] Text was tokenized with the BERT tokenizer using truncation, padding to max length, and a maximum sequence length of 128 tokens.[1]

**Evaluation setup**
- Subset accuracy.[1]
- Micro precision, recall, and F1.[1]
- Macro precision, recall, and F1.[1]

### 2. GPT for Text Generation

The generative language model uses `distilgpt2`, chosen as a lighter GPT variant suitable for Colab training.[1] Text was tokenized with the GPT tokenizer, truncated to 128 tokens, and trained using causal language modeling with 3 epochs, batch size 8, and learning rate `5e-5`.[1]

**Reported GPT results**
- Validation loss decreased from 2.811828 to 2.697519 across 3 epochs.[1]
- Test loss was 2.655712604522705.[1]
- Test perplexity was 14.235126461350871.[1]

### 3. Text-GAN for Text Generation

The GAN pipeline used `wordpunct_tokenize`, a manually built vocabulary capped at 10,000 tokens, and fixed-length encoded sequences of length 20.[1] The generator mapped random noise to token logits, while the discriminator used embeddings and a GRU to classify sequences as real or fake.[1]

**GAN training setup**
- Vocabulary size: 10,000.[1]
- Max sequence length: 20.[1]
- Batch size: 64.[1]
- Epochs: 10.[1]

## Results

### Classification

BERT was configured with subset accuracy, micro metrics, and macro metrics for the three-label classification task.[1] The visible evaluation output confirmed prediction tensors with shapes `(10000, 3)` for logits, ground truth labels, and predicted labels, although the final numeric F1 values were not shown in the notebook output currently visible.[1]

### Generation

The GPT model produced more readable and comment-like outputs than the Text-GAN, including examples such as “I'm a little bit late but I love this.”, although some samples were still repetitive or emoji-heavy.[1] In contrast, GAN-generated samples were more fragmented and noisy, often mixing symbols, multilingual fragments, and weak sentence structure.[1]

### Automatic Metrics

| Model | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | Distinct-1 | Distinct-2 | Self-BLEU |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT | 0.0005 [1] | 0.0096 [1] | 0.0013 [1] | 0.0076 [1] | 0.4393 [1] | 0.7444 [1] | 0.0540 [1] |
| Text-GAN | 0.0001 [1] | 0.0045 [1] | 0.0000 [1] | 0.0045 [1] | 0.7380 [1] | 0.9937 [1] | 0.0192 [1] |

These results show that GPT produced outputs with better overlap and readability, while Text-GAN produced higher diversity but much lower coherence.[1]

## Key Findings

- BERT is the most appropriate architecture for the **classification** portion of the project because it uses contextual bidirectional encoding and label-oriented evaluation metrics.[1]
- GPT delivered the strongest **practical text generation** performance because autoregressive next-token prediction aligned better with natural language generation.[1]
- Text-GAN achieved very high diversity metrics, but its outputs were often incoherent and unstable because GAN training on discrete text sequences is difficult.[1]
- Tokenization mattered a lot: BERT and GPT benefited from pretrained tokenizers, while the GAN relied on a simpler word-level tokenization scheme with a shorter fixed sequence length.[1]

## Tech Stack

- Python[1]
- Pandas[1]
- Scikit-learn[1]
- PyTorch[1]
- Hugging Face Transformers and Datasets[1]
- NLTK[1]
- Google Colab with CUDA runtime[1]

## Repository Structure

```bash
your-project/
├── Multi-Variant Text Analysis and Generation.ipynb
├── youtube_comments.csv
└── README.md
```

## How to Run

1. Open the notebook in Google Colab.[1]
2. Upload or mount `youtube_comments.csv`.[1]
3. Run the preprocessing and weak labeling cells to prepare the dataset.[1]
4. Run the BERT section for multi-label classification.[1]
5. Run the GPT section for comment generation and perplexity evaluation.[1]
6. Run the GAN section for adversarial text generation and comparison.[1]

## Notes

The notebook includes checkpoint-saving logic for BERT, GPT, and GAN so retraining can be skipped after restart if saved weights already exist.[1] Because the visible notebook output is partially truncated, some final BERT metric values may need to be added manually if they are available in your full runtime logs.[1]

## Author

Steven Flogio  
Computer Science Student | NLP, Machine Learning, and Applied AI Projects
