# Darija retrieval: can search find the answer when the question is in Arabizi?

Most Moroccans type Darija in Latin letters (Arabizi) on WhatsApp, while business documents are in Arabic script, French or English. A RAG assistant for Moroccan users only works if its search step can bridge that gap. This repo measures how well it does.

**Result in one line:** off-the-shelf multilingual embedding models rank the right Arabic-script sentence first for at most 31% of Arabizi questions, and for at most 4% when the answer is in English. A transliterator learned from the training data plus keyword search gets 98% on the first task, and fine-tuning the smallest model for 3.5 minutes on a free T4 lifts the English task from 2% to 35%.

![Retrieval results](results/retrieval.png)

## The test

The [Darija Open Dataset](https://github.com/darija-open-dataset/dataset) (DODa) has 48,818 human-reviewed rows where the same sentence is written in Arabizi, in Darija in Arabic script, and in English. I split them 90/10 with the same seed as [darija-tokenizer-tax](https://github.com/leilacheikhee-web/darija-tokenizer-tax), so the 4,881 held-out rows are the same ones. Each held-out row is a question, and the right answer is the same row in another form, among all 4,881 candidates. A hit is any candidate whose normalized text equals the right one, so exact duplicates in the pool do not count as misses.

Three tasks:

| Task | What it stands for |
|---|---|
| Arabizi to Arabic script | a WhatsApp user searching Arabic-script documents |
| Arabizi to English | a WhatsApp user searching English documents |
| Arabic script to English | a question in Arabic script, documents in English |

## Results (recall@1, Tesla T4)

| Method | Arabizi to Arabic | Arabizi to English | Arabic to English |
|---|---:|---:|---:|
| BM25, words | 0.3% | 2.0% | 0.2% |
| BM25, character n-grams | 0.4% | 3.5% | 0.3% |
| Learned transliteration + BM25 words | 88.8% | | |
| **Learned transliteration + BM25 character n-grams** | **97.6%** | | |
| paraphrase-multilingual-MiniLM-L12-v2 | 1.5% | 1.3% | 11.2% |
| LaBSE | 17.1% | 3.5% | 26.5% |
| multilingual-e5-small | 20.9% | 2.3% | 9.8% |
| multilingual-e5-base | 13.9% | 2.7% | 18.4% |
| multilingual-e5-large | 23.2% | 3.5% | 24.9% |
| bge-m3 | 30.8% | 2.9% | 22.8% |
| Hybrid: transliteration + BM25 + bge-m3 (reciprocal rank fusion) | 63.1% | | |
| **multilingual-e5-small fine-tuned on DODa train** | **96.1%** | **34.6%** | **50.8%** |

Recall@5, recall@10, MRR@10 and queries per second for every row are in [results/retrieval.csv](results/retrieval.csv).

## What it shows

- **Off-the-shelf embeddings barely understand Arabizi.** Even the best of six open models, bge-m3, puts the right Arabic-script sentence first for 31% of Arabizi questions. Against English answers no model passes 4%. A RAG assistant built on them would miss most questions typed the way Moroccans actually type.
- **A cheap, explainable fix beats every model on the same-language task.** I learned an Arabizi-to-Arabic word lexicon from the training split (92% of training rows align word by word), with spelling rules for unseen words. Keyword search on the transliterated question finds the right sentence first 97.6% of the time, 3x better than bge-m3, at about 2,000 queries a second on a CPU.
- **Fine-tuning works, and it is fast.** One epoch of contrastive training (131,811 pairs, 1,030 steps, 207 seconds on a T4) took multilingual-e5-small from 20.9% to 96.1% on Arabizi to Arabic, from 2.3% to 34.6% on Arabizi to English and from 9.8% to 50.8% on Arabic to English.
- **The gain is not memorization.** 12.8% of held-out English sentences also appear in the training split. On only the held-out rows whose answer never appears in training, the fine-tuned model scores 96.5%, 36.0% and 52.2%, the same as or slightly above the full set.
- **Mixing a strong and a weak retriever hurts.** Fusing the transliteration search with bge-m3 drops recall@1 from 97.6% to 63.1%, because the weak model pushes wrong answers up. A hybrid only helps when both parts are good.

## How it works

- `darija_retrieval.py` holds everything: data loading and split, Arabic and Latin normalization, a sparse-matrix BM25, the learned transliterator, embedding retrieval with sentence-transformers in fp16, reciprocal rank fusion, and the fine-tuning loop.
- Fine-tuning is a plain PyTorch loop with a symmetric in-batch-negatives (InfoNCE) loss over all three directions, temperature 0.05, learning rate 3e-5 with warm-up and linear decay, batch 128, mixed precision. It does not depend on one sentence-transformers training API.
- Every run (36 in total) is logged to MLflow with its parameters and metrics, in a local SQLite store. `results/retrieval.csv` has the same numbers.
- `python darija_retrieval.py --smoke` runs the whole pipeline on a tiny synthetic dataset with a small random model, on a CPU, to test the code without a GPU or downloads.

## Limits

- DODa sentences are short and everyday. Real questions to a business are longer and use domain words.
- DODa's Arabizi follows its own conventions (3, 7, 9 for ع, ح, ق). Real WhatsApp spelling varies more, so the lexicon will miss more words in practice (it already misses 15% of held-out words and falls back to rules).
- This measures finding a parallel sentence, not answering a question from a document. It is the retrieval half of a RAG system, not the whole system.
- One fine-tuning run with one seed. The gains are large enough that seed noise does not change the conclusions, but the exact figures would move a little.

## Run it

```bash
pip install sentence-transformers scipy mlflow
python darija_retrieval.py        # downloads DODa and the models; about 8 minutes on a T4
python plot_retrieval.py
```

Run on Google Colab with a Tesla T4. Raw output is in [results/run_colab.txt](results/run_colab.txt).

## Data and license

DODa is licensed CC BY-NC 4.0. The script downloads it at run time and it is not copied into this repository.
