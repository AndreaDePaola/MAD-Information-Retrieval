# Information Retrieval on ChroniclingAmericaQA (team M.A.D.)

Michelangelo Brusamarello, Andrea De Paola, Diego Meloni

Comparison of sparse retrieval (BM25, PL2, RM3), bi-encoders, a cross-encoder (MonoT5) and RAG on historical American newspapers with OCR noise.

- `IR Project-MAD.ipynb`: the whole pipeline (Google Colab or local)
- `IR RS Project Report - MAD.pdf`: report, as delivered
- `Information-Retrieval-Project-Team-MAD.pdf`: slides, as delivered

## Results

| System | Documents searched | Queries | MAP |
|---|---|---|---|
| BM25 | 131,921 | 50 | 0.598 |
| BM25, clean text and queries | 131,921 | 50 | 0.600 |
| BM25, clean text and queries + MonoT5 | 131,921 | 50 | 0.612 |
| BM25 | 300 | 347 | **0.947** |
| Bi-encoder (all-MiniLM-L6-v2) | 300 | 347 | 0.683 |

Only the rows with the same documents and queries can be compared. For RAG (100 questions), T5-FiD reaches F1 0.43 and exact match 0.30; Flan-T5 does not give usable answers with this setup (F1 below 0.01).

## How to run it locally (Windows, NVIDIA GPU)

Keep the project outside OneDrive: the notebook downloads about 1.4 GB of data and writes several indexes next to itself.

```bash
conda create -n mad -c conda-forge python=3.11 openjdk=17
conda activate mad
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
jupyter notebook "IR Project-MAD.ipynb"
```

The check must print `True`. Start Jupyter from the activated environment, so that Java is found, and choose *Run All*. Reading the collection needs a lot of memory (about 12 GB were available on Colab).

## Corrections to the report and the slides

The PDFs are the delivered version. These statements need to be corrected:

1. **Bi-encoders vs BM25 (section 5).** MAP 0.68 vs 0.59 is not a like-for-like comparison: the bi-encoders searched 300 documents (347 queries), BM25 searched all 131,921 (50 queries). On the same 300 documents and queries BM25 reaches **0.947** against **0.683**: the conclusion is reversed, and the final suggestion to focus on "an encoding based approach" is not supported.
2. **"Query preprocessing did not impact the performance" (section 4.2).** The notebook printed the result of the unprocessed queries twice. The real MAP for unprocessed documents with preprocessed queries is 0.659, not 0.683: preprocessing the queries also lowers the result slightly.
3. **Relevant / non-relevant 1:1 test (sections 3.2 and 4.2).** The index was built again with the relevant documents only, so this test was never run. The correct values are 0.682 (nothing preprocessed), 0.627 (documents), 0.652 (queries) and 0.623 (both): the largest drop is about 0.06, not 0.7.
4. **Number of queries (section 4.1).** The sparse pipelines and MonoT5 were evaluated on the first 50 queries, not on all 10,000. Clean BM25 with preprocessed queries (0.600) and plain BM25 (0.598) are practically equivalent, so neither "best model" nor "preprocessing is destructive" is supported by the data.
5. **RM3 on clean text (pipelines 4, 7 and 11).** The expansion terms came from the raw-text index. The notebook now uses the clean one: the results change very little.
6. **Exact term matching (sections 3.1 and 3.3).** `"Lincoln".name_index` does not restrict the search to the name index: `name_index` is a separate index, not a field, and PL2 is a weighting model, not an exact match. This is a likely reason for the drop of the expanded queries (MAP about 0.50).
7. **MonoT5 (section 4.2).** The model that brings MAP from 0.60 to 0.61 is the cross-encoder, not the bi-encoder.
8. **T5-FiD (section 3.2).** `t5fid_base_nq` is fine-tuned on Natural Questions, not on the questions of this dataset.
9. **Corpus size (section 3.2).** The corpus has about 132,000 documents; 10,000 is the number of queries.
