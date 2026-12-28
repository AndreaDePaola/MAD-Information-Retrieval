# Information Retrieval on ChroniclingAmericaQA (team M.A.D.)

Michelangelo Brusamarello, Andrea De Paola, Diego Meloni

Comparison of sparse retrieval (BM25, PL2, RM3), bi-encoders, a cross-encoder (MonoT5) and RAG on historical American newspapers with OCR noise.

- `IR Project-MAD.ipynb`: the whole pipeline (Google Colab or local)
- `IR RS Project Report - MAD.pdf`: report, as delivered
- `Information-Retrieval-Project-Team-MAD.pdf`: slides, as delivered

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

1. **Bi-encoders vs BM25 (section 5).** MAP 0.68 vs 0.59 is not a like-for-like comparison: the bi-encoders searched 300 documents (347 queries), BM25 searched all 131,921 (50 queries). The numbers do not show that bi-encoders are better; the notebook now has a cell that runs BM25 on the same 300 documents and queries, which gives the comparison to report.
2. **"Query preprocessing did not impact the performance" (section 4.2).** The notebook printed the result of the unprocessed queries twice. The real value for unprocessed documents with preprocessed queries is not known until the notebook is re-run.
3. **Relevant / non-relevant 1:1 test (sections 3.2 and 4.2).** The index was built again with the relevant documents only, so this test was never run. The larger gap found there comes from a smaller set of queries (174). The drop is also about 0.07, not 0.7.
4. **Number of queries (section 4.1).** The sparse pipelines and MonoT5 were evaluated on the first 50 queries, not on all 10,000. Clean BM25 with preprocessed queries (0.600) and plain BM25 (0.598) are practically equivalent, so neither "best model" nor "preprocessing is destructive" is supported by the data.
5. **RM3 on clean text (pipelines 4, 7 and 11).** The expansion terms came from the raw-text index. The notebook now uses the clean one.
6. **Exact term matching (sections 3.1 and 3.3).** `"Lincoln".name_index` does not restrict the search to the name index: `name_index` is a separate index, not a field, and PL2 is a weighting model, not an exact match. This is a likely reason for the drop of the expanded queries (MAP about 0.50).
7. **MonoT5 (section 4.2).** The model that brings MAP from 0.60 to 0.61 is the cross-encoder, not the bi-encoder.
8. **T5-FiD (section 3.2).** `t5fid_base_nq` is fine-tuned on Natural Questions, not on the questions of this dataset.
9. **Corpus size (section 3.2).** The corpus has about 132,000 documents; 10,000 is the number of queries.

The saved outputs of the notebook come from the previous version of the code and have to be regenerated.
