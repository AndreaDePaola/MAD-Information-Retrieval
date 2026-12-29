# Information Retrieval on ChroniclingAmericaQA (team M.A.D.)

Michelangelo Brusamarello, Andrea De Paola, Diego Meloni

Comparison of sparse retrieval (BM25, PL2, RM3), bi-encoders, a cross-encoder (MonoT5) and RAG on historical American newspapers with OCR noise.

- `IR Project-MAD.ipynb`: the whole pipeline (Google Colab or local)
- `IR RS Project Report - MAD.pdf`: report
- `Information-Retrieval-Project-Team-MAD.pdf`: slides

## Results

| System | Documents searched | Queries | MAP |
|---|---|---|---|
| BM25 | 131,921 | 50 | 0.598 |
| BM25, clean text and queries | 131,921 | 50 | 0.600 |
| BM25, clean text and queries + MonoT5 | 131,921 | 50 | 0.612 |
| BM25 | 300 | 347 | **0.947** |
| Bi-encoder (all-MiniLM-L6-v2) | 300 | 347 | 0.683 |

Only the rows with the same documents and queries can be compared. For RAG (100 questions), T5-FiD reaches F1 0.43 and exact match 0.30; the F1 of Flan-T5 (below 0.01) does not measure the model, because the input is cut at 512 tokens and the question, placed after the retrieved text, is almost always left out.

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
