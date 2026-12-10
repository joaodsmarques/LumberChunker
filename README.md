# LumberChunker 🪓
This is the official repository for the paper [LumberChunker: Long-Form Narrative Document Segmentation](
https://doi.org/10.48550/arXiv.2406.17526) by André V. Duarte, João D.S. Marques, Miguel Graça, Miguel Freire, Lei Li and Arlindo L. Oliveira<br>

**Quick links:**  
[Paper](https://doi.org/10.48550/arXiv.2406.17526) | [Blog Post](https://avduarte333.github.io/projects/lumberchunker/) | [GutenQA Dataset](https://huggingface.co/datasets/LumberChunker/GutenQA)

> **Original implementation, as in the paper:** [`Code/LumberChunker-Segmentation.py`](Code/LumberChunker-Segmentation.py)
>
> **New (2026):** we have made it easier to adapt LumberChunker to your needs. You can find it in [`lumberchunker/`](lumberchunker/), as a:
> - Python library
> - Command-line tool
> - Small browser app (demo)

LumberChunker is a method leveraging an LLM to dynamically segment documents into semantically independent chunks. It iteratively prompts the LLM to identify the point within a group of sequential passages where the content begins to shift.

![GitHub Logo](LumberChunker_pipeline.png)


---
## 🚀 Using the 2026 version

You need Python 3.10 or newer, and no other dependencies.

```bash
git clone https://github.com/joaodsmarques/LumberChunker.git
cd LumberChunker
pip install -e .
```

**Command line**

```bash
export GEMINI_API_KEY=your-key   # or OPENAI_API_KEY with --provider openai
lumberchunker segment book.txt --provider gemini --model YOUR_MODEL_ID --output chunks.json
```

Input can be TXT, Markdown, JSON, EPUB or PDF. Use `--format csv` or `--format txt` for other outputs,
and `--checkpoint checkpoint.json` (then `--resume`) to continue a run after an interruption.
To try it without an API key: `lumberchunker segment examples/station.txt --output demo.json`.

**Python library**

```python
from lumberchunker import GeminiProvider, load_document, segment

result = segment(load_document("book.txt"), GeminiProvider(model="YOUR_MODEL_ID"))
for chunk in result["chunks"]:
    print(chunk["text"])
```

**Browser app (demo):** `lumberchunker serve --open` opens a small local app to try LumberChunker on your own text.

The 2026 version fixes a few edge cases of the original script, so its chunks will not exactly match the paper's.
[Methodology](docs/METHODOLOGY.md) explains the differences. The [full guide](docs/USAGE.md) covers
all options, custom models, and Docker.

<details>
<summary><b>Run the original paper script</b></summary>

⚠ Whether using Gemini or ChatGPT, add your API key / (Project ID, Location) in `Code/LumberChunker-Segmentation.py` first.

```
python LumberChunker-Segmentation.py --out_path <output directory path> --model_type <Gemini | ChatGPT> --book_name <target book name>
```
</details>

---

### 📚 [GutenQA](https://huggingface.co/datasets/LumberChunker/GutenQA)
GutenQA consists of book passages manually extracted from Project Gutenberg and subsequently segmented using LumberChunker.<br>
It features: **100 Public Domain Narrative Books** and **30 Question-Answer Pairs** per Book.<br>

The dataset is organized into the following columns:
- `Book Name`: The title of the book from which the passage is extracted.
- `Book ID`: A unique integer identifier assigned to each book.
- `Chunk ID`: An integer identifier for each chunk of the book. Chunks are listed in the sequence they appear in the book.
- `Chapter`: The name(s) of the chapter(s) from which the chunk is derived. If LumberChunker merged paragraphs from multiple chapters, the names of all relevant chapters are included.
- `Question`: A question pertaining to the specific chunk of text. Note that not every chunk has an associated question, as only 30 questions are generated per book.
- `Answer`: The answer corresponding to the question related to that chunk.
- `Chunk Must Contain`: A specific substring from the chunk indicating where the answer can be found. This ensures that, despite the chunking methodology, the correct chunk includes this particular string.



---
### 📖 GutenQA Alternative Chunking Formats (Used for Baseline Methods)
We also release the same corpus present on GutenQA with different chunk granularities.
- [Paragraph](https://huggingface.co/datasets/LumberChunker/GutenQA_Paragraphs): Books are extracted manually from Project Gutenberg. This is the format of the extraction prior to segmentation with LumberChunker.
- [Recursive Chunks](https://huggingface.co/datasets/LumberChunker/GutenQA_Recursive): Documents are segmented based on a hierarchy of separators such as paragraph breaks, new lines, spaces, and individual characters, using Langchain's [RecursiveCharacterTextSplitter](https://api.python.langchain.com/en/latest/character/langchain_text_splitters.character.RecursiveCharacterTextSplitter.html) function.
- [Semantic Chunks](https://huggingface.co/datasets/LumberChunker/GutenQA_Semantic): Paragraph Chunks are embedded with OpenAI's text-ada-embedding-002. Text is segmented by identifying break points based on significant changes in adjacent chunks embedding distances.
- [Propositions](https://huggingface.co/datasets/LumberChunker/GutenQA_Propositions): Text is segmented as introduced in the paper [Dense X Retrieval](https://arxiv.org/abs/2312.06648). Generated questions are provided along with the correct Proposition Answer.


---
### 🤝 Compatibility
LumberChunker is compatible with any LLM with strong reasoning capabilities.<br>
- In our code, we provide implementation for Gemini and ChatGPT, but in fact models like LLaMA-3, Mixtral 8x7B or Command+R can also be used.<br>


---
## 💬 Citation

If you find this work useful, please consider citing our paper:

```bibtex
@inproceedings{duarte-etal-2024-lumberchunker,
    title = "{L}umber{C}hunker: Long-Form Narrative Document Segmentation",
    author = "Duarte, Andr{\'e} V.  and Marques, Jo{\~a}o DS  and Gra{\c{c}}a, Miguel  and Freire, Miguel  and Li, Lei  and Oliveira, Arlindo L.",
    editor = "Al-Onaizan, Yaser  and Bansal, Mohit  and Chen, Yun-Nung",
    booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2024",
    month = nov,
    year = "2024",
    address = "Miami, Florida, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.findings-emnlp.377/",
    doi = "10.18653/v1/2024.findings-emnlp.377",
    pages = "6473--6486"
}
```



---
## License

[MIT](LICENSE)
