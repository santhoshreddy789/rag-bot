# RAG bot

Build your first RAG app in Python, step by step. This repository
grows one small piece at a time, with tests at each step.

## What works today

The first step works: RAG bot loads local `.txt` files and splits
them into small numbered chunks that you can read in the terminal.

```bash
python -m rag_bot chunk examples/docs
```

Each chunk starts with a stable ID such as
`[guides/growing-tomatoes.txt#1]`. The part before `#` is the file's
path inside the folder you loaded, and the number counts chunks
within that file, starting at 1.

The second step turns those same chunks into embeddings — lists
of numbers made from each chunk's text:

```bash
python -m rag_bot embed examples/docs
```

Each line keeps the chunk's stable ID and adds its vector length
(384 values) plus a short preview of the first few numbers. Later
steps will search these chunks and answer questions with them.
Search does not exist yet.

## What it is

RAG bot is a teaching project. It shows how a RAG (retrieval
augmented generation) app is built, starting from plain local
text files. A RAG app finds relevant text first, then uses it
to answer a question. Step 1 has no search — just loading and chunking,
done well enough to build on. Step 2 adds one small local
embedding model and nothing else: no search, no stored vectors,
and no answers yet.

## Why it matters

A RAG app can only answer from text it has read. If files load
in a random order, or chunks lose track of which file they came
from, answers and citations become unreliable. This step keeps
the order fixed, keeps every chunk tied to its source file, and
gives errors you can act on. That boring groundwork is what
makes later answers trustworthy.

## How it works

The loader (`rag_bot/loader.py`) finds `.txt` files under the
path you give — one file, or a folder searched recursively. It
reads them as UTF-8, sorts them by their relative path, and
skips files with no text. Missing paths, non-`.txt` files,
bad UTF-8, and folders with no usable text all stop with a
short error message.

The chunker (`rag_bot/chunker.py`) counts words and applies one
simple rule:

- A chunk holds at most `--chunk-words` words (default 40).
- The next chunk starts `--overlap-words` words before the
  previous chunk ended (default 5), so a thought that crosses a
  boundary is repeated instead of lost.
- The last chunk of a file may be shorter.
- Chunk numbers restart at 1 for each file.

Worked example — with `--chunk-words 3 --overlap-words 1`, the
sentence "one two three four five six seven" becomes three
chunks: `one two three`, then `three four five`, then
`five six seven`. Overlap of 1 means each new chunk starts with
the last word of the chunk before it.

The same input always produces the same chunks in the same
order, which keeps tests and future citations stable.

The embedder (`rag_bot/embedder.py`) then sends all chunk texts
to the model in one batch, in input order, and pairs each
returned vector with its chunk's stable ID. If the model ever
returns a different number of vectors than it was given texts,
the command stops with an error instead of dropping or
mismatching a chunk. The model package is imported lazily, only
when you run `embed`, so `chunk` needs nothing extra installed.

## Step 2: Turn chunks into embeddings

An embedding is a short list of numbers — 384 numbers with the
model used here — that a model makes from a piece of text. The
model is trained so that texts with similar meanings tend to get
similar lists of numbers, and texts about different things tend
to get lists that differ more.

That matters because keyword matching only finds the exact words
you typed. Numbers can be compared: in a later step, a question
will be turned into numbers the same way, and the chunks whose
numbers are closest to the question's numbers will be treated as
the most relevant — even if they never use the question's exact
words. The same model must embed both sides. Chunk numbers made
by one model cannot be compared with question numbers made by
another, so this step uses one fixed local model,
`sentence-transformers/all-MiniLM-L6-v2`, running on your CPU
with no API key. The small batch interface behind it
(`TextEmbedder.embed`, which takes texts in order and returns
one vector per text) is the same interface a later step will use
for questions.

With your virtual environment active (see Setup and run below),
this is the one place to install the embedding packages and run
the command:

```bash
python -m pip install -e ".[embeddings]"
python -m rag_bot embed examples/docs
```

The `pip` command downloads the `sentence-transformers` library
and its dependencies, including PyTorch — a sizable download.
The first time you run `embed`, it downloads the model itself —
about 90 MB of weights — and caches it on your machine. Later
runs reuse that cache. To run with no network at all, set the
standard Hugging Face switch `HF_HUB_OFFLINE=1`, so the command
uses the cache only and fails with an error if the model was
never downloaded, instead of fetching it. On macOS and Linux:

```bash
HF_HUB_OFFLINE=1 python -m rag_bot embed examples/docs
```

On Windows PowerShell, set it first with
`$env:HF_HUB_OFFLINE = "1"`, then run the same command.

Nothing is stored in this step. The command prints one line per
chunk, in chunk order, with the chunk's ID, the vector's length,
and a preview of its first five values — the preview is not the
full vector:

```text
[getting-started.txt#1] (384 values; preview of first 5: [-0.0286, -0.0017, -0.0111, -0.0012, -0.0227])
[getting-started.txt#2] (384 values; preview of first 5: [0.0034, -0.0467, -0.0432, -0.0254, 0.0831])
```

The sample documents produce 16 such lines. The numbers in a
preview look random; you cannot read meaning from five numbers
by eye. Their job is to be compared, all 384 at a time, by code
in a later step.

Exercise: run the embed command with `--chunk-words 10
--overlap-words 2`. How many lines do you get now, and what
stayed the same on every line? Then set `HF_HUB_OFFLINE=1` and
run the embed command again with the defaults — does it still
work, and what does that tell you about where the model lives
after the first run?

## Setup and run

Every step needs Python 3.11 or newer. The chunk step needs no
runtime dependencies; the project uses only the Python standard
library for it. Step 2 adds an optional extra (see Step 2 above),
which installs a local embedding model and runs on your CPU with
no API key.

Clone the repository and go into it:

```bash
git clone https://github.com/santhoshreddy789/rag-bot.git
cd rag-bot
```

Check your Python version and create a virtual environment.
Use `py` on Windows and `python3` on macOS and Linux for these
steps. Inside the environment, use plain `python`.

Windows (PowerShell):

```powershell
py --version
py -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS and Linux:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
```

Then install the project and the dev tools:

```bash
python -m pip install -e ".[dev]"
```

For Step 2, install the embeddings extra and run the `embed`
command as shown in Step 2 above — this README keeps that install
and run in one place, and explains the downloads involved.

Now run the chunk command on the sample documents:

```bash
python -m rag_bot chunk examples/docs
```

The samples in [`examples/docs/`](examples/docs/) are original
texts written for this repository and released under CC0 — see
[`examples/README.md`](examples/README.md). To chunk your own
files, point the command at a `.txt` file or a folder instead.
Try smaller chunks with `--chunk-words 10 --overlap-words 2`.
The `embed` command accepts the same path and chunk options — see
Step 2 above for its install and run commands.

Run the tests and the linter with:

```bash
pytest -q
ruff check .
```

## Step 1 exercise

Write a short `.txt` file of your own (ten sentences is plenty)
in a new folder, then chunk it twice: first with the defaults,
then with `--chunk-words 5 --overlap-words 0`. How many chunks
do you get each time, and which words appear in more than one
chunk in the second run? Now try `--overlap-words 5` with
`--chunk-words 5` and read the error message — what rule did
you break?

