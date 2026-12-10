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
(384 values) plus a short preview of the first few numbers. Step 3
searches these chunks by meaning and shows the best matches.
Answering questions with a generated reply comes later.

## What it is

RAG bot is a teaching project. It shows how a RAG (retrieval
augmented generation) app is built, starting from plain local
text files. A RAG app finds relevant text first, then uses it
to answer a question. Step 1 has no search — just loading and chunking,
done well enough to build on. Step 2 adds one small local
embedding model. Step 3 adds search by meaning on top of it.
Still no stored vectors and no generated answers yet.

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

The retriever (`rag_bot/retriever.py`) embeds your question with
the same model and the same batch embedder, then scores every
chunk against it. The score is cosine similarity: how closely
two lists of numbers point in the same direction, from -1 to 1.
It computes every score exactly, in memory, and prints the best
matches first. Equal scores keep the original chunk order, so
the same question always gives the same ranking. Nothing is
stored, and there is no cutoff score: the best matches are
shown even when they are weak.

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

## Step 3: Search chunks by meaning

Step 3 finds the chunks whose meaning is closest to your
question. It uses the same local model as Step 2 for both the
chunks and the question, so their numbers can be compared. You
do not need Ollama for this step. There is no API key, and the
model runs on your own machine.

Keyword search looks for the exact words you typed. It would
miss a chunk that says "sunniest spot" when your question asks
about "sun". This step works differently. It turns your
question into numbers with the same model, then compares those
numbers with the numbers for each chunk. The comparison is
cosine similarity: how closely two lists of numbers point in
the same direction. Every chunk is scored exactly, in memory,
and the best matches come first. No database is involved, and
nothing is stored.

The score is not confidence. A score of 0.7131 does not mean
"71% sure." Scores only rank chunks against each other. The
best chunk is always shown first, even when your question has
nothing to do with your files, because there is no cutoff
score. Always read the text before you trust a match.

Run this with the sample files. The default path is
`examples/docs`, so you do not need a `--path` option:

```bash
python -m pip install -e ".[embeddings]"
python -m rag_bot search "How much sun do tomatoes need?"
```

The install line is the same one from Step 2. It installs
NumPy, sentence-transformers, and PyTorch. The first run
downloads the model itself — about 90 MB of weights — and
caches it on your machine. Later runs reuse that cache. After
the first run you can set `HF_HUB_OFFLINE=1` to run with no
network at all.

You get the best matching chunks, each with its source ID and
score:

```text
[guides/growing-tomatoes.txt#1] (score: 0.7131)
Growing tomatoes in a sunny corner Tomatoes want warmth, steady water, and as much sun as you can give them. Choose the sunniest spot in the garden, ideally one that gets at least six hours of direct light each day.

[guides/growing-tomatoes.txt#2] (score: 0.5824)
of direct light each day. Dig a hole deeper than the pot the plant came in, because tomatoes grow extra roots along buried stems. Set the plant in, firm the soil gently around it, and water well right away. Push

[guides/growing-tomatoes.txt#4] (score: 0.3161)
add a thick layer of mulch to keep the soil cool and moist. Check the leaves every few days for yellow spots or holes, and pick off anything that looks unhealthy. With luck and patience, the first ripe fruit should
```

The top chunk is the known source for your question: the
tomato guide chunk about sun. The number in brackets is the
chunk ID from Step 1, so you can see exactly where the text
came from.

By default only the top 3 chunks are shown. Use `--top-k` to
show more or fewer. The count is capped at the number of
chunks available, so `--top-k 99` shows every chunk rather
than failing. The search command takes its path with `--path` (not
positionally, as `chunk` and `embed` do), and accepts the same
`--chunk-words` and `--overlap-words` options:

```bash
python -m rag_bot search "How much sun do tomatoes need?" --top-k 5
python -m rag_bot search "Where can I borrow a book?" --path examples/docs --chunk-words 40 --overlap-words 5
```

Exercise: ask a question your files cannot answer, such as
`python -m rag_bot search "How do I fix a bicycle brake?"`.
Search still shows three chunks. Look at the scores and read
the text. What does the score tell you, and what does it not
tell you?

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

For Steps 2 and 3, install the embeddings extra and run the
`embed` or `search` command as shown above — this README keeps
that install and run in one place, and explains the downloads
involved.

Now run the chunk command on the sample documents:

```bash
python -m rag_bot chunk examples/docs
```

The samples in [`examples/docs/`](examples/docs/) are original
texts written for this repository and released under CC0 — see
[`examples/README.md`](examples/README.md). To chunk your own
files, point the command at a `.txt` file or a folder instead.
Try smaller chunks with `--chunk-words 10 --overlap-words 2`.
The `embed` command accepts the same path and chunk options as
`chunk`. `search` takes its path with `--path` instead of
positionally, accepts the same chunk options, and also takes
`--top-k` (default 3). See Step 2 and Step 3 above for their
install and run commands.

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

