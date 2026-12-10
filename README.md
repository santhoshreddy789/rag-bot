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
within that file, starting at 1. Later steps will search these
chunks and answer questions with them. Those steps do not exist
yet.

## What it is

RAG bot is a teaching project. It shows how a RAG (retrieval
augmented generation) app is built, starting from plain local
text files. A RAG app finds relevant text first, then uses it
to answer a question. There is no AI model, no embedding, and no search in
this step — just loading and chunking, done well enough to build
on.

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

## Setup and run

Every step needs Python 3.11 or newer. There are no runtime
dependencies; the project uses only the Python standard library.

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

Now run the chunk command on the sample documents:

```bash
python -m rag_bot chunk examples/docs
```

The samples in [`examples/docs/`](examples/docs/) are original
texts written for this repository and released under CC0 — see
[`examples/README.md`](examples/README.md). To chunk your own
files, point the command at a `.txt` file or a folder instead.
Try smaller chunks with `--chunk-words 10 --overlap-words 2`.

Run the tests and the linter with:

```bash
pytest -q
ruff check .
```

## Exercise

Write a short `.txt` file of your own (ten sentences is plenty)
in a new folder, then chunk it twice: first with the defaults,
then with `--chunk-words 5 --overlap-words 0`. How many chunks
do you get each time, and which words appear in more than one
chunk in the second run? Now try `--overlap-words 5` with
`--chunk-words 5` and read the error message — what rule did
you break?

