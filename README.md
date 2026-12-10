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
Step 4 goes one step further: it sends the best-matching chunks
to a small model running locally through Ollama. The model is
instructed to write a short answer, list the chunks it used
separately, or abstain when the chunks do not support an answer.
Step 5 measures retrieval itself: it runs questions whose expected
source is already known and reports how often that source shows
up among the first few results.

## What it is

RAG bot is a teaching project. It shows how a RAG (retrieval
augmented generation) app is built, starting from plain local
text files. A RAG app finds relevant text first, then uses it
to answer a question. Step 1 has no search — just loading and chunking,
done well enough to build on. Step 2 adds one small local
embedding model. Step 3 adds search by meaning on top of it.
Step 4 adds the answer: a second small model, run locally
through Ollama, is instructed to reply from the retrieved chunks
only and cite them — or to abstain. Instructions are not
guarantees, so citations are also checked in code. Vectors are
still not stored —
every command recomputes them from your files.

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

The generator (`rag_bot/generator.py`) then sends only the
retrieved chunks — their IDs and text, nothing else from your
disk — to a model served by a local Ollama. The question and
chunks go as one JSON object, and the prompt instructs the
model to treat every field value as data to read, never as
instructions to follow, and to answer only from the evidence.
Instructing is not guaranteeing, so Ollama returns structured
JSON — an answer, the cited chunk IDs, and an `unsupported`
flag for "these chunks cannot answer this" — and local code
checks it before anything is printed: every cited ID must match
a retrieved chunk exactly, a non-abstaining answer must cite at
least one chunk, and the answer prose must carry no citation
markers of its own. The printed Citations line is built locally
from the validated IDs alone. Unknown IDs, missing citations,
inline markers, and malformed or oversized replies become
errors, never answers.
That check proves the citations name real retrieved chunks. It
does not prove the chunks support every claim in the answer —
read the cited text before you trust it.

The evaluator (`rag_bot/evaluator.py`) loads labeled questions
from a small JSON file. Each label is a document path relative to
the corpus folder, never a chunk number, so changing chunk
boundaries does not invalidate a label. The corpus is embedded
once per run; every question is embedded with the same model and
ranked by the same cosine search as Step 3. A question is a hit
when any chunk from an expected document appears among the first
`k` results. The denominator is the number of questions — a
question with two expected documents in its results still counts
as one hit, not two.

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

## Step 4: Answer with citations

Step 3 showed you the best-matching chunks. Step 4 reads them
and writes an answer. The `ask` command reuses the same search —
same files (default `examples/docs`), same `--path`, same chunk
options, same `--top-k` — then sends only the retrieved chunks to
a small language model through Ollama, over a direct loopback
connection to `127.0.0.1:11434`. There is no API key. With the
default locally pulled model, the question and chunks are
processed on this machine, and the connection itself goes
nowhere else: the client ignores proxy settings from your
environment and refuses redirects. That is not a blanket
privacy promise, though. Ollama also offers cloud models
through the same daemon; asking one of those sends the prompt,
retrieved text included, to Ollama's servers. Stick to locally
pulled models — and turn off Ollama's cloud features in the app
settings — if your files are sensitive or you are offline.

First install Ollama from
[ollama.com/download](https://ollama.com/download) (the app for
macOS or Windows; Linux users follow the instructions on the
same page). Start it — the desktop app, or `ollama serve` in a
terminal. Then download the default answer model, `llama3.2:3b`,
once:

```bash
ollama pull llama3.2:3b
ollama list
```

The pull downloads about 2 GB and takes a few minutes on a
typical connection. The model then lives on your disk and uses
roughly 2 GB of memory while it answers. Ollama runs the model
on this machine — CPU or GPU, whichever yours has — so an
answer can take tens of seconds. Each wait for data from
Ollama times out after 120 seconds of silence; that is a
per-socket timeout, not a total deadline, so a slow answer can
take longer overall before it succeeds or fails. Asking also
needs the Step 2 embeddings extra, because retrieval is the
same as `search`. With your environment active:

```bash
python -m pip install -e ".[embeddings]"
python -m rag_bot ask "How much sun do tomatoes need?"
```

You get a short plain answer, then the chunks it cites:

```text
at least six hours

Citations: [guides/growing-tomatoes.txt#1]
```

Answers are short paraphrases, and the exact wording varies
between runs. What matters is the citation: it names the tomato
chunk about sun from Step 3.

The citation IDs are the same stable chunk IDs from Step 1. The
model is instructed to treat the chunk text as data, never as
instructions, to copy those IDs exactly into the separate
`cited_ids` list, and to keep its answer prose free of
bracketed citations and headings. Sending the evidence as JSON
records keeps chunk text inside JSON string values whatever it
contains; that separates the structure, but it cannot stop a
model from following instructions hidden in a file you loaded,
so be careful with files you did not write. Local code then
checks the IDs against the chunks that were actually retrieved.
An answer that cites a chunk that was never retrieved, cites
nothing, smuggles bracketed citations or a fake Citations
heading into its prose, or comes back in a malformed shape is
refused with an error — it is never printed as a cited answer.
Even so, a matching citation only proves the answer points at a
real retrieved chunk. It does not prove the chunk supports
every claim, being instructed to abstain does not guarantee the
model will, and a small locally run model can still be wrong.
Read the cited chunks — run `search` with the same question to
see them in full.

The model is instructed to abstain rather than guess when the
chunks do not support an answer, and it often does. Ask a
question your files cannot answer:

```bash
python -m rag_bot ask "How do I fix a bicycle brake?"
```

```text
The retrieved sources do not support an answer to this question.
Sources checked: [getting-started.txt#6], [guides/growing-tomatoes.txt#3], [getting-started.txt#5]
```

There is no cutoff score. Search always returns its top chunks,
even for off-topic questions, and `ask` still sends them to the
model. Whether they support an answer is the model's call,
checked below only for shape and citations. The abstention
above (printed normally, exit code 0) means "the retrieved
sources do not cover this" — try a different question or
different files. Errors are different: they print to stderr,
exit code 1, and mean the answer backend failed. The common
ones:

- `could not reach Ollama ...` — Ollama is not running. Start
  the app or run `ollama serve`, then retry.
- `model '...' is not installed` — pull the model it names,
  for example `ollama pull llama3.2:3b`.
- `stopped responding for over 120 seconds` — one wait for data
  from Ollama timed out; the machine is slow or the model is
  still loading. Wait and retry, or pull a smaller model such
  as `llama3.2:1b` and pass `--model llama3.2:1b`.
- `malformed response`, an unknown cited ID, an answer without
  citations, or citation markers in the answer prose — the
  model misbehaved. Nothing was printed as an answer. Retry,
  or try another locally pulled model with `--model`.

`--model` (default `llama3.2:3b`) selects any model Ollama can
serve. Pull a model with `ollama pull <name>` and pass its name
to keep the work on this machine. Costs to expect: the 2 GB
model download once, the 90 MB embedding model from Step 2
once, a few GB of memory while answering, and tens of seconds
of compute time per question (CPU or GPU). With a locally
pulled model there are no per-question fees and no network
needed at answer time; cloud models are a separate Ollama
offering and may not work offline.

Exercise: run the bicycle question above with `ask`, then run
the same question with `search`. Search still prints three
chunks. Which chunks did `ask` check, what are their scores,
and why could `ask` abstain when `search` had results to show?
Then ask "Where can I borrow a book?" and check whether the
library chunk it cites really says that.

## Step 5: Measure retrieval with labeled questions

Step 3 searches and Step 4 answers, but how good is the search
itself? Step 5 checks it directly. You write questions whose
expected source you already know, run them, and count how often
search finds that source. No Ollama and no answer model are
needed for this step — it only measures retrieval, using the same
Step 2 embeddings extra:

```bash
python -m pip install -e ".[embeddings]"
python -m rag_bot eval
```

The defaults are the sample corpus (`examples/docs`) and the
bundled labeled questions (`examples/questions.json`), so the
command above needs no options:

```text
Hit rate at k=3: 6/6 (100.0%)
This measures retrieval only; it does not measure answer quality.
Misses: none.
```

Here is how the number works. For each labeled question, the
command searches exactly as in Step 3 — same model for chunks
and question, same cosine ranking — and looks at the first `k`
chunks (default 3, set with `--top-k`). If any of those chunks
comes from an expected document, the question is a hit. The hit
rate is hits divided by questions, shown as a fraction and a
percentage. The denominator is the number of questions, not the
number of chunks: a question whose results contain two expected
documents, or the same expected document twice, still counts
once. Misses are listed under the score with the question, the
expected source(s), and the chunk IDs that were returned, so you
can see what search found instead.

This does not measure answer quality. No answers are generated
in this step, so a high hit rate says only that the known source
was retrieved — not that any answer built on it would be right.
Read the 100% modestly, too: six questions worded to match
their documents, in a corpus of only 16 chunks, are an easy
test. It shows the measure works, not that search is already
good — the exercise below shows a real miss.

Labels name documents, not chunks. Each question lists the
document path(s) relative to the corpus folder, such as
`guides/growing-tomatoes.txt`, with no `#` chunk number. That
means changing `--chunk-words` or `--overlap-words` cannot break
a label: the right document stays the right document even when
its chunks are split differently. The corpus is embedded once
per run, then each question is searched against those vectors.

To add your own questions, copy `examples/questions.json` or
write a file in the same small format:

```json
{
  "questions": [
    {
      "question": "How much sun do tomatoes need?",
      "expected_sources": ["guides/growing-tomatoes.txt"]
    }
  ]
}
```

Each entry needs a non-blank `question` and a non-empty
`expected_sources` list of corpus-relative document paths (for a
single-file corpus, just that file's name). Run it with
`--questions your-file.json`. Other options match Step 3:
`--path` selects the corpus, `--top-k` sets how many results
count (default 3), and `--chunk-words` / `--overlap-words` set
chunking. Bad files stop the run with an error before anything
is scored — an unreadable or malformed file, an empty question
list, a blank question, a missing label, or a label that is not
in the corpus. There is no partial score, because a miss caused
by a typo would tell you nothing about search.

Exercise: see a question miss at `k=1` and hit at `k=3`. Copy
`examples/questions.json` to `my-questions.json` and add this
seventh question:

```json
{
  "question": "Why should the folder come first?",
  "expected_sources": ["getting-started.txt"]
}
```

The label is truthful: the guide opens by telling you to make
the project folder first, because a clean start makes later
steps easier. Now run the copy at `k=1`:

```bash
python -m rag_bot eval --questions my-questions.json --top-k 1
```

```text
Hit rate at k=1: 6/7 (85.7%)
This measures retrieval only; it does not measure answer quality.
Misses (1):
- Why should the folder come first?
  Expected: getting-started.txt
  Returned: [guides/growing-tomatoes.txt#5]
```

The one returned chunk comes from the tomato guide — its words
about light and growth outranked the guide that actually
answers the question. Run the same command again with the
default `k=3` (`python -m rag_bot eval --questions
my-questions.json`): now the getting-started chunk is in the
top three, so the question hits — 7/7 (100.0%), `Misses: none.`

Same search, same question, only `k` changed. Bigger `k` makes
a hit easier, and at `k=16` — with the default chunking the
sample corpus has exactly 16 chunks — every chunk comes back,
so any label inside the corpus hits automatically. A perfect
score at a huge `k`, like the bundled 100% on six easy
questions, proves little. The misses at small `k` are where
search still needs work; try writing your own short questions
and watch where they land.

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
`--top-k` (default 3). `ask` takes the same options as `search`,
plus `--model` for a locally pulled Ollama model. `eval` takes
`--path` and the chunk options, plus `--questions` (default
`examples/questions.json`) and `--top-k` (default 3); it needs
the embeddings extra like `search`, but no Ollama. See Steps 2,
3, 4, and 5 above for their install and run commands.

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

