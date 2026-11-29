# Transformer Field Guide

An interactive study guide to this project's Italian → English Transformer notebook
(`runs/italiano-inglese-translation-transformer.ipynb`).

> Generated with Claude (Anthropic) as a study aid. The explanations were written by Claude;
> every number and visual comes from the scripts in `tools/`, which read this repository's
> notebook, data and trained weights.

## Open it

Open `index.html` in a browser. No build step and no server needed. It loads its fonts from
Google Fonts, and falls back to system fonts offline.

Notes, progress and flashcard boxes are saved in your browser's local storage, so they stay on
that browser and device.

## What's inside

| Section | Contents |
|---|---|
| Notebook walkthrough | All 25 code cells with line-by-line notes, self-check questions and saved outputs |
| Labs | Tokenizer, teacher-forcing shift, embedding space (3-D PCA of the trained embeddings), position vectors, one forward pass as matrices, attention calculator, real attention maps (M1b and M1c-1), mask explorer, shape and parameter tracer, output-layer probabilities, greedy decoding, BLEU/chrF calculator |
| Concepts & foundations | Attention, masks, positional information, training and evaluation; MLP → CNN → RNN → LSTM → attention → LLMs |
| Verified findings | Behaviour of the code checked by running it: mask handling in Keras 3, padding attention, tokenization quirks |
| Quizzes | 73 multiple-choice questions: a Quick quiz on every notebook cell and concept page, plus a Practice quiz page that mixes topics and brings back missed questions first. Every option explains why it's right or wrong |
| Flashcards | Spaced repetition over the project's key facts |

## Regenerating the data

| File | Script | Needs |
|---|---|---|
| `js/cells.js` | `python tools/extract_cells.py` | the notebook |
| `js/modeldata.js` | `python tools/extract_model.py` | the notebook, `data/raw/ita-eng/ita.txt`, `results/m1b.weights.h5`, `results/m1c1.weights.h5`, `results/*_test_outputs.csv` |

`extract_model.py` rebuilds the model from the notebook's own cells, loads the trained weights,
and checks that it reproduces the saved test translations before exporting anything (300/300 for
M1c-1 on the last run). It runs on the CPU and takes a few minutes.

Re-run both scripts after changing the notebook or retraining, or the guide will describe the
old code.

`js/quiz.js` is written by hand, not generated. Each question names the page it appears on
(`route`), the index of the correct option (`a`), and an explanation for every option. Options are
shuffled on screen. Quiz progress is stored by question `id`, so keep ids unchanged when you edit a
question.
