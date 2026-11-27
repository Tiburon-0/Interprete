/* Concept library, foundations track, verified findings, paper check, roadmap, flashcards. */
window.CONCEPTS = [
{ id: "seq2seq", title: "Encoder–decoder & teacher forcing", tag: "Core",
  body: `
<p>Translation maps a sequence to a sequence of a different length. The <b>encoder</b> reads the whole source and produces one vector per source token. The <b>decoder</b> writes the target one token at a time, each step conditioned on (a) the encoder's vectors and (b) the target tokens produced so far.</p>
<p><b>Teacher forcing</b> is how you train that in parallel. Instead of letting the decoder generate during training, you feed it the <i>correct</i> previous words and ask it to predict the next word at every position at once:</p>
<table class="mini"><tr><th>decoder input</th><td>[start]</td><td>have</td><td>you</td><td>finished</td></tr><tr><th>target</th><td>have</td><td>you</td><td>finished</td><td>[end]</td></tr></table>
<p>One forward pass trains all positions together. The cost is <b>exposure bias</b>: at inference the decoder reads its own (possibly wrong) words, a situation it never practised.</p>
<p><b>In your code:</b> the markers in the load cell, the 21-long English vectorizer, and <code>english[:, :-1]</code> / <code>english[:, 1:]</code> in <code>preprocess</code>.</p>`,
  qs: [["Why can teacher forcing train all positions in one pass, while inference needs one pass per word?", "In training the whole correct target is known up front, so every position's input is available at once (the causal mask stops each position from seeing its own answer). At inference each next input is the model's own previous output, which doesn't exist until that step runs."]] },

{ id: "tokenization", title: "Tokenization, vocabulary, [UNK]", tag: "Data",
  body: `
<p>A model sees integers, not text. <b>Tokenization</b> splits text into units and maps each to an id.</p>
<ul>
<li><b>Word-level</b> (yours): simple and readable. Every unseen or rare word becomes <code>[UNK]</code>, and each inflection (<i>parlo, parli, parla, parliamo…</i>) is a separate entry that has to be learned separately.</li>
<li><b>Character-level:</b> no unknown words, but sequences get 5–6× longer and attention cost grows with length².</li>
<li><b>Subword</b> (BPE, SentencePiece, used by M2 and most modern models): frequent words stay whole and rare words split into known pieces (<i>parl + iamo</i>). There are effectively no unknowns and the vocabulary is compact.</li>
</ul>
<p>Your vocabulary: Italian capped at 15,000 (14,998 words + padding + [UNK]), covering 98.82% of occurrences; English 13,760, which fits entirely. The default standardizer strips apostrophes, merging <i>l'uomo</i> into <i>luomo</i>. A subword tokenizer or replacing apostrophes with a space would fix that.</p>`,
  qs: [["Name one advantage word-level tokens give you for error analysis.", "Each token is a whole word, so attention maps and errors are directly readable (\"the model dropped 'lui'\") without reassembling subword pieces."]] },

{ id: "positional", title: "Positional information", tag: "Core",
  body: `
<p>Self-attention is <b>permutation-invariant</b>: shuffle the input tokens and each token's output is unchanged except for its position in the list. Word order must be injected separately.</p>
<ul>
<li><b>Learned positional embeddings</b> (yours, and BERT/GPT-2): a trainable vector per position, added to the token embedding. Simple, but limited to the positions seen in training (0–19 here).</li>
<li><b>Sinusoidal encodings</b> (Vaswani et al.): fixed sine/cosine waves of different frequencies. No parameters, defined for any position, and relative offsets correspond to linear transformations.</li>
<li><b>Relative / rotary (RoPE)</b>, used by most current LLMs: encodes the <i>distance</i> between tokens directly inside attention.</li>
</ul>
<p>Your table: 20 × 256 = 5,120 parameters per embedding layer.</p>`,
  qs: [["Without positional information, could your model tell 'Tom ama Mary' from 'Mary ama Tom'?", "No. The encoder would see the same set of token vectors; each word's attention output would be identical in both orders, so the meaning (who loves whom) would be lost."]] },

{ id: "attention", title: "Scaled dot-product attention", tag: "Core",
  body: `
<p class="formula">Attention(Q, K, V) = softmax( Q·Kᵀ / √d<sub>k</sub> ) · V</p>
<ol>
<li>Each token produces a <b>query</b> (what it's looking for), a <b>key</b> (what it offers to be found by) and a <b>value</b> (what it passes on). Each comes from a learned linear projection of the token's vector.</li>
<li><b>Q·Kᵀ</b>: the dot product of every query with every key, giving a (T × T) score matrix. A high score means "relevant".</li>
<li><b>÷ √d<sub>k</sub></b>: dot products of long vectors grow with their length. Without scaling, softmax saturates (one weight ≈ 1, the rest ≈ 0) and gradients vanish. Your heads are 256 wide, so √256 = 16.</li>
<li><b>Mask</b>: set forbidden scores to −∞ (padding, or future positions) so softmax gives them weight 0.</li>
<li><b>softmax</b> per row turns scores into weights that sum to 1.</li>
<li>× <b>V</b>: each output is a weighted average of the value vectors.</li>
</ol>
<p>Try every step with real numbers in the Attention lab.</p>`,
  qs: [["Why does dividing by √d_k matter more as heads get wider?", "If query and key components are roughly independent with variance 1, their dot product has variance d_k, so raw scores spread out as √d_k. Dividing by √d_k keeps the variance near 1 at any width, which keeps softmax out of its flat, saturated regions."]] },

{ id: "mha", title: "Multi-head attention", tag: "Core",
  body: `
<p>Instead of one attention, run <b>h</b> in parallel, each with its own Q/K/V projections, then concatenate the outputs and project back to the model width. Different heads can specialise: one tracks agreement, another which noun a pronoun refers to.</p>
<p><b>Two conventions:</b></p>
<ul>
<li><b>Vaswani et al.:</b> split the width, d<sub>k</sub> = d<sub>model</sub> / h. 512 / 8 = 64 per head, so the total cost is about one full-width attention.</li>
<li><b>Keras <code>key_dim</code>:</b> you choose each head's size directly. Your code passes <code>key_dim=embed_dim</code>, so each of the 4 heads is <b>256</b> wide: 4× the attention parameters of the split convention (1,051,904 vs 263,168 per layer).</li>
</ul>
<p>Shapes in your model for one batch: Q, K, V after projection (512, 20, 4, 256); scores per head (512, 4, 20, 20); output back to (512, 20, 256).</p>`,
  qs: [["Your paper says the scaling factor is 1/√64. What is it in your code, and why?", "1/√256 = 1/16. Keras applies 1/√key_dim, and key_dim is 256 (embed_dim), not 256 / 4."]] },

{ id: "masks", title: "Masks: padding, causal, and how Keras passes them", tag: "Core",
  body: `
<p><b>Padding mask:</b> True for real tokens, False for padding (id 0). It's applied to attention <i>keys</i> (nobody attends to padding) and to the loss (padding positions aren't scored).</p>
<p><b>Causal mask:</b> lower-triangular, so decoder position i sees positions ≤ i. It's only needed where the keys are tokens the model is trying to predict: decoder <i>self</i>-attention.</p>
<p><b>Keras mechanics:</b> a layer that defines <code>compute_mask</code> (your PositionalEmbedding) attaches a boolean mask to its output tensor. Layers with <code>supports_masking = True</code> pass it along. <code>MultiHeadAttention</code> reads the masks attached to its query/key/value tensors and combines them with any explicit <code>attention_mask</code>. A layer's <code>call(..., mask=None)</code> receives the mask of its <b>first</b> input.</p>
<p><b>The catch with two inputs:</b> Keras 3 fills in <code>mask</code> automatically only when <code>call</code> takes a single tensor. Your decoder's call takes two, so its <code>mask</code> is always None and its hand-built cross-attention mask never runs. What masks cross-attention is the mask Keras finds attached to <code>encoder_outputs</code>, which exists only if the encoder sets <code>supports_masking = True</code> (M1c-1). Implicit masks are convenient but invisible in the code. Explore the cases in the Mask lab.</p>`,
  qs: [["Which mask should cross-attention use?", "Only the source (Italian) padding mask, applied to the keys. No causal mask: the whole Italian sentence is known before translation begins."]] },

{ id: "crossattn", title: "Cross-attention", tag: "Core",
  body: `
<p>The bridge between the two halves: <b>queries come from the decoder</b> (the English so far), <b>keys and values from the encoder</b> (the Italian). Each English position asks "which Italian words matter for my next word?" and pulls in a weighted mix of their encoded vectors.</p>
<p>The attention weights in this layer are the closest thing a Transformer has to a word alignment. Plotting them is a classic error-analysis figure and a strong addition to your paper.</p>
<p><b>In your model:</b> <code>attention_2</code> in the decoder. M1c-1 masks Italian padding; M1b doesn't. See the Real attention maps lab.</p>`,
  qs: [["Why can't the decoder just use the encoder's output at the same position (English word i ↔ Italian word i)?", "Word order and length differ between languages (Italian drops subject pronouns; adjectives move). Cross-attention lets every English position look anywhere in the source, which is why it must not have a causal mask."]] },

{ id: "residual", title: "Residual connections & LayerNorm", tag: "Core",
  body: `
<p><b>Residual:</b> output = x + Sublayer(x). The sublayer learns a correction instead of a replacement, and gradients get a direct path through the addition, so deep stacks keep training.</p>
<p><b>LayerNorm:</b> normalises each token's vector to zero mean and unit variance across its 256 features, then rescales with learned parameters. It keeps activations in a stable range.</p>
<p><b>Post-LN vs pre-LN:</b> your code (like the 2017 paper) uses LayerNorm(x + Sublayer(x)). Modern models use x + Sublayer(LayerNorm(x)), which trains more stably when there are many layers and often needs no learning-rate warm-up.</p>`,
  qs: [["Your encoder and decoder each have 1 block. Would post-LN vs pre-LN matter much here?", "Probably little: instability from post-LN shows up mainly in deep stacks. It becomes relevant when you scale to 6+ blocks, a good controlled experiment for the scaling study."]] },

{ id: "training", title: "Loss, optimiser, early stopping", tag: "Training",
  body: `
<p><b>Sparse categorical cross-entropy:</b> at each target position, −log(probability the model gave the correct word id), averaged over real (non-padding) positions. "Sparse" means targets are integer ids rather than one-hot vectors.</p>
<p><b>Adam:</b> gradient descent with per-parameter adaptive step sizes and momentum. Keras's default learning rate is 0.001. Vaswani et al. used warm-up followed by decay. A learning-rate schedule is a standard M1c iteration.</p>
<p><b>Early stopping + checkpointing:</b> keep the weights with the lowest validation loss; stop after <i>patience</i> epochs without improvement.</p>
<p><b>Your numbers:</b> M1b best val_loss 0.4225 at epoch 15 (val accuracy 0.9138), stopped at 25, 16.5 min on the 3080. M1c-1 best 0.4246 at epoch 11, stopped at 21, 13.6 min.</p>`,
  qs: [["What's a common regularisation the original Transformer used that your model doesn't?", "Label smoothing (0.1): the target puts most but not all probability on the correct word. It discourages overconfidence and usually improves BLEU even though it raises perplexity."]] },

{ id: "decoding", title: "Greedy, beam search, KV cache", tag: "Inference",
  body: `
<p><b>Greedy:</b> take the argmax at every step (yours). Fast, but it can't revise an early choice.</p>
<p><b>Beam search:</b> keep the k most probable partial translations at each step and pick the best complete one, usually with a length penalty. k = 4–5 is typical for MT and normally gains a BLEU point or more.</p>
<p><b>KV cache:</b> your decoder recomputes everything for every new word. Production decoders compute the encoder once and cache each layer's keys and values for earlier positions, so each step processes only the newest token.</p>`,
  qs: [["Why might beam search help your model specifically on longer sentences?", "Errors compound with length under greedy decoding; a beam can recover when the locally best word leads to a worse sentence overall, which is more likely the more steps there are."]] },

{ id: "metrics", title: "BLEU, chrF, normalization, bootstrap", tag: "Evaluation",
  body: `
<p><b>BLEU</b> (Papineni et al., 2002): for n = 1…4, the <i>clipped</i> n-gram precision (each hypothesis n-gram counts at most as often as it appears in the reference), combined by geometric mean and multiplied by a <b>brevity penalty</b> when the hypothesis is shorter than the reference. Corpus BLEU pools the counts over all sentences before combining.</p>
<p><b>chrF</b> (Popović, 2015): F-score over character n-grams (n = 1…6). sacreBLEU's default is chrF2: β = 2 weights recall twice as much as precision. It gives partial credit for shared stems.</p>
<p><b>Normalization:</b> your model can't output case or punctuation, so you lowercased and stripped both sides. Without that, M2 would be penalised for formatting rather than translation.</p>
<p><b>Single vs multiple references:</b> with one reference, valid paraphrases (<i>barely</i> for <i>hardly</i>) count as errors. Your test set contains repeated Italian sentences with different translations, which could serve as extra references.</p>
<p><b>Paired bootstrap:</b> resample the 5,000 test sentences with replacement 1,000 times, score both systems on each resample, and count how often the difference flips. It measures test-set sampling noise, <i>not</i> training-run noise (seeds).</p>
<table class="mini"><tr><th>Model</th><th>chrF</th><th>BLEU</th><th>Exact</th></tr>
<tr><td>M1b (scratch)</td><td>83.8</td><td>75.6</td><td>59.9%</td></tr>
<tr><td>M1c-1 (mask fix)</td><td>83.1</td><td>74.7</td><td>58.5%</td></tr>
<tr><td>M2 opus-mt-it-en</td><td>83.1</td><td>73.1</td><td>55.5%</td></tr></table>`,
  qs: [["Your paper credits chrF to Jurafsky & Martin. Who introduced it?", "Maja Popović (2015), 'chrF: character n-gram F-score for automatic MT evaluation', WMT. Jurafsky & Martin describe it in their textbook."]] },

{ id: "leakage", title: "Leakage & grouped splits", tag: "Data",
  body: `
<p><b>Leakage:</b> information from evaluation data reaches training, so the scores overstate real performance.</p>
<p>Tatoeba repeats Italian sentences with different translations (28,541 pairs). A random row split put 5,904 test pairs (9.76%) whose Italian also appears in training. Grouping by Italian sentence brought that to 0.</p>
<p><b>Remaining second-order leaks to know about:</b> near-duplicates that differ only in punctuation or case ("Ciao!" vs "Ciao."), and test <b>contamination</b> of M2. OPUS, M2's training data, includes Tatoeba, so M2 may have seen your test sentences. That would favour M2, and M1b still won.</p>`,
  qs: [["How would you close the punctuation/case near-duplicate leak?", "Group by the cleaned string (lowercase, punctuation stripped) instead of the raw string, then re-run the leakage check on the cleaned form."]] }
];

window.FOUNDATIONS = [
{ id: "mlp", title: "Dense networks & backprop", era: "1986", you: "Fashion-MNIST from scratch (NumPy)",
  body: `A layer computes activation(W·x + b). <b>Backpropagation</b> applies the chain rule backward through the layers to get each weight's gradient. Everything later (CNNs, RNNs, attention) is built from these pieces plus weight sharing in different shapes.`,
  build: `You already implemented this in NumPy. Re-derive the softmax + cross-entropy gradient (it simplifies to <i>p − y</i>) on paper.` },
{ id: "cnn", title: "Convolutional networks", era: "1998–2015", you: "Penguin CNN + ResNet50",
  body: `A small filter slides over the image and shares weights across positions (<b>translation equivariance</b>). Pooling shrinks the map; deeper layers see larger regions. ResNet's <b>residual connections</b> are the same trick your Transformer uses.`,
  build: `Explain why your penguin CNN's Flatten → Dense layer had 14.7M weights and how adding pooling cut it to 3.2M. That's receptive field and weight sharing in action.` },
{ id: "rnn", title: "Recurrent networks", era: "1990", you: "—",
  body: `Process a sequence one step at a time, carrying a <b>hidden state</b> h<sub>t</sub> = tanh(W·x<sub>t</sub> + U·h<sub>t−1</sub>). Training unrolls the loop (backprop through time). Gradients get multiplied by U at every step, so over long sequences they <b>vanish or explode</b>.`,
  build: `Write a 1-layer RNN forward pass in NumPy for 5 steps. Then multiply a gradient by 0.9 twenty times and by 1.1 twenty times to see vanishing and exploding.` },
{ id: "lstm", title: "LSTM & GRU", era: "1997 / 2014", you: "SPY stacked LSTM",
  body: `Add a <b>cell state</b> with gates (forget, input, output) that decide what to keep, write and expose. The additive cell update gives gradients a near-linear path through time, the same idea as a residual connection. A GRU is a lighter two-gate version.`,
  build: `Label the four LSTM equations with what each gate does for a sentence like "Tom, who lives in Rome, <b>is</b>…" (remembering a singular subject across the clause).` },
{ id: "s2s", title: "RNN encoder–decoder", era: "2014", you: "M1a in your original plan",
  body: `Sutskever et al. / Cho et al.: an RNN encodes the source into <b>one fixed vector</b>; a second RNN decodes from it. That single vector is a <b>bottleneck</b>: long sentences don't fit.`,
  build: `Roadmap item: an LSTM encoder–decoder on your exact data and split, scored with the same normalisation.` },
{ id: "bahdanau", title: "Attention for RNNs", era: "2015", you: "—",
  body: `Bahdanau et al.: let the decoder look at <b>all</b> encoder states at each step, weighted by learned relevance. This removes the bottleneck and gives the first soft alignments. Transformers keep the attention and drop the recurrence.`,
  build: `Add Bahdanau (additive) attention to the LSTM baseline. That gives you 3 architectures on one dataset, a strong paper section.` },
{ id: "transformer", title: "The Transformer", era: "2017", you: "M1b / M1c-1",
  body: `Vaswani et al.: attention only. Self-attention in the encoder, masked self-attention + cross-attention in the decoder, positional information added, all positions processed in parallel. Faster to train than RNNs and better at long-range dependencies.`,
  build: `Rebuild yours in PyTorch without high-level layers: write attention, masks and positional embeddings yourself.` },
{ id: "llm", title: "Encoder-only, decoder-only, LLMs", era: "2018–", you: "—",
  body: `<b>BERT</b> (encoder only): bidirectional, trained by filling in masked words. Good for understanding and classification. <b>GPT</b> (decoder only): causal self-attention, trained to predict the next token, which scales into today's LLMs. Translation can be done by an LLM by prompting it.`,
  build: `Karpathy's "Let's build GPT": a decoder-only model on characters. It's your decoder without the cross-attention.` },
{ id: "rag", title: "Retrieval augmentation", era: "2020–", you: "Roadmap",
  body: `Retrieve relevant examples or documents and give them to the model at inference time. For MT that's a <b>translation memory</b>: similar Italian–English pairs from your training set as in-context examples (related research: kNN-MT, Khandelwal et al., 2021).`,
  build: `Embed the training Italian sentences, retrieve the 4 nearest for each test sentence, and compare an LLM's translation with and without them.` }
];

window.FINDINGS = [
{ level: "warn", title: "The decoder's mask code never runs",
  what: `In <code>TransformerDecoder.call</code>, <code>mask</code> is always <code>None</code> inside your model: Keras 3 only fills in <code>mask</code> automatically for a call with one tensor argument, and this call has two. So <code>padding_mask</code> is always None, and cross-attention's only mask is the one Keras finds attached to <code>encoder_outputs</code>. M1c-1 passes the Italian padding mask through (correct cross-attention); M1b passes nothing (attends to padding).`,
  how: `Recorded <code>mask</code> inside the assembled model: None on every call. Changing the Italian word at position 10 changed the model's outputs at English positions 0–9, so there's no causal limit. The trained weights agree: real English rows put weight on later Italian words (Real attention maps lab).`,
  why: `<b>Correction:</b> an earlier version of this guide called this a "causal cross-attention bug". That came from testing the layer on its own and passing the mask by hand, which the real model never does. The behaviour of your trained models is: M1c-1 correctly masked, M1b attending to padding.`,
  next: `Make the masks explicit: pass the Italian padding mask into the decoder as an argument and delete lines 24–30, so the code says what runs. Then seeds decide whether M1b's padding access really helps.` },
{ level: "info", title: "Each attention head is 256 wide, not 64",
  what: `<code>MultiHeadAttention(num_heads=4, key_dim=embed_dim)</code>. Keras's key_dim is the per-head size, so 4 heads × 256.`,
  how: `A Keras MultiHeadAttention(4, 256) on 256-wide inputs has 1,051,904 parameters and a query kernel of shape (256, 4, 256). Summing every layer this way reproduces your model's 14,966,680 parameters exactly.`,
  why: `Affects the paper: the scaling factor is 1/√256 = 1/16, and the per-head tensors are (512, 20, 4, 256) after projection, with scores (512, 4, 20, 20).`,
  next: `Correct the "Inputs" section of RESEARCH.md. Optionally test key_dim = 64 as a controlled experiment (12.6M parameters).` },
{ level: "warn", title: "Padding positions carry no sentence information",
  what: `Inside the encoder, <code>self.att(inputs, inputs)</code> picks up the padding mask Keras attached to <code>inputs</code> as both a query mask and a key mask. Real words give padding weight 0, and padding rows get all-zero attention weights.`,
  how: `Rebuilt your model from the notebook cells, loaded the trained weights (it reproduced 300/300 saved M1c-1 test translations exactly) and recorded every attention map on 1,000 test sentences. Encoder padding rows: maximum weight 0.0 for both models. M1b cross-attention on Italian padding: 25.7% (M1c-1: 0.0%).`,
  why: `A padding position's encoder output depends only on its position, never on the sentence. So the hypothesis "padding positions carried summaries of the real words" doesn't hold. An earlier version of this guide said the opposite; this measurement replaces it. Two hypotheses that fit: padding acts as an attention sink, or it signals the Italian sentence's length.`,
  next: `Test the length idea: compare M1b and M1c-1 on whether translation length tracks source length (e.g. length-ratio error by sentence length). Retrain with a second seed before drawing conclusions.` },
{ level: "ok", title: "Loss and accuracy exclude padding",
  what: `The output is (batch, 20, 15000) and most target positions are padding. Is the loss counting them?`,
  how: `On an untrained copy: Keras's loss 4.5805 vs hand-computed cross-entropy over all 20 positions 4.3057 vs over real tokens only 4.5805. An exact match with the masked version.`,
  why: `Your "Token accuracy (masked)" label is right, and val accuracy 0.91 isn't inflated by easy padding predictions. The "functional … will destroy the mask" warning doesn't affect this.`,
  next: `Nothing to fix.` },
{ level: "warn", title: "È and è are different tokens",
  what: `TextVectorization's default standardizer lowercases only ASCII letters. Capital accented vowels survive, so a sentence-initial <i>È</i> ("È vero", "È tardi") becomes a different token from <i>è</i>.`,
  how: `Adapted a TextVectorization layer on "È vero" and "è vero": its vocabulary contains both 'è' and 'È'. The same test confirms apostrophe merging: "l'uomo dell'acqua" → 'luomo', 'dellacqua'.`,
  why: `The model learns "is" twice, and the capitalised copy gets fewer training examples. The same applies to À, Ì, Ò, Ù and to Python's <code>clean()</code>, which does lowercase them, so your EDA counts and the model's tokens disagree slightly.`,
  next: `Use a custom Italian standardizer with <code>tf.strings.lower(x, encoding="utf-8")</code>, and replace apostrophes with a space instead of deleting them.` },
{ level: "warn", title: "Paths broke after the reorganisation",
  what: `Six cells use <code>italian-english-mt/...</code>. The folder is now <code>italian-english-transformer</code> and the notebook lives in <code>runs/</code>.`,
  how: `Read from the notebook source.`,
  why: `Re-running fails at the first cell that reads or writes a file.`,
  next: `Define one base path in the config, e.g. <code>root = pathlib.Path("..")</code>, and build every path from it.` },
{ level: "info", title: "Smaller loose ends",
  what: `<code>edit_distance</code> is defined but unused. The output layer has 15,000 units for a 13,760-word vocabulary (~318k parameters that can never be a correct target). <code>m1b_translations</code> holds M1c-1's output. LayerNorm epsilon differs between encoder (1e-6) and decoder (1e-3).`,
  how: `Read from the notebook source and model summary.`, why: `None changes your results; they matter for clarity.`, next: `Tidy when you rebuild.` }
];

window.PAPER = [
{ sev: "fix", where: "Inputs", quote: "This results in a scaling factor of 1/√64 … 4D tensors of dimensions (512, 4, 20, 64).",
  issue: "Each head is 256 wide in your code (key_dim=embed_dim), so the scaling factor is 1/√256 = 1/16. After projection Q, K and V are (512, 20, 4, 256) in Keras's layout, and the attention scores are (512, 4, 20, 20).",
  fact: "Verified from the parameter count (14,966,680) and a Keras query kernel of shape (256, 4, 256)." },
{ sev: "fix", where: "Transformer Base vs. Italian-English table", quote: "Attention Heads | 8 | 4",
  issue: "The table implies your heads are smaller versions of the base model's. Add a row for per-head width: base 64, yours 256.",
  fact: "Vaswani et al.: d_k = d_model / h = 64." },
{ sev: "add", where: "Refinement", quote: "One hypothesis is that the padding positions carried summaries of the real words…",
  issue: "Measured on your trained weights, this hypothesis doesn't hold: encoder padding positions attend to nothing (all-zero weights), so their outputs carry no information about the sentence. M1b did put 25.7% of its cross-attention on padding (1,000 test sentences; your notes say 32%, likely a different sample or averaging). Alternatives that fit: an attention sink, or a source-length signal. Also worth one sentence: the decoder's hand-built padding_mask never executes in Keras 3, so M1c-1's cross-attention mask comes entirely from supports_masking. M1c-1 is the correctly masked model; M1b is the one attending to padding.",
  fact: "See Findings: rebuilt model reproduced 300/300 saved M1c-1 translations; attention recorded on 1,000 test sentences." },
{ sev: "add", where: "Qualitative Error Evaluation", quote: "For example, if the Italian source states, \"So a malapena nuotare,\" … M1b matched this translation exactly",
  issue: "M1c-1 translates the same sentence as \"i know how to swim\": it reads \"So\" as \"I know\" and drops \"a malapena\", reversing the meaning. A strong row for your error table, and a concrete case where the two models differ.",
  fact: "Rebuilt M1c-1, greedy decoding (Output layer lab shows its real top-8 probabilities at each step)." },
{ sev: "fix", where: "chrF section", quote: "character f-score (chrF), which measures character-level overlap as defined by Jurafsky & Martin (2021)",
  issue: "chrF was introduced by Popović (2015). Also worth stating that sacreBLEU's chrF2 uses β = 2, weighting recall twice as much as precision.",
  fact: "Popović, M. (2015). chrF: character n-gram F-score for automatic MT evaluation. Proceedings of the Tenth Workshop on Statistical Machine Translation, 392–395." },
{ sev: "fix", where: "BLEU section", quote: "based on overlap of 1-4 n-grams (i.e., matches) divided by the length of the machine-generated sequence",
  issue: "BLEU uses clipped n-gram precision for each n from 1 to 4, combines the four by geometric mean, then applies the brevity penalty. Corpus BLEU pools counts over all sentences.",
  fact: "Papineni et al. (2002)." },
{ sev: "fix", where: "Problem and Motivation", quote: "Transformer architecture, through attention, functions in a way that is both computationally efficient and similar to how we, as humans, learn and understand sentence structure.",
  issue: "The human-learning comparison isn't supported by a source. Either cite one or keep the claim to what Vaswani et al. show: parallel training and shorter paths between distant words than RNNs.",
  fact: "Vaswani et al. (2017), Section 4 (Why Self-Attention)." },
{ sev: "add", where: "Positional Encoding (empty)", quote: "## Positional Encoding",
  issue: "The section has no text. Your model uses learned positional embeddings: a 20 × 256 table per embedding layer (5,120 parameters), added to the token embeddings. Contrast with the sinusoidal encoding in your comparison table.",
  fact: "PositionalEmbedding cell." },
{ sev: "clarify", where: "Inputs", quote: "One row comprises one token sequence, a series of scores storing the sequence's contextual meaning.",
  issue: "Q, K and V are each produced from token vectors by learned projection matrices (W_Q, W_K, W_V). In self-attention all three come from the same sequence; in cross-attention Q comes from the decoder and K, V from the encoder.",
  fact: "Vaswani et al. (2017), Section 3.2." },
{ sev: "clarify", where: "Strengths and Limitations", quote: "this means that the top 15,000 words cover 98.82%",
  issue: "TextVectorization reserves 2 of the 15,000 slots (padding and [UNK]), so 14,998 words are kept. The coverage figure was computed on the whole dataset, while the vocabulary is built from train only.",
  fact: "Vectorization cell output: Italian vocab[:2] = '', '[UNK]'." },
{ sev: "add", where: "Future Considerations", quote: "research might also benefit from considering additional reference translations per sequence",
  issue: "You already have them: test_subset dropped the duplicate English translations of each Italian sentence. Keeping them as extra sacreBLEU reference streams is a concrete next step, not only future work.",
  fact: "Test subset cell: drop_duplicates(subset=\"italian\")." }
];

window.ROADMAP = [
{ id: "r1", title: "Fix paths; second and third seed for M1b and M1c-1", why: "Every current comparison rests on one training run. Cheapest, highest-value step.", size: "Hours" },
{ id: "r2", title: "Make the masks explicit", why: "Pass the Italian padding mask to the decoder as an argument and delete the dead mask code, so the code says what runs. Then test the length-signal idea for M1b's padding attention.", size: "Hours" },
{ id: "r3", title: "Multi-reference scoring", why: "Restore the dropped duplicate translations as extra references; re-score all models.", size: "Hours" },
{ id: "r4", title: "Rebuild the Transformer in PyTorch, by hand", why: "Write attention, masks, positional embeddings yourself. This is where fluency comes from.", size: "1–2 weeks" },
{ id: "r5", title: "LSTM encoder–decoder (+ Bahdanau attention)", why: "Foundations through your own data; three architectures in one paper.", size: "1 week" },
{ id: "r6", title: "Subword tokenizer, beam search, label smoothing", why: "The standard MT upgrades, each as one controlled change.", size: "1 week" },
{ id: "r7", title: "Attention maps + COMET", why: "Visualise cross-attention for error analysis; add a metric that credits paraphrases.", size: "Days" },
{ id: "r8", title: "Scaling study", why: "Data size (10k / 50k / 100k / 282k) and model size curves vs M2 as a reference line.", size: "1–2 weeks" },
{ id: "r9", title: "Retrieval-augmented translation", why: "Translation memory: nearest training pairs as examples. RAG that fits MT.", size: "1–2 weeks" }
];

window.CARDS = [
["What does [start] give the decoder?", "An input token for step 0, before any English has been generated."],
["Why is the English vectorizer 21 long?", "Teacher forcing splits it into decoder input [:-1] and target [1:], 20 each."],
["What are ids 0 and 1 in TextVectorization?", "0 = padding (''), 1 = out-of-vocabulary [UNK]."],
["Why vocabulary from train only?", "So the vocabulary carries no information from validation/test (no leakage)."],
["What did a random split leak?", "5,904 test pairs (9.76%) whose Italian appeared in training."],
["What does GroupShuffleSplit's test_size refer to?", "A share of groups (unique Italian sentences), not rows."],
["Teacher forcing in one sentence?", "Feed the correct previous words and train every next-word prediction in parallel."],
["Exposure bias?", "At inference the decoder reads its own outputs, unlike training; early errors compound."],
["Attention formula?", "softmax(QKᵀ / √d_k) V"],
["Why divide by √d_k?", "Keeps dot-product variance ~1 so softmax doesn't saturate and gradients don't vanish."],
["Keras key_dim means…", "The size of each head (not total width)."],
["Per-head width in your model?", "256 (key_dim = embed_dim), so the scale is 1/16."],
["Shape of attention scores in your model?", "(512, 4, 20, 20): batch, heads, queries, keys."],
["What does supports_masking = True do?", "Passes the incoming mask through the layer to its output."],
["Which mask does a Keras call(..., mask) receive?", "The mask of the first input argument."],
["What is `mask` inside your TransformerDecoder.call?", "Always None: Keras 3 only auto-fills mask when call takes one tensor, and it takes two."],
["Correct cross-attention mask?", "Source (Italian) padding mask only, no causal part. M1c-1 gets exactly this, implicitly."],
["Where does M1c-1's cross-attention mask come from?", "The encoder's supports_masking = True attaches the Italian mask to encoder_outputs; MultiHeadAttention reads it as the key mask."],
["Causal mask shape and rule?", "(batch, T, T), position i sees j ≤ i (lower triangle)."],
["Post-LN vs pre-LN?", "Norm after the residual add (2017) vs before each sublayer (modern, more stable when deep)."],
["Why learned positions limit your model?", "Only positions 0–19 have vectors; longer inputs can't be embedded."],
["Where are most of your 14.97M parameters?", "Two embedding tables (3.85M each) + output layer (3.86M): over 75%."],
["Sparse categorical cross-entropy?", "−log p(correct id), averaged over real tokens; targets are integer ids."],
["Why monitor val_loss for early stopping?", "Reacts to confidence, not just argmax flips; catches overfitting earlier."],
["M1b best epoch / val_loss?", "Epoch 15, 0.4225 (stopped at 25)."],
["Greedy decoding?", "Pick the argmax word at every step; can't revise."],
["Beam search?", "Keep the k best partial translations per step; choose the best complete one."],
["KV cache?", "Store earlier positions' keys/values so each new step only processes the newest token."],
["BLEU ingredients?", "Clipped 1–4-gram precision, geometric mean, brevity penalty."],
["chrF2?", "Character 1–6-gram F-score with β = 2 (recall weighted 2×). Popović 2015."],
["Why normalize before scoring?", "Your model can't output case/punctuation; normalizing both sides compares translation, not formatting."],
["What does paired bootstrap measure?", "Test-set sampling noise, not variation between training runs."],
["M1b vs M2 chrF / BLEU?", "83.8 / 75.6 vs 83.1 / 73.1; p = 0.043 / 0.001."],
["Why might M2 score lower despite being stronger?", "Single in-domain reference punishes its valid paraphrases (barely vs hardly)."],
["Contamination risk for M2?", "OPUS includes Tatoeba, so M2 may have seen test sentences."],
["Vanishing gradients in RNNs?", "Repeated multiplication through time shrinks gradients for long sequences."],
["How do LSTMs help?", "Gated, additive cell-state updates give gradients a near-linear path through time."],
["RNN encoder–decoder bottleneck?", "The whole source squeezed into one fixed vector."],
["Bahdanau attention's contribution?", "Decoder attends over all encoder states each step; soft alignment."],
["Retrieval-augmented translation?", "Retrieve similar sentence pairs (a translation memory) and condition on them."],
["What does an encoder padding position's output contain?", "Nothing about the sentence: its attention row is all zeros, so it depends only on its position."],
["How much of M1b's cross-attention hit padding?", "25.7% on 1,000 test sentences (M1c-1: 0%)."],
["How much variance do 3 PCA components keep of your embeddings?", "About 6.5% (Italian) and 10.5% (English): meaning is spread over many of the 256 dimensions."],
["What does the output Dense layer compute?", "256-d decoder vector × (256 × 15,000) matrix + bias → softmax over the English vocabulary at every position."]
];
