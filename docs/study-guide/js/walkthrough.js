/* Notebook walkthrough content: one entry per code cell of
   runs/italiano-inglese-translation-transformer.ipynb.
   lines: [from, to, note] use 1-based line numbers within the cell. */
window.WALK_GROUPS = [
  { id: "setup", title: "Setup", cells: ["config", "setup"] },
  { id: "data", title: "Data", cells: ["load", "head", "explore", "lengths", "vocab", "leak", "split"] },
  { id: "pipeline", title: "Input pipeline", cells: ["vectorize", "dataset", "dscheck", "batchprint"] },
  { id: "model", title: "Model", cells: ["encoder", "posemb", "decoder", "model"] },
  { id: "training", title: "Training", cells: ["train", "curves", "evaluate"] },
  { id: "inference", title: "Translate & score", cells: ["decode", "samples", "subset", "batchdecode", "score"] }
];

window.WALK = {
config: {
  title: "Configuration",
  summary: `Every number that shapes the model lives here, so changing an experiment means changing one cell. A plain class used as a namespace: <code>config.vocab_size</code> reads like a setting, not a loose global.`,
  lines: [
    [2, 2, `<b>vocab_size = 15000.</b> Each <code>TextVectorization</code> layer keeps at most 15,000 entries. Two are reserved (<code>''</code> = padding id 0, <code>[UNK]</code> = id 1), so 14,998 real Italian words fit. Your coverage cell justifies this: the top 15,000 words cover 98.82% of Italian word occurrences.`],
    [3, 3, `<b>sequence_length = 20.</b> Every sentence becomes exactly 20 token ids: short ones are padded with 0, long ones are cut. Only 0.11% of Italian sentences are longer than 20 tokens.`],
    [4, 4, `<b>batch_size = 512.</b> 512 sentence pairs per gradient step. 282,444 training pairs / 512 = 552 steps per epoch (the last batch is partial).`],
    [5, 6, `The 70 / 15 / 15 split. These are proportions of <i>unique Italian sentences</i> in the split cell, because the split is grouped.`],
    [7, 7, `<b>embed_dim = 256.</b> The width of every token vector, and the width of the residual stream that flows through the encoder and decoder.`],
    [8, 8, `<b>latent_dim = 256.</b> The hidden width of the feed-forward sublayer. The original Transformer used 4 × d_model (2,048 for 512). Yours is 1 × (256).`],
    [9, 9, `<b>num_heads = 4.</b> Four attention heads. In Keras, each head's size is set separately by <code>key_dim</code>, and your layers pass <code>key_dim=embed_dim</code>, so each head is 256 wide, not 256 / 4 = 64. See Findings.`],
    [10, 10, `<b>epochs = 30</b> is a ceiling. Early stopping ended M1b at epoch 25 and M1c-1 at 21.`],
    [11, 11, `<b>is_training = False</b> skips <code>fit()</code> and loads saved weights, so the notebook can be re-run end to end in about a minute without overwriting results.`],
    [12, 13, `<b>seed</b> feeds <code>set_random_seed</code>, the split, and the sampling of test sentences. <b>run_name</b> keeps M1b's files from being overwritten by M1c-1's.`]
  ],
  notice: [
    `The config holds hyperparameters (model shape, training) and bookkeeping (<code>run_name</code>, <code>is_training</code>) together. In a bigger project you'd split those, and log the whole config with each run.`
  ],
  questions: [
    { q: `If you raised <code>sequence_length</code> to 40, roughly how would the attention cost per layer change, and why?`,
      a: `Attention compares every position with every other, so the score matrix grows with length²: 40² / 20² = 4× the work and memory for attention. The feed-forward layers only grow linearly (2×).` },
    { q: `Why can't the Italian vocabulary hold 15,000 real words?`,
      a: `TextVectorization reserves index 0 for padding ('') and index 1 for out-of-vocabulary words ([UNK]) inside the 15,000 budget, leaving 14,998 slots for words.` }
  ],
  links: ["concept:attention", "lab:shapes"]
},

setup: {
  title: "Imports, GPU memory, seed",
  summary: `Loads libraries, stops TensorFlow from grabbing all GPU memory, and fixes the random seed for reproducibility.`,
  lines: [
    [16, 16, `<code>TextVectorization</code> is the Keras layer that turns raw strings into integer ids. It lives inside the data pipeline, so the model and the tokenizer stay in sync.`],
    [18, 18, `<code>GroupShuffleSplit</code> is the key to your leakage-free split (see the split cell).`],
    [21, 24, `Memory growth: without it TensorFlow reserves nearly all VRAM at start-up, and a second notebook (for example the PyTorch M2 notebook) would run out of memory even for a tiny model.`],
    [26, 26, `<code>set_random_seed</code> seeds Python, NumPy and TensorFlow at once. It makes weight initialisation and shuffling repeatable on the same machine. GPU kernels can still differ slightly between runs and between your 3080 and 5090.`]
  ],
  notice: [`The output confirms one GPU and TensorFlow 2.21. Always check this line before a long run: TensorFlow silently falls back to CPU.`],
  questions: [
    { q: `You trained once with seed 415. Does a fixed seed mean the result is "the" result for that architecture?`,
      a: `No. A seed makes one run repeatable; it doesn't tell you how much results vary between runs. To claim M1b beats M1c-1 you need several seeds per model and look at the spread. This is roadmap item 1.` }
  ],
  links: ["roadmap"]
},

load: {
  title: "Load the dataset",
  summary: `Reads the tab-separated Tatoeba file, keeps Italian (source) and English (target), and wraps every English sentence in <code>[start]</code> … <code>[end]</code>.`,
  lines: [
    [2, 2, `The path is relative to the folder the notebook runs from. <b>This path is now broken</b>: the project folder was renamed to <code>italian-english-transformer</code> and the notebook moved into <code>runs/</code>. From <code>runs/</code> the data is at <code>../data/raw/ita-eng/ita.txt</code>.`],
    [3, 4, `<code>sep="\\t"</code>: columns are separated by tabs. <code>header=None</code>: the first line is data, not column names; without it you'd lose the first pair.`],
    [5, 5, `Column order follows the file: English first, then Italian, then the attribution (who wrote each sentence on Tatoeba).`],
    [6, 6, `<code>QUOTE_NONE</code> treats <code>"</code> as an ordinary character. With the default, a sentence that starts with a quote would be read as a quoted field and could swallow tabs or line breaks.`],
    [7, 7, `UTF-8 keeps accented vowels (è, perché, più) intact.`],
    [10, 10, `Selecting <code>["italian", "english"]</code> both drops the attribution column and flips the order to source → target. <code>.copy()</code> makes an independent table, so the next line doesn't trigger pandas' <i>SettingWithCopyWarning</i>.`],
    [11, 11, `<b>The important line.</b> Only the target gets markers. <code>[start]</code> gives the decoder something to read at step 0, before it has produced any words. <code>[end]</code> is a word the model learns to predict, which is how translation knows when to stop.`]
  ],
  notice: [
    `The encoder needs no markers: it sees the whole Italian sentence at once. The decoder produces English one word at a time and needs a first input and a stop signal.`,
    `The reference notebook translated English → Spanish. Swapping the column order and moving the markers to English is what reverses the direction.`
  ],
  flags: [{ level: "warn", text: `Relative paths <code>italian-english-mt/...</code> appear in 6 cells (load, lengths, train ×2, curves, subset, score). All break after the folder rename and the move into <code>runs/</code>.` }],
  questions: [
    { q: `Why do the markers go only on the English side?`,
      a: `The decoder generates English one token at a time. It needs [start] as its first input and learns to emit [end] to stop. The encoder reads the complete Italian sentence in parallel and never generates anything, so it needs neither.` },
    { q: `Later, punctuation is stripped. What would break if the brackets were stripped too, turning [start] into start?`,
      a: `"start" is a real English word ("Let's start over"). The marker would collide with it: the model couldn't tell the begin-signal from the word, and the [end] stop token would collide with "end". That's why the vectorization cell removes [ and ] from the characters it strips.` }
  ],
  links: ["lab:tokenizer", "concept:seq2seq"]
},

head: {
  title: "First rows",
  summary: `A sanity check: markers added, columns in source → target order.`,
  lines: [[1, 1, `<code>head()</code> shows the first 5 rows. Always look at real rows after a transformation, not just shapes.`]],
  notice: [
    `Rows 2–4: <i>Corri / Corra / Correte</i> all map to <i>Run!</i> These are informal <i>tu</i>, formal <i>Lei</i>, and plural <i>voi</i>. Italian marks distinctions English doesn't, so translating into English is many-to-one. The reverse direction is harder: the model would have to guess which "you" was meant.`
  ],
  questions: [
    { q: `Ciao! and Ciao. both map to "Hi." After cleaning (lowercase, strip punctuation), what happens to these two Italian sentences, and why does that matter for your leakage analysis?`,
      a: `Both become "ciao". Your split groups by the raw Italian string, so "Ciao!" and "Ciao." count as different sentences and can land in different splits. The model sees identical inputs in train and test. It's a small, second-order leak: grouping by the cleaned string would close it.` }
  ],
  links: ["concept:leakage"]
},

explore: {
  title: "Dataset counts",
  summary: `Five numbers that decide how the split has to work.`,
  lines: [
    [2, 3, `<code>nunique()</code> counts distinct Italian strings: 374,937 of 403,478. So 28,541 pairs reuse an Italian sentence that appears elsewhere, usually with a different English translation.`],
    [4, 5, `No missing values and no exact duplicate pairs, so no rows need dropping.`]
  ],
  notice: [`Repeated Italian sentences with different translations are the reason a random row split leaks (next cells), and also a free source of <b>multiple references</b> for scoring.`],
  questions: [
    { q: `Zero exact duplicate pairs, yet 28,541 repeated Italian sentences. What does that tell you about those repeats?`,
      a: `Every repeat must have a different English side: the same Italian sentence translated several ways (Tom/she/he variants, formal/informal, paraphrases). That's useful at scoring time: all of them are valid references.` }
  ],
  links: ["concept:leakage", "concept:metrics"]
},

lengths: {
  title: "Sentence lengths and the 20-token cap",
  summary: `Measures how many tokens sentences have after the same cleanup TextVectorization does, to justify <code>sequence_length = 20</code>.`,
  lines: [
    [1, 7, `<code>clean()</code> imitates TextVectorization's default standardization: lowercase, delete every character in <code>string.punctuation</code>. It's a Python stand-in, so the counts match what the model will see.`],
    [9, 10, `Length = number of whitespace-separated tokens after cleaning. The English count includes the two markers (the brackets are punctuation, so "[start]" becomes "start", still one token).`],
    [12, 14, `Quantiles: half of the Italian sentences are 5 tokens or fewer, 99% are 12 or fewer.`],
    [15, 16, `The share above the cap: 0.11% Italian, 0.12% English. These get truncated.`],
    [18, 22, `The histogram with a dashed line at 20. Saved to a path that now needs updating.`]
  ],
  notice: [`The cap trades coverage against cost: attention cost grows with length². Doubling to 40 would cover the last 0.1% at about 4× the attention cost.`],
  questions: [
    { q: `English is cut at 21 tokens in the vectorizer, not 20. Why +1?`,
      a: `Teacher forcing splits one English sequence into two shifted copies: decoder input = tokens[:-1], target = tokens[1:]. Vectorizing to 21 leaves exactly 20 for each.` }
  ],
  links: ["lab:tokenizer", "lab:shift"]
},

vocab: {
  title: "Vocabulary coverage",
  summary: `Counts every cleaned Italian word to see how much of the text a 10k / 15k / 16k / 20k vocabulary covers.`,
  lines: [
    [3, 5, `A <code>Counter</code> is a dictionary of word → count. <code>update()</code> adds the words of one sentence.`],
    [7, 8, `30,227 distinct Italian words in total.`],
    [9, 11, `Coverage = how many word <i>occurrences</i> are inside the top-N words. 15k covers 98.82%; going to 20k only adds 0.6 points. That's the long tail.`],
    [12, 12, `"tom" is the most common Italian word (100,188 times). Tatoeba is famous for its Tom sentences, a real bias in the data.`]
  ],
  notice: [`The remaining 1.18% of occurrences become <code>[UNK]</code>. Rare words are often the informative ones (names, specialised nouns). Subword tokenization (as in M2) splits rare words into known pieces instead.`],
  flags: [{ level: "info", text: `This counts the whole dataset, while <code>adapt()</code> later builds the vocabulary from train only. That's fine for choosing a size, but the real coverage on the test set is slightly lower.` }],
  questions: [
    { q: `Why is "coverage of occurrences" the right measure rather than "share of distinct words"?`,
      a: `15,000 of 30,227 distinct words is only ~50% of the vocabulary, but word frequencies follow a long tail (Zipf's law). What matters for translation is how often the model meets an unknown word, which is the occurrence share: 1.18%.` }
  ],
  links: ["concept:tokenization"]
},

leak: {
  title: "How much a random split would leak",
  summary: `Runs the reference notebook's row-by-row split and measures how many test pairs have an Italian sentence the model trained on.`,
  lines: [
    [3, 4, `Two <code>train_test_split</code> calls: 70/30, then the 30 halved, so 70 / 15 / 15 by rows.`],
    [6, 7, `<code>isin(set(...))</code> checks each test sentence against the training sentences. 5,904 test pairs (9.76%) leak.`]
  ],
  notice: [`A leaked test pair inflates scores: the model saw the exact Italian input (with a translation) during training. ~10% leakage is enough to make test BLEU look better than real-world performance.`],
  questions: [
    { q: `A leaked test pair might have a <i>different</i> English translation than the training copy. Is it still leakage?`,
      a: `Yes. The model has already learned a mapping for that exact Italian input. Even if the reference differs, the model's test performance on that input reflects memorisation, not generalisation to unseen sentences.` }
  ],
  links: ["concept:leakage"]
},

split: {
  title: "Grouped split (no leakage)",
  summary: `Splits by <b>unique Italian sentence</b>, so every copy of a sentence lands in the same split. Then verifies zero overlap.`,
  lines: [
    [3, 3, `0.15 + 0.15 = 0.30 held out.`],
    [6, 7, `<code>GroupShuffleSplit</code> shuffles <i>groups</i>, not rows. <code>groups=data["italian"]</code> makes each distinct Italian string a group. <code>next(...)</code> takes the single split it generates (n_splits=1).`],
    [8, 8, `<code>iloc</code> selects rows by position, using the index arrays from the splitter.`],
    [11, 13, `Second split on the held-out 30%: <code>test_size = 0.15 / 0.30 = 0.5</code>, half validation, half test, still grouped.`],
    [16, 18, `The check: count validation/test pairs whose Italian sentence is in train. Both print 0.`],
    [20, 20, `282,444 / 60,504 / 60,530 rows, which is 70.0 / 15.0 / 15.0%.`]
  ],
  notice: [`<code>test_size</code> in GroupShuffleSplit is a share of <i>groups</i>, not rows. Row proportions only come out at 70/15/15 because most groups have one row.`],
  questions: [
    { q: `Why does the validation set need to be grouped too, not just the test set?`,
      a: `Early stopping and checkpoint selection use validation loss. If validation leaked, you'd pick the epoch that memorises best, not the one that generalises best, and keep training past real overfitting.` }
  ],
  links: ["concept:leakage"]
},

vectorize: {
  title: "Text → integer ids",
  summary: `Builds two <code>TextVectorization</code> layers (one per language), fits each vocabulary on the training split only, and prints the first vocabulary entries.`,
  lines: [
    [3, 5, `Starts from all ASCII punctuation and removes [ and ] from the list, so the markers survive the cleanup. The printed line is what <i>will</i> be stripped.`],
    [7, 9, `Custom English standardizer: lowercase, then delete every remaining punctuation character with one regex. <code>re.escape</code> makes characters like <code>\\</code> and <code>^</code> literal inside the <code>[...]</code> class.`],
    [11, 16, `English layer: custom standardizer, output length <b>21</b> (one extra for the teacher-forcing shift). <code>output_mode="int"</code> means one id per token.`],
    [18, 22, `Italian layer: default standardizer (lowercase + strip all punctuation, apostrophes included), length 20.`],
    [24, 25, `<code>adapt()</code> scans the text and builds a frequency-sorted vocabulary. <b>Train only</b>, so the vocabulary carries no information about validation or test.`],
    [27, 33, `Checks: both markers exist. English vocabulary 13,760 (all English training words fit under the 15,000 cap); Italian 15,000 (capped). Index 0 = '' (padding), 1 = [UNK], then most frequent first.`]
  ],
  notice: [
    `The default standardizer deletes apostrophes, so <i>l'uomo</i> becomes <i>luomo</i> and <i>dell'acqua</i> becomes <i>dellacqua</i>: new "words" that inflate the Italian vocabulary. Try it in the Tokenizer lab.`,
    `English apostrophes go too ("it's" → "its"), which is why model outputs read "youre", "doesnt".`,
    `TensorFlow's lowercasing only touches A–Z. A capital accented letter survives: <i>È vero</i> gives the token <b>È</b>, while <i>è vero</i> gives <b>è</b>. They're two different vocabulary entries for the same word (verified with TextVectorization). <i>È</i> starts a lot of Italian sentences.`
  ],
  questions: [
    { q: `"[start]" is id 2 and "[end]" id 3 in the English vocabulary. Why are they ranked so high?`,
      a: `The vocabulary is sorted by frequency, and every English sentence contains exactly one [start] and one [end]. They're the two most frequent tokens.` },
    { q: `What happens to an Italian word in the test set that never appeared in training?`,
      a: `It maps to id 1, [UNK]. The model gets no information about it beyond "some unknown word here".` }
  ],
  links: ["lab:tokenizer", "lab:embspace", "concept:tokenization"]
},

dataset: {
  title: "tf.data pipeline",
  summary: `Turns a DataFrame into batches of <code>({"encoder_inputs", "decoder_inputs"}, targets)</code>, the exact input format the model expects.`,
  lines: [
    [3, 6, `<b>Teacher forcing.</b> <code>english[:, :-1]</code> drops the last position (decoder input: [start] w1 w2 …). <code>english[:, 1:]</code> drops the first (target: w1 w2 … [end]). Position <i>i</i> of the input is trained to predict position <i>i</i> of the target, which is the next word.`],
    [9, 9, `<code>from_tensor_slices</code> makes a dataset of (italian string, english string) pairs.`],
    [10, 10, `<code>cache()</code> keeps the raw strings in memory after the first pass. It comes <i>before</i> shuffle, so each epoch still gets a new order.`],
    [11, 12, `Shuffle only training data, with a buffer the size of the dataset (a full shuffle).`],
    [13, 14, `Batch first, then vectorize the whole batch of strings at once (faster than one sentence at a time). <code>AUTOTUNE</code> lets TF pick the parallelism.`],
    [16, 16, `<code>prefetch</code> prepares the next batch on the CPU while the GPU trains on the current one.`]
  ],
  notice: [`The dict keys must match the <code>name=</code> of the model's <code>keras.Input</code> layers ("encoder_inputs", "decoder_inputs"). That's how Keras routes each tensor.`],
  questions: [
    { q: `During training, the decoder sees the <i>correct</i> previous words, not its own predictions. What problem can that cause at translation time?`,
      a: `Exposure bias. At inference the decoder reads its own outputs; one early mistake puts it in a situation it never saw in training, and errors can compound. Beam search and scheduled sampling are two common responses.` }
  ],
  links: ["lab:shift", "concept:seq2seq"]
},

dscheck: {
  title: "Look at one batch",
  summary: `Builds the three datasets, pulls one training batch, and decodes the first row back to words to prove the shift is right.`,
  lines: [
    [5, 6, `All three tensors are (512, 20): 512 sentences × 20 positions.`],
    [8, 9, `<code>to_words</code> maps ids back to words, skipping 0 (padding).`],
    [11, 13, `The proof: decoder input starts with [start]; target is the same sentence shifted left by one and ends with [end].`]
  ],
  notice: [`"se qualcosa va storto chiama tom" → "if something goes wrong call tom". Decoder input has 8 words ([start] … [end]); target has 7 (no [start]). Every target word is the next word of the input.`],
  questions: [
    { q: `The decoder input still contains [end] at its last real position. What does the model learn to predict at that position?`,
      a: `The target at that position is padding (id 0), which the loss ignores because of the mask. So the [end] input position contributes nothing to training. It's harmless.` }
  ],
  links: ["lab:shift"]
},

batchprint: {
  title: "Raw batch tensors",
  summary: `Prints one batch as raw ids. Every row starts with real ids and ends in a run of zeros (padding).`,
  lines: [[1, 2, `<code>take(1)</code> pulls one batch. Decoder inputs all start with 2 = [start].`]],
  notice: [`Look at the zeros: most of each 20-wide row is padding, because the median sentence is 5–7 tokens. Masks make sure attention and the loss ignore them.`],
  questions: [
    { q: `Targets row 0 starts 91, 23, 4 and decoder input row 0 starts 2, 91, 23. Explain the pattern.`,
      a: `The target is the decoder input shifted left by one: decoder input = [start]=2, w1=91, w2=23…; target = w1=91, w2=23, w3=4…` }
  ],
  links: ["concept:masks"]
},

encoder: {
  title: "TransformerEncoder",
  summary: `One encoder block: self-attention over the Italian sentence, then a feed-forward network, each wrapped in a residual connection and LayerNorm ("Add &amp; Norm").`,
  lines: [
    [2, 3, `<code>ff_dim</code> is the feed-forward width (receives <code>latent_dim</code> = 256). <code>rate=0.1</code> is the dropout rate.`],
    [4, 6, `<b>Multi-head attention.</b> In Keras, <code>key_dim</code> is the size of <i>each</i> head. With <code>key_dim=embed_dim</code> = 256 and 4 heads, each head projects to 256 dimensions: query kernel shape (256, 4, 256). Vaswani et al. split d_model across heads (512 / 8 = 64 each). This model gives each head the full width.`],
    [7, 12, `Position-wise feed-forward network: Dense(256, ReLU) → Dense(256). It's applied to every position independently, with the same weights at every position.`],
    [13, 16, `Two LayerNorms (epsilon 1e-6) and two Dropouts (10%).`],
    [17, 17, `<b>The M1c-1 line.</b> <code>supports_masking = True</code> tells Keras this layer passes the incoming mask (from PositionalEmbedding) through to its output. The encoder output then carries the Italian padding mask into the decoder's cross-attention, which is the <i>only</i> mask cross-attention gets (see the decoder cell). M1b lacked this line, and its cross-attention put 25.7% of its weight on padding (1,000 test sentences, measured from the trained weights; your notes say 32%).`],
    [20, 20, `Self-attention: query = key = value = the Italian sequence. Every Italian position looks at every other. Keras reads the mask attached to <code>inputs</code> and applies it twice: real words give padding keys weight 0, and padding <i>rows</i> get all-zero weights, so padding positions collect nothing from the sentence. Measured on your trained weights; see the Real attention maps lab.`],
    [21, 22, `Dropout on the attention output, then <b>Add &amp; Norm</b>: LayerNorm(inputs + attention). The <code>inputs +</code> is the residual connection.`],
    [23, 25, `Same pattern for the feed-forward sublayer: LayerNorm(out1 + FFN(out1)).`]
  ],
  notice: [
    `This is <b>post-LN</b> (normalise after adding), as in the 2017 paper. Most modern models use <b>pre-LN</b> (normalise before each sublayer), which trains more stably in deep stacks. With one block it matters little.`,
    `Encoder LayerNorms use epsilon 1e-6; the decoder's use the Keras default 1e-3. Harmless, but an inconsistency inherited from mixing two code sources.`
  ],
  flags: [{ level: "info", text: `Your paper says each head is 64 wide (scaling 1/√64, tensors of shape (512, 4, 20, 64)). In this code each head is 256 wide: scaling 1/√256 = 1/16, attention scores (512, 4, 20, 20). Verified from the parameter count.` }],
  questions: [
    { q: `What would change if you passed <code>key_dim=embed_dim // num_heads</code> (64)?`,
      a: `Each head would project to 64 dimensions, matching Vaswani et al. Each attention layer's parameters drop from 1,051,904 to 263,168, and the scaling factor becomes 1/8. Over the 3 attention layers that's about 2.37M fewer parameters (14.97M → 12.60M). Whether quality changes is an experiment, not a given.` },
    { q: `Why add <code>inputs</code> back before normalising (the residual)?`,
      a: `The sublayer only has to learn a correction to its input rather than a whole new representation, and gradients get a direct path back through the addition. That keeps deep stacks trainable and preserves the token's own information alongside what attention gathered.` }
  ],
  links: ["lab:forward", "lab:attnmaps", "lab:attention", "concept:attention", "concept:mha", "concept:residual", "findings"]
},

posemb: {
  title: "PositionalEmbedding",
  summary: `Turns token ids into vectors and adds a learned vector for each position (0–19). Also defines the padding mask.`,
  lines: [
    [4, 8, `Token embedding: a learned table of 15,000 × 256. Each id looks up its row.`],
    [9, 13, `Position embedding: a learned table of 20 × 256, one vector per position. Attention itself has no sense of order; adding these vectors gives "word X at position 3" a different vector from "word X at position 7".`],
    [18, 23, `<code>tf.range(length)</code> gives [0, 1, …, 19]; look up both tables and <b>add</b> them. Output shape (batch, 20, 256).`],
    [25, 26, `<code>compute_mask</code> returns True where the id isn't 0. Keras attaches this boolean (batch, 20) mask to the output tensor, and downstream layers that support masking receive it.`]
  ],
  notice: [
    `Parameters: 15,000 × 256 + 20 × 256 = 3,845,120 per embedding layer, which matches the model summary. There are two of these (encoder, decoder).`,
    `Learned positions only exist for 0–19. A 25-token input would fail, while the sinusoidal encoding of Vaswani et al. can be computed for any position.`,
    `<code>mask_zero=True</code> on both embeddings is redundant here because <code>compute_mask</code> is overridden.`
  ],
  questions: [
    { q: `Why add the position vector instead of concatenating it?`,
      a: `Adding keeps the width at 256 and costs nothing extra; the model learns to use separate subspaces for "what" and "where". Concatenation would widen every downstream layer. Both work in principle; adding is the standard choice from the original paper.` }
  ],
  links: ["lab:embspace", "lab:positional", "lab:forward", "concept:positional", "concept:masks"]
},

decoder: {
  title: "TransformerDecoder",
  summary: `One decoder block: masked self-attention over the English generated so far, cross-attention into the encoded Italian, then a feed-forward network. Each step has Add &amp; Norm.`,
  lines: [
    [7, 14, `Two attention layers: <code>attention_1</code> (self-attention over English) and <code>attention_2</code> (cross-attention: English queries, Italian keys/values). Both 4 heads × 256.`],
    [15, 18, `Feed-forward: Dense(256, ReLU) → Dense(256). No dropout inside the decoder block.`],
    [24, 24, `<b>In your model, <code>mask</code> is always <code>None</code>.</b> Keras 3 fills in a layer's <code>mask</code> argument automatically only when <code>call</code> takes a single tensor. This call takes two (<code>inputs</code>, <code>encoder_outputs</code>), so nothing is passed. Verified by recording <code>mask</code> inside the assembled model.`],
    [25, 25, `Causal mask (batch, 20, 20): position i may only see positions j ≤ i, so the decoder can't peek at the words it's supposed to predict. This one <i>is</i> used, by <code>attention_1</code>.`],
    [26, 30, `<b>Dead code.</b> Because <code>mask</code> is None, the <code>else</code> branch always runs and <code>padding_mask</code> is None. If it did run, it would combine the <i>English</i> padding mask with the causal mask and apply it to cross-attention, which would wrongly stop English position i from seeing Italian words after position i.`],
    [31, 36, `Masked self-attention over English: the explicit causal mask, plus the English padding mask Keras reads from <code>inputs</code> automatically.`],
    [38, 38, `Add &amp; Norm.`],
    [40, 45, `<b>Cross-attention.</b> Queries come from the English, keys and values from the encoder output. <code>attention_mask</code> is None, so the only mask is whatever Keras finds attached to <code>encoder_outputs</code>. <b>M1c-1</b>: the encoder passes the Italian padding mask through (<code>supports_masking</code>), so padding is excluded and every English position sees every real Italian word, which is the correct cross-attention. <b>M1b</b>: no mask arrives, so it attends to padding too (25.7% of its cross-attention on 1,000 test sentences).`],
    [47, 50, `Add &amp; Norm, then feed-forward, then Add &amp; Norm.`],
    [54, 65, `Builds the lower-triangular mask: <code>i >= j</code> compares row index with column index, then <code>tf.tile</code> copies it once per sentence in the batch.`]
  ],
  notice: [
    `The code reads as if cross-attention were masked by lines 26–30, but in Keras 3 it isn't: the masking that actually happens is implicit, through masks attached to tensors. That makes the behaviour hard to see from the code. Passing masks explicitly (as arguments) would make it say what it does.`,
    `What M1b's padding attention actually reached: in your trained M1b, 25.7% of cross-attention lands on Italian padding positions (1,000 test sentences). Those encoder outputs carry <b>no sentence information</b>: padding rows of the encoder's self-attention are all zero, so a padding position's output depends only on its position. If padding access helped M1b, it was as an "attention sink" (somewhere to put weight when nothing is relevant) or as a length signal (how much padding is visible tells the decoder how long the Italian was), not as a summary of the words.`,
    `The correct cross-attention mask is the Italian padding mask only, with no causal part: every English position may look at every real Italian word. That's exactly what M1c-1 ends up with.`
  ],
  flags: [{ level: "warn", text: `Lines 24–30 never execute in Keras 3 (<code>mask</code> is always None here). M1c-1's cross-attention is correctly masked anyway, through the mask its encoder passes along; M1b's isn't, which is why it attends to padding. An earlier version of this guide called this a causal cross-attention bug; the end-to-end test showed that was wrong.` }],
  questions: [
    { q: `The English sentence is 9 tokens and the Italian 4 (then padding). In the model as it actually runs, which Italian positions can English position 2 attend to, in M1b and in M1c-1?`,
      a: `M1c-1: Italian 0–3, all the real words and no padding. M1b: all 20 positions, including the 16 padding positions, because no key mask reaches its cross-attention. Neither has a causal limit. Compare the modes in the Mask Explorer.` },
    { q: `Why is the causal mask essential in <code>attention_1</code> but would be wrong in <code>attention_2</code>?`,
      a: `In self-attention the keys are future English words, which the model must not see while learning to predict them. In cross-attention the keys are the Italian source, which is fully known before translation starts; there's nothing to hide.` },
    { q: `How could you have caught that lines 26–30 never run?`,
      a: `Test the assembled model, not the layer on its own: change one Italian word and check which English outputs change, or record the value of <code>mask</code> inside <code>call</code>. A layer tested in isolation receives whatever you pass it, which can differ from what the framework passes inside a model.` }
  ],
  links: ["lab:attnmaps", "lab:masks", "concept:masks", "concept:crossattn", "findings"]
},

model: {
  title: "Assemble and compile",
  summary: `Wires the layers into an encoder model and a decoder model, joins them into one <code>transformer</code>, and compiles it with Adam and sparse categorical cross-entropy.`,
  lines: [
    [1, 12, `<code>edit_distance</code>: a similarity metric (1 − normalised edit distance). It's defined but <b>never used</b>: compile() only lists "accuracy".`],
    [15, 18, `Encoder: ids → PositionalEmbedding → one TransformerEncoder. <code>shape=(None,)</code> means "any length", but the position table limits it to 20.`],
    [20, 21, `Decoder inputs: English ids, plus a placeholder for encoder outputs (any length × 256).`],
    [22, 25, `Decoder: embed → one TransformerDecoder → Dropout(0.5) → Dense(15,000, softmax). The output is a probability distribution over the English vocabulary at every position: (batch, 20, 15000).`],
    [26, 26, `The decoder is built as its own Model (the Chollet pattern), so it could be reused at inference with cached encoder outputs.`],
    [28, 31, `Calls the decoder on the real encoder outputs and wraps everything as one model with two inputs and one output.`],
    [32, 34, `Adam (default learning rate 0.001). Sparse categorical cross-entropy: the target is an integer id, compared with the predicted distribution. Accuracy = share of positions where the argmax is right.`]
  ],
  notice: [
    `Total 14,966,680 parameters. The two embedding tables (3.85M each) and the output layer (3.86M) hold over 75% of them. The attention and feed-forward layers that do the "thinking" are about 3.4M.`,
    `The output layer has 15,000 units, but the English vocabulary only has 13,760 entries, so 1,240 outputs can never be a correct target (about 318k unused parameters).`,
    `Loss and accuracy ignore padding positions: we checked that Keras's loss equals the hand-computed loss over real tokens only. The "functional … will destroy the mask" warning doesn't stop that.`
  ],
  flags: [{ level: "info", text: `<code>edit_distance</code> is unused. Either add it to <code>metrics=</code> or delete it.` }],
  questions: [
    { q: `Validation accuracy is ~0.91. Does that mean 91% of translations are correct?`,
      a: `No. It's token-level accuracy under teacher forcing: given the correct previous words, the next word is right 91% of the time. One wrong token makes a whole sentence imperfect, and at inference the model reads its own mistakes. Exact-match on whole sentences was 58.5% for M1c-1.` }
  ],
  links: ["lab:shapes", "lab:output", "concept:training"]
},

train: {
  title: "Training with callbacks",
  summary: `When <code>is_training</code> is True: fit with a timer, best-checkpoint saving, early stopping and a CSV log. Either way, loads the best saved weights.`,
  lines: [
    [1, 5, `A custom callback: records wall-clock seconds per epoch into <code>logs</code>. Because it runs first in the callback list, the CSVLogger sees <code>epoch_seconds</code> and writes it to the file.`],
    [7, 8, `Output paths. These now need updating after the folder rename.`],
    [11, 17, `ModelCheckpoint: after each epoch, save weights only if <code>val_loss</code> is the best so far.`],
    [18, 23, `EarlyStopping: stop after 10 epochs without a new best val_loss, and restore the best weights. M1b's best was epoch 15 (val_loss 0.4225), so it stopped at 25.`],
    [24, 24, `CSVLogger: one row per epoch, flushed to disk, so the history survives a kernel crash.`],
    [27, 29, `<code>fit()</code> with the training and validation datasets.`],
    [31, 31, `Always reload the best checkpoint. The "Skipping variable loading for optimizer" warning is harmless: you're not resuming training.`]
  ],
  notice: [`Patience 10 is generous: it let M1b train 10 extra epochs past its best. Lower patience saves time; the checkpoint already keeps the best weights.`],
  questions: [
    { q: `Why monitor val_loss rather than val_accuracy?`,
      a: `Loss reflects the whole predicted distribution (how confident the model is in the right word), so it reacts earlier and more smoothly. Accuracy only changes when an argmax flips. Your curves show accuracy still rising while val_loss had already turned up: the model grew more overconfident on its mistakes.` }
  ],
  links: ["concept:training"]
},

curves: {
  title: "Learning curves",
  summary: `Plots training vs validation loss and accuracy per epoch from the CSV log.`,
  lines: [[3, 6, `One subplot for loss and one for accuracy, train vs validation. <code>epoch + 1</code> because Keras counts epochs from 0.`]],
  notice: [`The overfitting signature in M1b: training loss keeps falling while validation loss bottoms out at epoch 15 (0.4225) and creeps up to 0.4363 by epoch 25.`],
  questions: [
    { q: `What would underfitting look like on these plots?`,
      a: `Both training and validation loss staying high and close together, still falling when training stops. The model lacks capacity or training time. Overfitting is the opposite: training keeps improving while validation gets worse.` }
  ],
  links: ["concept:training"]
},

evaluate: {
  title: "Validation check",
  summary: `Re-computes loss and accuracy on the validation set with the loaded weights: [0.4246, 0.9092].`,
  lines: [[1, 1, `<code>evaluate()</code> runs the validation set once in inference mode (dropout off). It matches M1c-1's best epoch, which confirms the right weights loaded.`]],
  notice: [`The 0.4246 here equals M1c-1's best val_loss from training, a quick proof the checkpoint matches the log.`],
  questions: [{ q: `Why isn't this the number you report in the paper?`, a: `It's teacher-forced token accuracy on the validation set, which was used for model selection. The paper reports BLEU/chrF on the untouched test subset with real (non-teacher-forced) decoding.` }],
  links: ["concept:metrics"]
},

decode: {
  title: "Greedy decoding, one sentence",
  summary: `Translates by repeatedly running the model and appending the most likely next word until it predicts [end].`,
  lines: [
    [1, 2, `A dictionary from id to word for the English vocabulary.`],
    [4, 5, `Strips the markers for display.`],
    [8, 9, `Vectorize the Italian once; start the English with just "[start]".`],
    [10, 11, `Each step re-vectorizes the English-so-far into 21 ids and drops the last, giving the 20-long decoder input.`],
    [12, 12, `A <b>full forward pass</b> of encoder and decoder for every word generated.`],
    [14, 16, `<code>predictions[0, i, :]</code> is the distribution at position i, which is the word after the i-th input token. <code>argmax</code> takes the single most likely word: <b>greedy</b> decoding.`],
    [18, 19, `Stop on [end].`]
  ],
  notice: [
    `Cost: up to 20 forward passes per sentence, each recomputing the encoder and the decoder over every earlier position. Real systems cache the encoder output and the decoder's keys and values (a KV cache).`,
    `Greedy can't take back a word. Beam search keeps the k best partial translations at each step and usually scores higher.`
  ],
  questions: [
    { q: `Why does the code read position <code>i</code> and not the last position of the output?`,
      a: `The decoder input is always padded to 20. After i words have been generated, the newest real token sits at position i, so the prediction for the next word is at position i; positions after it are padding.` }
  ],
  links: ["lab:output", "lab:greedy", "concept:decoding"]
},

samples: {
  title: "20 random test translations",
  summary: `Picks 20 test sentences with a seeded random generator and prints Italian, reference and model output.`,
  lines: [[2, 6, `<code>rng.choice(..., replace=False)</code> picks 20 distinct indices. Seeded, so it's the same 20 every run.`]],
  notice: [
    `"Loro hanno pranzato assieme" → model "they had lunch together", reference "They ate lunch together". A correct translation, but BLEU counts the different word as an error. A single reference punishes valid paraphrases.`,
    `"Grazie per essere venuta a trovarmi" → reference says "Thank you <b>very much</b> for coming to see me", although the Italian has no "molto". The model's "thank you for coming to see me" is arguably more faithful. References are not ground truth.`,
    `"Per lui finirla in un giorno sarebbe impossibile" → "to finish it in a day it would be impossible": "for him" was dropped. A real omission error.`
  ],
  questions: [{ q: `Pick one example above and classify the error with your error-analysis categories.`, a: `"Per lui finirla…" is an omission ("per lui" dropped). "they had lunch" is a valid paraphrase, not an error, a case for multiple references. The "very much" example is a reference error.` }],
  links: ["concept:metrics", "lab:bleu"]
},

subset: {
  title: "Fixed 5,000-sentence test subset",
  summary: `Keeps one row per Italian sentence, samples 5,000 with a fixed seed, and saves them so every model is scored on the same sentences.`,
  lines: [
    [4, 4, `<code>drop_duplicates(subset="italian")</code> keeps the <i>first</i> English translation of each Italian sentence and throws the others away.`],
    [5, 6, `Seeded sample, saved to CSV. The pretrained-model notebook reads the same file.`]
  ],
  notice: [`The dropped duplicate translations are valid alternative references. sacreBLEU accepts several reference lists, so keeping them would credit paraphrases (for M1 and M2 alike) and is a cheap, defensible improvement.`],
  questions: [{ q: `Why score a fixed subset instead of all 60,530 test pairs?`, a: `Decoding was slow before batching, and one fixed subset guarantees every model (Keras and PyTorch) is scored on identical inputs. With batched decoding taking ~14 s for 5,000, the full unique test set is now affordable.` }],
  links: ["concept:metrics"]
},

batchdecode: {
  title: "Batched greedy decoding",
  summary: `The same greedy algorithm, but for 500 sentences at once: one forward pass per position for the whole batch.`,
  lines: [
    [8, 8, `Vectorize all Italian sentences: (n, 20).`],
    [11, 12, `Target array (n, 20) of zeros (padding), with [start] in column 0.`],
    [15, 18, `19 steps: run the model on the whole batch, take the argmax at column i, write it into column i + 1. Every sentence advances one word per step.`],
    [21, 28, `Convert ids to words, stopping at [end] or padding. Sentences that finished early just keep generating ignored tokens.`],
    [31, 36, `Process the list in chunks of 500 so the GPU doesn't run out of memory.`],
    [39, 42, `A correctness check: the batched version must match the one-at-a-time version exactly. 20 out of 20.`]
  ],
  notice: [`5,000 sentences in 14.3 s: 10 chunks × 19 forward passes = 190 passes, instead of up to 20 passes for each of the 5,000 sentences.`, `Writing an equivalence check before trusting the fast version is the right habit.`],
  questions: [{ q: `Can the batched version ever produce a different translation from the one-sentence version?`, a: `It's designed to be identical (same greedy rule, same inputs). Two subtle differences: the batch loop runs 19 steps (max 19 words) while decode_sequence allows 20, and GPU arithmetic on a batch can differ in the last decimal places, which in theory could flip a near-tie argmax. The 20/20 check makes that unlikely.` }],
  links: ["lab:greedy", "concept:decoding"]
},

score: {
  title: "BLEU and chrF",
  summary: `Normalizes the references the same way the model's output is normalized, translates all 5,000 sentences, and scores with sacreBLEU.`,
  lines: [
    [3, 8, `<code>normalize</code>: remove markers, lowercase, delete punctuation, collapse spaces. Fairness: the model can't output capitals or punctuation, so the references mustn't contain them either.`],
    [13, 14, `Translate everything with the batched decoder.`],
    [16, 17, `<code>corpus_chrf</code> / <code>corpus_bleu</code> take the hypotheses and a <i>list</i> of reference streams (here one: <code>[reference_list]</code>). Corpus scores pool n-gram statistics over all sentences; they are not averages of sentence scores.`],
    [20, 20, `Saves outputs for error analysis and the bootstrap test in the pretrained notebook.`]
  ],
  notice: [`The variable is still called <code>m1b_translations</code>, but in this run it holds M1c-1's output. Rename it to something like <code>translations</code> to avoid confusion.`],
  questions: [{ q: `Why compute both BLEU and chrF?`, a: `BLEU matches whole words (1–4-grams) and is the field's standard. chrF matches character n-grams, so near-misses like "played"/"playing" get partial credit, and it correlates better with human judgement for morphologically rich languages. Agreement between the two strengthens a conclusion.` }],
  links: ["lab:bleu", "concept:metrics"]
}
};
