/* Multiple-choice questions. Hand-written; facts come from walkthrough.js, library.js and the notebook's saved outputs.
   One entry per question: route = the page it belongs to ("cell-<id>" or "concept-<id>"),
   a = index of the correct option, opts = [text, why] where "why" explains that option, right or wrong.
   Options are shuffled on screen, so their order here doesn't matter. Keep ids stable: progress is stored by id. */
window.QUIZ = [

/* ---------- Setup ---------- */
{ id: "config-vocab", route: "cell-config", a: 0,
  q: `<code>vocab_size = 15000</code>, yet the Italian vocabulary holds only 14,998 real words. Why?`,
  opts: [
    [`Index 0 (padding) and index 1 (<code>[UNK]</code>) are reserved inside the 15,000 budget`, `Right. TextVectorization always reserves <code>''</code> = 0 for padding and <code>[UNK]</code> = 1 for unknown words, and both count toward <code>max_tokens</code>.`],
    [`<code>[start]</code> and <code>[end]</code> take two of the slots`, `The markers are only added to the English side, so they live in the English vocabulary, not the Italian one.`],
    [`Two slots are kept for punctuation marks`, `Punctuation is stripped before the vocabulary is built, so it never gets a slot.`],
    [`Keras rounds the budget down to an even number of words`, `There's no rounding. The two missing slots are the reserved padding and [UNK] ids.`]
  ] },
{ id: "config-seqlen", route: "cell-config", a: 1,
  q: `If you raised <code>sequence_length</code> from 20 to 40, roughly how much more work would each attention score matrix need?`,
  opts: [
    [`2×`, `That's how the feed-forward layers grow (linearly with length). Attention compares every position with every other, so it grows faster.`],
    [`4×`, `Right. The score matrix is length × length: 40² / 20² = 4.`],
    [`8×`, `That would be cubic growth. Attention scores grow with length², not length³.`],
    [`No change: attention cost depends on <code>embed_dim</code>, not length`, `Width matters too, but the (T × T) score matrix grows with sequence length T.`]
  ] },
{ id: "config-istraining", route: "cell-config", a: 2,
  q: `What does <code>is_training = False</code> do?`,
  opts: [
    [`Turns dropout off for the whole notebook`, `Keras turns dropout off automatically at inference. <code>is_training</code> is your own flag that controls whether <code>fit()</code> runs.`],
    [`Trains the model but doesn't save the weights`, `It's the opposite: it doesn't train at all.`],
    [`Skips <code>fit()</code> and loads the saved best weights, so a re-run can't overwrite results`, `Right. The notebook runs end to end in about a minute and reproduces the saved outputs.`],
    [`Evaluates on the validation set instead of the test set`, `Which split is evaluated doesn't depend on this flag.`]
  ] },
{ id: "setup-memgrowth", route: "cell-setup", a: 3,
  q: `Why does the setup cell turn on GPU memory growth?`,
  opts: [
    [`It makes training faster`, `Memory growth doesn't speed anything up. It only changes how much VRAM TensorFlow reserves.`],
    [`<code>set_random_seed</code> only works with it`, `Seeding is independent of how GPU memory is allocated.`],
    [`It lets TensorFlow spill into system RAM when VRAM is full`, `That's not what it does. It controls whether TF grabs all VRAM up front or as needed.`],
    [`Without it TensorFlow reserves nearly all VRAM at start-up, so a second notebook (like the PyTorch M2 one) runs out of memory`, `Right. With memory growth on, TF takes only what it needs, so other processes can share the GPU.`]
  ] },
{ id: "setup-seed", route: "cell-setup", a: 0,
  q: `M1b was trained once with seed 415. What does the fixed seed give you?`,
  opts: [
    [`A repeatable run on the same machine, but no measure of how much results vary between runs`, `Right. To say M1b beats M1c-1, you need several seeds per model and a look at the spread. That's roadmap item 1.`],
    [`Proof that M1b's score is "the" score for that architecture`, `One seed is one sample. Another seed could land higher or lower.`],
    [`Identical results on the 3080 and the 5090`, `GPU kernels can differ slightly between runs and between GPU models, even with the same seed.`],
    [`Proof that the M1b vs M1c-1 difference isn't due to chance`, `The bootstrap covers test-sentence sampling. Training-run variation needs more seeds.`]
  ] },

/* ---------- Data ---------- */
{ id: "load-markers", route: "cell-load", a: 1,
  q: `Why do <code>[start]</code> and <code>[end]</code> go only on the English side?`,
  opts: [
    [`TextVectorization adds markers to the Italian automatically`, `It doesn't add any markers. The load cell adds them by hand, and only to English.`],
    [`The decoder writes English one word at a time: it needs a first input and a stop signal. The encoder reads the whole Italian sentence at once.`, `Right. The encoder never generates anything, so it needs neither marker.`],
    [`Italian sentences are shorter, so they don't need them`, `Length has nothing to do with it. The markers are about generating, not reading.`],
    [`The markers tell the encoder where the English begins`, `The encoder never sees English. It only reads the Italian.`]
  ] },
{ id: "load-select", route: "cell-load", a: 2,
  q: `What does <code>data = raw[["italian", "english"]].copy()</code> do?`,
  opts: [
    [`Renames the columns to italian and english`, `They already have those names from <code>names=</code> in <code>read_csv</code>. This line selects and reorders them.`],
    [`Drops duplicate Italian sentences`, `No rows are dropped here. Duplicates are handled by the grouped split and, later, by <code>drop_duplicates</code> in the subset cell.`],
    [`Keeps two columns (dropping attribution), puts source before target, and makes an independent table`, `Right. The double brackets return a DataFrame in the listed order, and <code>.copy()</code> means the next line's edit can't touch <code>raw</code>.`],
    [`Returns a Series of (italian, english) pairs`, `A list inside the brackets returns a DataFrame. A single string would return a Series.`]
  ] },
{ id: "load-quote", route: "cell-load", a: 3,
  q: `Why read the file with <code>quoting=csv.QUOTE_NONE</code>?`,
  opts: [
    [`It deletes all quotation marks from the text`, `Nothing is deleted. Quotes are kept as ordinary characters.`],
    [`UTF-8 accents need it`, `Accents are handled by <code>encoding="utf-8"</code>.`],
    [`It makes reading faster`, `Speed isn't the reason. It's about parsing correctly.`],
    [`It treats <code>"</code> as an ordinary character, so a sentence starting with a quote isn't read as a quoted field that swallows tabs or line breaks`, `Right. Example: <i>"Guarda.", disse.</i> stays one field.`]
  ] },
{ id: "head-tu", route: "cell-head", a: 0,
  q: `<i>Corri</i>, <i>Corra</i> and <i>Correte</i> all map to "Run!". What does that tell you?`,
  opts: [
    [`Italian marks distinctions English doesn't (tu / Lei / voi), so Italian → English is many-to-one`, `Right. The reverse direction is harder: the model would have to guess which "you" was meant.`],
    [`They're duplicates that leak between splits`, `They're three different Italian strings, so grouping treats them as three separate groups, which is correct.`],
    [`They're data errors to remove`, `They're correct translations. English just has one form where Italian has three.`],
    [`The model can't learn them, because they share a target`, `Many inputs mapping to one output is easy to learn. One input mapping to many outputs is the hard case.`]
  ] },
{ id: "explore-repeats", route: "cell-explore", a: 1,
  q: `There are 0 exact duplicate pairs, yet 28,541 pairs reuse an Italian sentence that appears elsewhere. So those repeats…`,
  opts: [
    [`…are exact duplicates that <code>duplicated()</code> missed`, `<code>duplicated()</code> checks the whole pair and found none, so every repeat differs somewhere.`],
    [`…all have a different English translation`, `Right. The same Italian is translated several ways, and those are free extra references for scoring.`],
    [`…differ only in punctuation, like "Ciao!" vs "Ciao."`, `<code>nunique()</code> counts "Ciao!" and "Ciao." as different strings, so they aren't counted as repeats.`],
    [`…have missing English translations`, `The cell found no missing values.`]
  ] },
{ id: "lengths-21", route: "cell-lengths", a: 2,
  q: `The English vectorizer outputs 21 tokens, not 20. Why +1?`,
  opts: [
    [`To make room for <code>[start]</code>`, `The markers already fit inside the length like any other token. The +1 is about what happens after vectorizing.`],
    [`English sentences are longer on average`, `Both languages are capped at the same 20 positions for the model. The extra one is consumed by the shift.`],
    [`Teacher forcing makes two shifted copies: input <code>[:-1]</code> and target <code>[1:]</code>, 20 each`, `Right. Cutting one token off each end of 21 leaves exactly 20 for each.`],
    [`Index 0 is padding, so lengths count from 1`, `Padding is an id, not a position offset.`]
  ] },
{ id: "lengths-cut", route: "cell-lengths", a: 0,
  q: `What share of Italian sentences are longer than the 20-token cap (and get truncated)?`,
  opts: [
    [`0.11%`, `Right (0.12% for English). The median Italian sentence is just 5 tokens.`],
    [`1.18%`, `That's the share of Italian word occurrences outside the 15,000-word vocabulary.`],
    [`9.76%`, `That's the share of test pairs a random row split would leak.`],
    [`5%`, `Much lower: 99% of Italian sentences have 12 tokens or fewer.`]
  ] },
{ id: "vocab-occurrences", route: "cell-vocab", a: 3,
  q: `Why judge the vocabulary by its coverage of word <i>occurrences</i> rather than its share of distinct words?`,
  opts: [
    [`The share of distinct words can't be computed`, `It can: 15,000 of 30,227 is about 50%. It's just the less useful number.`],
    [`Occurrence counts are smaller, so they're more conservative`, `It's the other way round: occurrence coverage is the higher number (98.82%).`],
    [`Keras sizes the vocabulary by occurrences`, `Keras keeps the top-N most frequent words, but that isn't why occurrence coverage is the right measure.`],
    [`Word frequencies have a long tail: what matters is how often the model meets an unknown word, and that's 1.18% of occurrences`, `Right. Half the distinct words are rare enough that leaving them out costs little.`]
  ] },
{ id: "vocab-tom", route: "cell-vocab", a: 1,
  q: `The most common Italian word is "tom" (100,188 times). What does that tell you?`,
  opts: [
    [`Italian uses "tom" as a function word`, `It's the name Tom. Tatoeba contributors use it in a huge number of example sentences.`],
    [`The dataset has a real bias: Tatoeba is full of "Tom" sentences`, `Right. It's worth naming in the paper's data-bias section.`],
    [`The tokenizer has a bug`, `The count is real, as the raw data shows.`],
    [`Names should be removed from the vocabulary`, `Removing them would break translation of every Tom sentence. The point is to report the bias.`]
  ] },
{ id: "leak-why", route: "cell-leak", a: 0,
  q: `A random row split puts 5,904 test pairs (9.76%) whose Italian also appears in training. Why is that leakage, even when the English differs?`,
  opts: [
    [`The model already learned a mapping for that exact input, so its test score reflects memorising, not generalising`, `Right. Leaked pairs inflate test scores compared with truly unseen sentences.`],
    [`It isn't leakage if the reference translation differs`, `The input is what matters. The model has seen this exact Italian sentence during training.`],
    [`It only affects BLEU, not chrF`, `Any metric on leaked inputs overstates real-world performance.`],
    [`It only matters for validation, not test`, `It matters for both: validation picks the checkpoint, and test is what you report.`]
  ] },
{ id: "split-groups", route: "cell-split", a: 2,
  q: `In <code>GroupShuffleSplit(test_size=0.30)</code> with <code>groups=data["italian"]</code>, the 0.30 is a share of…`,
  opts: [
    [`…rows`, `Not rows. Row shares only come out at 70/15/15 because most groups have a single row.`],
    [`…words`, `The splitter never looks at words.`],
    [`…groups, meaning unique Italian sentences`, `Right. Every copy of a sentence lands in the same split, which is what removes the leak.`],
    [`…batches`, `Batching happens later, in the tf.data pipeline.`]
  ] },
{ id: "split-val", route: "cell-split", a: 3,
  q: `Why must the validation set be grouped too, not just the test set?`,
  opts: [
    [`Keras requires all splits to have the same structure`, `Keras doesn't know how you split the data.`],
    [`It doesn't need to be. Only the test set matters.`, `Validation drives model selection, so leakage there picks the wrong model.`],
    [`<code>adapt()</code> builds the vocabulary from it`, `<code>adapt()</code> uses the training split only.`],
    [`Early stopping and checkpointing use validation loss. A leaky validation set rewards the epoch that memorises best.`, `Right. You'd keep training past the point where generalisation actually got worse.`]
  ] },

/* ---------- Input pipeline ---------- */
{ id: "vec-strip", route: "cell-vectorize", a: 0,
  q: `<code>strip_chars = string.punctuation</code>, then <code>.replace("[", "").replace("]", "")</code>. What's the effect?`,
  opts: [
    [`The brackets come off the list of characters to delete, so <code>[start]</code> and <code>[end]</code> survive standardization`, `Right. <code>""</code> is an empty string, so the brackets are removed from the <i>list</i>. The sentences are only cleaned later, by the regex in <code>english_standardize</code>.`],
    [`The brackets in each sentence are replaced with spaces`, `<code>""</code> is empty, not a space. And this line edits the list of characters, not the sentences.`],
    [`The brackets are stripped along with all other punctuation`, `It's the reverse: everything else is stripped, and the brackets are spared.`],
    [`Brackets are added around every word`, `Nothing is added. The markers come from the load cell.`]
  ] },
{ id: "vec-adapt", route: "cell-vectorize", a: 1,
  q: `Why call <code>adapt()</code> on the training split only?`,
  opts: [
    [`It's faster`, `It is a bit faster, but that's not the reason.`],
    [`So the vocabulary carries no information from validation or test`, `Right. Otherwise the word list would already "know" which words appear in the held-out data.`],
    [`The test set has no English column`, `It does. The test set has references.`],
    [`Adapting on all data would crash`, `It would run fine. It would just leak.`]
  ] },
{ id: "vec-apostrophe", route: "cell-vectorize", a: 2,
  q: `What does the default Italian standardizer turn <i>l'uomo</i> into?`,
  opts: [
    [`"l uomo" (two tokens)`, `That's what you'd get by replacing apostrophes with a space, a suggested fix. The default deletes them.`],
    [`"l'uomo" (unchanged)`, `The apostrophe is in <code>string.punctuation</code>, so it's stripped.`],
    [`"luomo", a new "word" that inflates the vocabulary`, `Right. The same happens to <i>dell'acqua</i> → <i>dellacqua</i>. Try it in the Tokenizer lab.`],
    [`"uomo"`, `Only the apostrophe goes, not the article. That's why the two get glued together.`]
  ] },
{ id: "vec-ids", route: "cell-vectorize", a: 3,
  q: `In the English vocabulary, <code>[start]</code> is id 2 and <code>[end]</code> is id 3. Why so near the front?`,
  opts: [
    [`Keras reserves ids 2 and 3 for special tokens`, `Keras only reserves 0 (padding) and 1 ([UNK]).`],
    [`The vocabulary is alphabetical, and "[" sorts first`, `The vocabulary is sorted by frequency, not alphabetically.`],
    [`They were inserted by hand before <code>adapt()</code>`, `They're learned from the data like every other token.`],
    [`The vocabulary is sorted by frequency, and every English sentence has exactly one of each`, `Right. They're the two most frequent tokens, so they come straight after 0 and 1.`]
  ] },
{ id: "ds-shift", route: "cell-dataset", a: 0,
  q: `With decoder input <code>english[:, :-1]</code> and target <code>english[:, 1:]</code>, position <i>i</i> of the decoder input is trained to predict…`,
  opts: [
    [`…the next word of the sentence`, `Right. Input [start] → target "if", input "if" → target "something", and so on.`],
    [`…the same word (an autoencoder)`, `The target is shifted left by one, so each position predicts the following word.`],
    [`…the sentence's last word`, `Every position has its own target: its next word.`],
    [`…the Italian word at position <i>i</i>`, `Targets are English. Italian word order doesn't line up with English position by position.`]
  ] },
{ id: "ds-exposure", route: "cell-dataset", a: 1,
  q: `During training the decoder sees the <i>correct</i> previous words. What problem does that create at translation time?`,
  opts: [
    [`Vanishing gradients`, `That's a training-dynamics problem and unrelated to teacher forcing.`],
    [`Exposure bias: at inference it reads its own outputs, so one early mistake leads into situations it never practised`, `Right. Beam search and scheduled sampling are two common responses.`],
    [`Data leakage`, `Teacher forcing uses the training targets, which is legitimate.`],
    [`Overfitting to padding`, `Padding positions are masked out of the loss.`]
  ] },
{ id: "ds-keys", route: "cell-dataset", a: 2,
  q: `The pipeline yields <code>{"encoder_inputs": …, "decoder_inputs": …}</code>. What must those keys match?`,
  opts: [
    [`The DataFrame's column names`, `The columns are "italian" and "english". The keys refer to model inputs.`],
    [`The names of the layer classes`, `Class names like TransformerEncoder don't matter here.`],
    [`The <code>name=</code> of the model's <code>keras.Input</code> layers`, `Right. That's how Keras routes each tensor to the right input.`],
    [`Nothing; Keras matches inputs by position`, `With a dict, Keras matches by name.`]
  ] },
{ id: "dscheck-target", route: "cell-dscheck", a: 3,
  q: `The decoder input is "[start] if something goes wrong call tom [end]". What's the target?`,
  opts: [
    [`"[start] if something goes wrong call tom"`, `That's the decoder input with the last token dropped (the <code>[:-1]</code> side), not the target.`],
    [`The same as the decoder input`, `The target is shifted by one position.`],
    [`"se qualcosa va storto chiama tom"`, `That's the Italian source, which goes to the encoder.`],
    [`"if something goes wrong call tom [end]"`, `Right. The same sentence shifted left by one. It never contains [start], and it ends with [end].`]
  ] },
{ id: "batch-padding", route: "cell-batchprint", a: 0,
  q: `Most of each 20-wide row is zeros (padding). Why doesn't that mess up training?`,
  opts: [
    [`Masks: the loss doesn't score padding positions, and padding keys are excluded from attention`, `Right, with one exception the Model cells cover: M1b's cross-attention gets no mask, so it attends to Italian padding.`],
    [`Zeros multiply out, so padding contributes nothing on its own`, `Id 0 is looked up in the embedding table like any other id, and its vector isn't zero. Without masks it would be used.`],
    [`Keras trims each batch to its longest sentence`, `Every batch is a fixed 20 wide. Masks do the work.`],
    [`Padding is removed before the batch reaches the GPU`, `The zeros are in the tensors the GPU receives, as the printout shows.`]
  ] },

/* ---------- Model ---------- */
{ id: "enc-headwidth", route: "cell-encoder", a: 1,
  q: `<code>MultiHeadAttention(num_heads=4, key_dim=embed_dim)</code> with <code>embed_dim = 256</code>. How wide is each head?`,
  opts: [
    [`64`, `That's the Vaswani convention (256 / 4). In Keras, <code>key_dim</code> <i>is</i> each head's size, and you passed 256.`],
    [`256`, `Right. Each head projects to the full 256, which gives 4× the attention parameters of the split convention.`],
    [`1,024`, `That's 4 × 256, the combined width of all heads, not one head.`],
    [`4`, `4 is the number of heads, not their width.`]
  ] },
{ id: "enc-scale", route: "cell-encoder", a: 2,
  q: `So what scaling factor does attention actually use in your code?`,
  opts: [
    [`1/√64 = 1/8`, `That's what the paper says, but it assumes 64-wide heads. Yours are 256 wide.`],
    [`1/256`, `The scaling uses the square root of the head width.`],
    [`1/√256 = 1/16`, `Right. Keras divides by √key_dim, and key_dim is 256.`],
    [`1/√4 = 1/2`, `The scaling depends on head width, not on the number of heads.`]
  ] },
{ id: "enc-supports", route: "cell-encoder", a: 0,
  q: `What does M1c-1's one-line change, <code>self.supports_masking = True</code>, do?`,
  opts: [
    [`Passes the Italian padding mask through to the encoder's output, so the decoder's cross-attention can exclude padding`, `Right. Without it (M1b), no mask reaches cross-attention and it attends to Italian padding.`],
    [`Adds a causal mask to the encoder`, `The encoder reads the whole sentence. A causal mask would be wrong there.`],
    [`Makes dropout skip padding positions`, `Dropout doesn't read masks.`],
    [`Lets the encoder accept sentences longer than 20 tokens`, `Length is limited by the 20-position embedding table, and masking doesn't change that.`]
  ] },
{ id: "enc-residual", route: "cell-encoder", a: 3,
  q: `Why add <code>inputs</code> back before the LayerNorm (the residual connection)?`,
  opts: [
    [`It doubles the model's capacity`, `It adds no parameters.`],
    [`The shapes wouldn't match without it`, `The attention output already has the input's shape. That's what makes the addition possible.`],
    [`It replaces the positional embeddings`, `Position information comes from the embedding layer, and the residual just carries it forward.`],
    [`The sublayer only has to learn a correction, and gradients get a direct path back through the addition`, `Right. It keeps deep stacks trainable and keeps each token's own information alongside what attention gathered.`]
  ] },
{ id: "pos-why", route: "cell-posemb", a: 0,
  q: `Why add a position vector to every token embedding?`,
  opts: [
    [`Attention has no sense of order: without positions, the same words in any order look alike`, `Right. "Tom ama Mary" and "Mary ama Tom" would be indistinguishable.`],
    [`To fill the padding positions with something`, `Padding is handled by masks. Every position gets a position vector, real or not.`],
    [`To make the vocabulary bigger`, `The vocabulary stays at 15,000. The position table is a separate 20 × 256 table.`],
    [`To scale the embeddings up`, `It's an addition of learned vectors, not a scale factor.`]
  ] },
{ id: "pos-25", route: "cell-posemb", a: 2,
  q: `Your learned position table is 20 × 256. What happens with a 25-token input?`,
  opts: [
    [`It works: positions 20–24 reuse the vector for position 19`, `No such fallback exists. The table has exactly 20 rows.`],
    [`It works: learned positions extend automatically`, `Learned tables only cover the positions they were built with. Sinusoidal encodings can be computed for any position.`],
    [`It fails: there are no learned vectors for positions 20–24`, `Right. That's one reason Vaswani et al. used sinusoids, which are defined for any position.`],
    [`The embedding silently drops the last 5 tokens`, `Truncation happens in the vectorizer, before the embedding. Feeding 25 ids directly fails.`]
  ] },
{ id: "pos-mask", route: "cell-posemb", a: 1,
  q: `What does <code>compute_mask</code> in PositionalEmbedding return?`,
  opts: [
    [`True where the id is 0 (the padding)`, `It's the reverse: True marks real tokens to keep.`],
    [`True where the id isn't 0 (the real tokens), shaped (batch, 20)`, `Right. Keras attaches it to the output tensor, and layers that support masking receive it.`],
    [`The lower-triangular causal mask`, `That's built in the decoder's <code>get_causal_attention_mask</code>.`],
    [`The attention weights`, `It returns a boolean mask, computed only from which ids are 0.`]
  ] },
{ id: "dec-causal", route: "cell-decoder", a: 3,
  q: `Why is the causal mask essential in <code>attention_1</code> (self-attention) but wrong in <code>attention_2</code> (cross-attention)?`,
  opts: [
    [`Cross-attention is too expensive to mask`, `Masking costs almost nothing. It's about what each position is allowed to see.`],
    [`Both need it`, `Cross-attention keys are the Italian source, which is fully known before translation starts.`],
    [`The causal mask is only used at inference`, `It's used in training. That's exactly what makes teacher forcing honest.`],
    [`Self-attention keys are future English words the model is learning to predict. Cross-attention keys are the Italian, which is fully known.`, `Right. Every English position may look at every real Italian word.`]
  ] },
{ id: "dec-masknone", route: "cell-decoder", a: 0,
  q: `In Keras 3, what does the decoder's <code>call(inputs, encoder_outputs, mask=None)</code> receive as <code>mask</code>?`,
  opts: [
    [`Always None: Keras fills in <code>mask</code> automatically only when <code>call</code> takes a single tensor`, `Right. So the hand-built mask code on lines 26–30 never runs.`],
    [`The English padding mask`, `It would, if <code>call</code> took one input. With two inputs, nothing is passed.`],
    [`The Italian padding mask`, `That mask reaches cross-attention another way: attached to <code>encoder_outputs</code> (in M1c-1).`],
    [`The causal mask`, `The causal mask is built inside <code>call</code>, not passed in.`]
  ] },
{ id: "dec-whatmasks", route: "cell-decoder", a: 1,
  q: `So what actually masks Italian padding in M1c-1's cross-attention?`,
  opts: [
    [`The <code>padding_mask</code> built on lines 26–30`, `Those lines never run in Keras 3. They're dead code.`],
    [`The mask Keras finds attached to <code>encoder_outputs</code>, passed through by the encoder's <code>supports_masking</code>`, `Right. The masking is implicit, which is why it's hard to see from reading the code.`],
    [`The causal mask`, `The causal mask is only for self-attention, and it would be wrong in cross-attention.`],
    [`Nothing: cross-attention is unmasked in both models`, `That's true for M1b only.`]
  ] },
{ id: "dec-m1bm1c", route: "cell-decoder", a: 2,
  q: `Can English position 2 attend to Italian padding positions, in M1b and in M1c-1?`,
  opts: [
    [`Both: yes`, `M1c-1's cross-attention receives the Italian padding mask.`],
    [`Both: no`, `M1b gets no mask in cross-attention, so it does attend to padding.`],
    [`M1b: yes. M1c-1: no.`, `Right. Neither has a causal limit; only M1c-1 excludes padding. Compare the modes in the Mask explorer.`],
    [`M1b: no. M1c-1: yes.`, `It's the other way round: the <code>supports_masking</code> fix is in M1c-1.`]
  ] },
{ id: "model-acc", route: "cell-model", a: 3,
  q: `Validation accuracy is about 0.91. What does that mean?`,
  opts: [
    [`91% of translations are fully correct`, `Whole-sentence exact match was 58.5% for M1c-1. One wrong token spoils a sentence.`],
    [`BLEU is about 91`, `BLEU is measured on decoded test translations. It was 74.7 for M1c-1.`],
    [`91% of the test sentences were seen in training`, `The grouped split has zero overlap.`],
    [`Given the correct previous words, the next word is right 91% of the time`, `Right. It's token-level, teacher-forced accuracy. At inference the model reads its own mistakes.`]
  ] },
{ id: "model-params", route: "cell-model", a: 0,
  q: `Where are more than 75% of the 14,966,680 parameters?`,
  opts: [
    [`The two embedding tables and the 15,000-way output layer`, `Right: about 3.85M + 3.85M + 3.86M. The attention and feed-forward layers are about 3.4M.`],
    [`The attention layers`, `They're large here (heads are 256 wide), but still about 3.4M together with the feed-forward layers.`],
    [`The feed-forward layers`, `With ff width 256 these are small.`],
    [`The LayerNorms`, `LayerNorms have only 2 × 256 parameters each.`]
  ] },
{ id: "model-1240", route: "cell-model", a: 1,
  q: `The output Dense layer has 15,000 units, but the English vocabulary has only 13,760 entries. What follows?`,
  opts: [
    [`Training crashes on the missing ids`, `Targets only use ids below 13,760, so nothing crashes.`],
    [`1,240 outputs can never be a correct target: about 318k parameters that only learn "never pick me"`, `Right. Sizing the output to the real English vocabulary would remove them.`],
    [`English words above id 13,760 become [UNK]`, `There are no English ids above 13,759.`],
    [`Keras trims the extra units automatically`, `It doesn't. They're in the parameter count.`]
  ] },

/* ---------- Training ---------- */
{ id: "train-stop", route: "cell-train", a: 2,
  q: `M1b's best val_loss came at epoch 15, and training stopped at 25. Why 25?`,
  opts: [
    [`<code>epochs = 25</code>`, `<code>epochs</code> is 30, a ceiling.`],
    [`Validation accuracy dropped at epoch 25`, `EarlyStopping watches val_loss, not accuracy.`],
    [`<code>patience = 10</code>: 10 epochs passed with no new best val_loss`, `Right. <code>restore_best_weights</code> then brings back epoch 15.`],
    [`A time limit on the 3080`, `There's no time limit in the callbacks.`]
  ] },
{ id: "train-valloss", route: "cell-train", a: 3,
  q: `Why monitor <code>val_loss</code> rather than <code>val_accuracy</code>?`,
  opts: [
    [`Keras can only monitor loss`, `Keras can monitor any logged metric.`],
    [`Accuracy isn't computed on validation`, `It is: <code>val_accuracy</code> appears in the log.`],
    [`Loss is always lower, so it's easier to compare`, `The value itself isn't the point. What matters is what each one measures.`],
    [`Loss reflects the whole predicted distribution, so it reacts earlier. Accuracy only moves when an argmax flips.`, `Right. Your curves show accuracy still rising while val_loss had already turned up.`]
  ] },
{ id: "curves-overfit", route: "cell-curves", a: 0,
  q: `Which pattern in M1b's curves is the overfitting signature?`,
  opts: [
    [`Training loss keeps falling while validation loss bottoms out (epoch 15) and creeps back up`, `Right: 0.4225 at epoch 15, 0.4363 by epoch 25.`],
    [`Training and validation loss stay high and close together`, `That's underfitting: the model lacks capacity or training time.`],
    [`Validation loss stays below training loss throughout`, `That can happen early (dropout is on in training only), but it isn't overfitting.`],
    [`Accuracy falls on both sets`, `Accuracy kept rising on both. The warning sign is in val_loss.`]
  ] },
{ id: "curves-underfit", route: "cell-curves", a: 1,
  q: `What would <i>underfitting</i> look like on these plots?`,
  opts: [
    [`Training loss near zero, validation loss rising`, `That's extreme overfitting.`],
    [`Both losses high and close together, still falling when training stops`, `Right. More capacity or more epochs would help.`],
    [`Validation loss much lower than training loss`, `That's unusual, but it points to dropout or a leak, not underfitting.`],
    [`A sudden spike in both losses`, `That's a training-instability sign (often the learning rate), not underfitting.`]
  ] },
{ id: "eval-notpaper", route: "cell-evaluate", a: 2,
  q: `<code>evaluate()</code> prints [0.4246, 0.9092]. Why isn't this the number your paper reports?`,
  opts: [
    [`<code>evaluate()</code> is buggy with masked models`, `It matches the best epoch in the training log exactly, which proves the right weights loaded.`],
    [`It's computed on the training data`, `It's computed on the validation set.`],
    [`It's teacher-forced token accuracy on the validation set, which was used for model selection. The paper reports BLEU/chrF on the untouched test set with real decoding.`, `Right. Different split, different task (no teacher forcing), different metric.`],
    [`These are M2's numbers`, `They're M1c-1's. The notebook loaded run_name "m1c1".`]
  ] },

/* ---------- Translate & score ---------- */
{ id: "decode-greedy", route: "cell-decode", a: 3,
  q: `What makes this decoding "greedy"?`,
  opts: [
    [`It keeps the k best partial translations at each step`, `That's beam search.`],
    [`It samples the next word at random from the distribution`, `That's sampling, used for creative text, not MT.`],
    [`It picks the most probable complete sentence`, `That's what beam search approximates. Greedy can't guarantee it.`],
    [`It takes the single most likely word (argmax) at each step and never revises it`, `Right. Fast, but one early mistake can't be undone.`]
  ] },
{ id: "decode-posi", route: "cell-decode", a: 0,
  q: `Why does the loop read <code>predictions[0, i, :]</code> rather than the last position?`,
  opts: [
    [`The decoder input is always padded to 20. After <i>i</i> words, the newest real token is at position <i>i</i>; the positions after it are padding.`, `Right. The distribution at position i is the guess for the next word.`],
    [`The last position always holds [end]`, `The last positions are padding until the sentence is long.`],
    [`Keras returns positions in reverse order`, `Positions come out in order.`],
    [`<i>i</i> indexes the batch`, `Index 0 is the batch (one sentence), and <i>i</i> is the position.`]
  ] },
{ id: "decode-slow", route: "cell-decode", a: 1,
  q: `Why is one-sentence <code>decode_sequence</code> slow?`,
  opts: [
    [`argmax over 15,000 words is expensive`, `argmax is cheap next to a forward pass.`],
    [`Every new word costs a full forward pass of encoder and decoder, up to 20 per sentence, with nothing cached`, `Right. Real systems cache the encoder output and the decoder's keys and values (a KV cache).`],
    [`Dropout is still on`, `Inference runs with dropout off.`],
    [`Vectorization runs on the CPU`, `It's a small cost. The repeated forward passes dominate.`]
  ] },
{ id: "samples-lunch", route: "cell-samples", a: 2,
  q: `"Loro hanno pranzato assieme": model "they had lunch together", reference "They ate lunch together". How should error analysis classify it?`,
  opts: [
    [`Omission`, `Nothing is missing. Every part of the Italian is translated.`],
    [`Hallucination`, `Nothing is invented.`],
    [`A valid paraphrase that a single reference punishes, not a model error`, `Right. It's a case for multiple references.`],
    [`Wrong word sense`, `"Had lunch" is a correct sense of <i>pranzare</i>.`]
  ] },
{ id: "samples-perlui", route: "cell-samples", a: 3,
  q: `"Per lui finirla in un giorno sarebbe impossibile" → "to finish it in a day it would be impossible". What kind of error is this?`,
  opts: [
    [`A valid paraphrase`, `Meaning was lost: who would find it impossible?`],
    [`A reference error`, `The reference "For him to finish it in a day…" is correct.`],
    [`Hallucination`, `Nothing was added that isn't in the source.`],
    [`Omission: "per lui" (for him) was dropped`, `Right. A real error that BLEU and chrF both penalise.`]
  ] },
{ id: "subset-dedupe", route: "cell-subset", a: 0,
  q: `<code>drop_duplicates(subset="italian")</code> keeps what?`,
  opts: [
    [`The first English translation of each Italian sentence, discarding the others`, `Right. The discarded ones are valid alternative references (roadmap item 3).`],
    [`All translations, joined into one reference`, `It drops rows; it doesn't join them.`],
    [`The last translation of each sentence`, `<code>keep="first"</code> is the default.`],
    [`One random translation per sentence`, `It's deterministic: the first one.`]
  ] },
{ id: "subset-fixed", route: "cell-subset", a: 1,
  q: `Why score every model on one fixed, saved 5,000-sentence subset?`,
  opts: [
    [`sacreBLEU can't score more than 5,000 sentences`, `There's no such limit.`],
    [`Every model (Keras and PyTorch) is scored on identical inputs, and decoding was slow before batching`, `Right. The pretrained notebook reads the same CSV.`],
    [`A smaller subset gives higher BLEU`, `Subset size doesn't push BLEU in a particular direction.`],
    [`The full test set contains leaked sentences`, `The grouped test split has zero leakage.`]
  ] },
{ id: "batch-passes", route: "cell-batchdecode", a: 2,
  q: `Batched decoding translates 5,000 sentences in about 190 forward passes instead of up to 100,000. How?`,
  opts: [
    [`It uses beam search`, `It's the same greedy rule.`],
    [`It caches keys and values between steps`, `It still recomputes everything at each step. The gain is from batching.`],
    [`Each pass advances every sentence in a 500-sentence chunk by one word: 10 chunks × 19 steps`, `Right. One pass per position for a whole chunk, instead of one per word per sentence.`],
    [`It skips sentences once they reach [end]`, `Finished sentences keep generating ignored tokens. Skipping isn't where the speed comes from.`]
  ] },
{ id: "batch-check", route: "cell-batchdecode", a: 3,
  q: `Why does the cell compare batched output with <code>decode_sequence</code> on 20 sentences?`,
  opts: [
    [`To compute BLEU`, `Scoring happens in the next cell.`],
    [`To warm up the GPU`, `Warm-up isn't the point. The check compares outputs.`],
    [`To fine-tune the model`, `No training happens here.`],
    [`To prove the fast version gives the same translations before trusting it`, `Right. 20 of 20 matched. Writing an equivalence check is a good habit.`]
  ] },
{ id: "score-normalize", route: "cell-score", a: 0,
  q: `Why lowercase and strip punctuation from the references before scoring?`,
  opts: [
    [`Your model can't output case or punctuation, so otherwise it (and M2) would be scored on formatting rather than translation`, `Right. Both sides are normalized the same way for every model.`],
    [`sacreBLEU only accepts lowercase text`, `sacreBLEU handles any text.`],
    [`It removes [UNK] tokens`, `[UNK] is a model output and isn't affected by normalizing references.`],
    [`It makes the references shorter, which raises BLEU`, `The point is fairness, not a higher number.`]
  ] },
{ id: "score-chrf", route: "cell-score", a: 1,
  q: `Which metric gives partial credit for a near-miss like "played" vs "playing"?`,
  opts: [
    [`BLEU`, `BLEU matches whole words, so "played" ≠ "playing" scores nothing.`],
    [`chrF`, `Right. It matches character n-grams, so shared stems earn credit.`],
    [`Both`, `Only chrF works below the word level.`],
    [`Neither`, `chrF does, through character n-grams.`]
  ] },
{ id: "score-corpus", route: "cell-score", a: 2,
  q: `How is corpus BLEU computed?`,
  opts: [
    [`The average of the sentence BLEU scores`, `A common misconception. Averaging sentence scores gives a different (and noisier) number.`],
    [`The median sentence BLEU`, `No median is involved.`],
    [`n-gram counts are pooled over all sentences first, then combined into one score`, `Right. The same goes for chrF.`],
    [`The best sentence's BLEU`, `It uses every sentence.`]
  ] },

/* ---------- Concepts ---------- */
{ id: "c-seq2seq", route: "concept-seq2seq", a: 0,
  q: `Teacher forcing trains every target position in one forward pass. What makes that possible?`,
  opts: [
    [`The whole correct target is known up front, and the causal mask stops each position from seeing its own answer`, `Right. At inference each input is the model's previous output, so it has to go one step at a time.`],
    [`The decoder also generates all words in parallel at inference`, `Inference is one word per step.`],
    [`A large batch size`, `Batching is across sentences. Teacher forcing is about positions within a sentence.`],
    [`The encoder does the decoding`, `The encoder only reads the Italian.`]
  ] },
{ id: "c-tokenization", route: "concept-tokenization", a: 1,
  q: `Which tokenization splits a rare word like <i>parliamo</i> into known pieces (<i>parl + iamo</i>)?`,
  opts: [
    [`Word-level (yours)`, `Word-level keeps whole words, so a rare one becomes [UNK].`],
    [`Subword (BPE / SentencePiece), as M2 uses`, `Right. Frequent words stay whole, rare ones split, and there are effectively no unknown words.`],
    [`Character-level`, `Character-level has no unknowns either, but its pieces are single letters, and sequences get 5–6× longer.`],
    [`TextVectorization's default standardizer`, `That lowercases and strips punctuation. It doesn't split words.`]
  ] },
{ id: "c-positional", route: "concept-positional", a: 2,
  q: `Without any positional information, could your model tell "Tom ama Mary" from "Mary ama Tom"?`,
  opts: [
    [`Yes, attention compares words in order`, `Attention is permutation-invariant: it sees a set of vectors, not a sequence.`],
    [`Yes, if the vocabulary is large enough`, `Vocabulary size doesn't add order.`],
    [`No: each word would get the same output in both orders, so who loves whom is lost`, `Right. That's why position vectors are added to the embeddings.`],
    [`Only the decoder could, because of the causal mask`, `The causal mask limits what's visible, but the encoder reads the Italian with no causal mask.`]
  ] },
{ id: "c-attn-scale", route: "concept-attention", a: 3,
  q: `Why divide Q·Kᵀ by √d<sub>k</sub>?`,
  opts: [
    [`So the weights in each row sum to 1`, `That's what softmax does.`],
    [`To mask padding`, `Masking sets forbidden scores to −∞. Scaling is a separate step.`],
    [`To make attention faster`, `It's one division and doesn't change the speed.`],
    [`Dot products grow with vector width. Scaling keeps scores near unit variance, so softmax doesn't saturate and gradients don't vanish.`, `Right. For your 256-wide heads, that's ÷16.`]
  ] },
{ id: "c-attn-mask", route: "concept-attention", a: 0,
  q: `To mask a position, what is its score set to <i>before</i> the softmax?`,
  opts: [
    [`−∞, so softmax gives it weight 0`, `Right. e<sup>−∞</sup> = 0.`],
    [`0`, `A common mistake: e⁰ = 1, so a score of 0 still gets weight after softmax.`],
    [`1`, `That would give the position a normal, non-zero weight.`],
    [`NaN`, `NaN would poison the whole row.`]
  ] },
{ id: "c-mha", route: "concept-mha", a: 1,
  q: `In Vaswani et al.'s convention, with d<sub>model</sub> = 512 and 8 heads, each head is how wide?`,
  opts: [
    [`512`, `That's the Keras <code>key_dim=embed_dim</code> style your code uses (full width per head).`],
    [`64`, `Right. They split the width: 512 / 8 = 64, so all heads together cost about one full-width attention.`],
    [`4,096`, `That's 8 × 512, the opposite of splitting.`],
    [`8`, `8 is the number of heads.`]
  ] },
{ id: "c-masks", route: "concept-masks", a: 2,
  q: `Which mask should cross-attention use?`,
  opts: [
    [`Causal plus Italian padding`, `No causal part: the whole Italian sentence is known before translation starts.`],
    [`The English padding mask`, `The keys in cross-attention are Italian, so it's the Italian padding that must be hidden.`],
    [`Only the Italian (source) padding mask, applied to the keys`, `Right. That's exactly what M1c-1 ends up with.`],
    [`None`, `Without a mask, cross-attention attends to padding (that's M1b).`]
  ] },
{ id: "c-crossattn", route: "concept-crossattn", a: 3,
  q: `In cross-attention, where do the queries and the keys/values come from?`,
  opts: [
    [`Queries from the encoder, keys/values from the decoder`, `It's reversed: the English side asks, and the Italian side answers.`],
    [`All three from the encoder`, `That's encoder self-attention.`],
    [`All three from the decoder`, `That's decoder self-attention.`],
    [`Queries from the decoder (English so far), keys and values from the encoder (Italian)`, `Right. Each English position asks which Italian words matter for its next word.`]
  ] },
{ id: "c-residual", route: "concept-residual", a: 0,
  q: `Which arrangement does your code use?`,
  opts: [
    [`Post-LN: LayerNorm(x + Sublayer(x)), as in the 2017 paper`, `Right. With one block, post-LN vs pre-LN matters little.`],
    [`Pre-LN: x + Sublayer(LayerNorm(x))`, `That's what most modern models use. It trains more stably in deep stacks.`],
    [`No LayerNorm at all`, `There are LayerNorms after every sublayer.`],
    [`One LayerNorm at the very end only`, `Each sublayer has its own Add &amp; Norm.`]
  ] },
{ id: "c-training-sparse", route: "concept-training", a: 1,
  q: `What does "sparse" mean in sparse categorical cross-entropy?`,
  opts: [
    [`Most of the model's weights are zero`, `It's about the target format, not the weights.`],
    [`Targets are integer word ids, not one-hot vectors`, `Right. The loss is −log(probability of the correct id).`],
    [`Only some positions are scored`, `Padding is skipped through masking, which is a separate mechanism.`],
    [`It uses sparse matrices for speed`, `The name is about how targets are given.`]
  ] },
{ id: "c-training-ls", route: "concept-training", a: 2,
  q: `Which regularisation did the original Transformer use that your model doesn't?`,
  opts: [
    [`Dropout`, `Your model has dropout: 0.1 in the encoder and 0.5 before the output layer.`],
    [`Early stopping`, `You use EarlyStopping with patience 10.`],
    [`Label smoothing (0.1)`, `Right. It discourages overconfidence and usually improves BLEU.`],
    [`LayerNorm`, `You have LayerNorm after every sublayer.`]
  ] },
{ id: "c-decoding", route: "concept-decoding", a: 3,
  q: `What does beam search do that greedy decoding doesn't?`,
  opts: [
    [`Caches keys and values for earlier positions`, `That's a KV cache, a speed optimisation that works with either method.`],
    [`Samples words at random`, `That's sampling.`],
    [`Translates many sentences at once`, `That's batching.`],
    [`Keeps the k most probable partial translations at each step`, `Right. It can recover when the locally best word leads to a worse sentence.`]
  ] },
{ id: "c-metrics-bootstrap", route: "concept-metrics", a: 0,
  q: `Your paired-bootstrap p-values measure noise from…`,
  opts: [
    [`…which test sentences were sampled, not variation between training runs`, `Right. Seeds need separate runs (roadmap item 1).`],
    [`…both test sampling and training seeds`, `The bootstrap only resamples sentences. It never retrains.`],
    [`…training seeds only`, `No retraining happens during the bootstrap.`],
    [`…tokenization choices`, `Tokenization is fixed during scoring.`]
  ] },
{ id: "c-metrics-chrf2", route: "concept-metrics", a: 1,
  q: `What does the "2" in chrF2 mean?`,
  opts: [
    [`Character bigrams only`, `chrF uses character n-grams up to 6.`],
    [`β = 2: recall counts twice as much as precision`, `Right. It's sacreBLEU's default.`],
    [`Two references per sentence`, `The number of references is separate.`],
    [`Version 2 of the metric`, `It's the β parameter of the F-score.`]
  ] },
{ id: "c-leakage-near", route: "concept-leakage", a: 2,
  q: `Which second-order leak can remain in your grouped split?`,
  opts: [
    [`Building the vocabulary on the training split`, `That's the correct way to avoid leakage.`],
    [`Using validation loss for early stopping`, `That's what validation is for.`],
    [`Near-duplicates like "Ciao!" and "Ciao." count as different groups, though they're identical after cleaning`, `Right. Grouping by the cleaned string would close it.`],
    [`The fixed random seed`, `A seed makes the split repeatable. It doesn't leak anything.`]
  ] },
{ id: "c-leakage-m2", route: "concept-leakage", a: 3,
  q: `Why might M2 be <i>favoured</i> on your test set?`,
  opts: [
    [`M2 was fine-tuned on your training split`, `M2 was used as-is, without fine-tuning.`],
    [`M2 uses beam search`, `It was run with greedy decoding (<code>num_beams=1</code>) for a fair comparison.`],
    [`The test set is lowercased`, `Normalization was applied to every model equally.`],
    [`OPUS, M2's training data, includes Tatoeba, so M2 may have seen your test sentences (contamination)`, `Right. And M1b still scored higher.`]
  ] }
];
