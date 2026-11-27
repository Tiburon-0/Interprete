window.NB_CELLS = [
 {
  "id": "config",
  "first": "class Config:",
  "code": "class Config:\n    vocab_size = 15000 # vocab size, i.e. words retained by each TextVectorization layer\n    sequence_length = 20 # sentence length, i.e. fixed number of tokens\n    batch_size = 512 # number of sentence pairs per gradient step\n    validation_split = 0.15 # 15% for validation set\n    test_split = 0.15 # 15% for test set\n    embed_dim = 256 # length of vector representing each token x width of the model\n    latent_dim = 256 # size of the feed-forward layer\n    num_heads = 4 # number of attention heads running in parallel\n    epochs = 30 # training passes\n    is_training = False # if False, weights are retained (short model run); else, new weights learned\n    seed = 415 # reproducibility\n    run_name = \"m1c1\" # names the output files so M1b's files are not overwritten\n\nconfig = Config()",
  "output": ""
 },
 {
  "id": "setup",
  "first": "# data handling",
  "code": "# data handling\nimport pandas as pd \nimport pathlib\nimport csv\nimport random \nimport string \nimport re \nimport numpy as np\nimport matplotlib.pyplot as plt\nimport time\n\n# dl pertinents\nimport tensorflow as tf\nfrom tensorflow import keras \nfrom tensorflow.keras import layers\nfrom tensorflow.keras.layers import TextVectorization\nimport sklearn\nfrom sklearn.model_selection import GroupShuffleSplit\n\n# memory growth\ngpus = tf.config.list_physical_devices('GPU')\nif gpus:\n    tf.config.experimental.set_memory_growth(gpus[0], True) # manage VRAM responsibly\nprint(\"GPUs:\", gpus)\n\ntf.keras.utils.set_random_seed(config.seed)\n\nprint(f\"Tensorflow Version: {tf.__version__}\")",
  "output": "GPUs: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]\nTensorflow Version: 2.21.0"
 },
 {
  "id": "load",
  "first": "raw = pd.read_csv(",
  "code": "raw = pd.read_csv(\n    \"italian-english-mt/data/raw/ita-eng/ita.txt\", # relative path\n    sep=\"\\t\", # columns separated by tabs\n    header=None, # no header row in dataset\n    names=[\"english\", \"italian\", \"attribution\"],\n    quoting=csv.QUOTE_NONE, # treat double quotes (\") as normal text, rather than as field quoting | EXAMPLE: \"Look,\" she said.\t\"Guarda.\", disse.\n    encoding=\"utf-8\" # maintains integrity of the accented vowels\n)\n\ndata = raw[[\"italian\", \"english\"]].copy() # source first, target second\ndata[\"english\"] = data[\"english\"].apply(lambda item: \"[start] \" + item + \" [end]\") # markers go on the TARGET now; Greedy decoding",
  "output": ""
 },
 {
  "id": "head",
  "first": "data.head()",
  "code": "data.head() # data confirmation",
  "output": "italian             english\n0     Ciao!   [start] Hi. [end]\n1     Ciao.   [start] Hi. [end]\n2    Corri!  [start] Run! [end]\n3    Corra!  [start] Run! [end]\n4  Correte!  [start] Run! [end]"
 },
 {
  "id": "explore",
  "first": "print(\"Sentence pairs:\"",
  "code": "print(\"Sentence pairs:\", len(data))\nprint(\"Unique Italian sentences:\", data[\"italian\"].nunique())\nprint(\"Pairs that repeat an Italian sentence:\", len(data) - data[\"italian\"].nunique())\nprint(\"Empty cells:\", data.isna().sum().sum())\nprint(\"Exact duplicate pairs:\", data.duplicated().sum())",
  "output": "Sentence pairs: 403478\nUnique Italian sentences: 374937\nPairs that repeat an Italian sentence: 28541\nEmpty cells: 0\nExact duplicate pairs: 0"
 },
 {
  "id": "lengths",
  "first": "def clean(sentence):",
  "code": "def clean(sentence):\n    '''Lowercases and removes punctuation, similar to TextVectorization'''\n\n    sentence = sentence.lower()\n    for ch in string.punctuation:\n        sentence = sentence.replace(ch, \"\")\n    return sentence\n\nitalian_lengths = data[\"italian\"].apply(lambda s: len(clean(s).split()))\nenglish_lengths = data[\"english\"].apply(lambda s: len(clean(s).split()))  # includes [start] and [end]\n\npercentiles = [0.50, 0.90, 0.95, 0.99]\nprint(pd.DataFrame({\"Italian\": italian_lengths.quantile(percentiles),\n                    \"English (with markers)\": english_lengths.quantile(percentiles)}))\nprint(f\"Italian sentences longer than 20 tokens: {(italian_lengths > 20).mean():.2%}\")\nprint(f\"English sentences longer than 20 tokens: {(english_lengths > 20).mean():.2%}\")\n\nplt.figure(figsize=(9, 4))\nplt.hist([italian_lengths, english_lengths], bins=range(0, 31), label=[\"Italian\", \"English (with markers)\"])\nplt.axvline(20, color=\"black\", linestyle=\"--\", label=\"sequence_length = 20\")\nplt.xlabel(\"Tokens per sentence\"); plt.ylabel(\"Sentences\"); plt.legend()\nplt.savefig(\"italian-english-mt/figures/sentence_lengths.png\", dpi=150, bbox_inches=\"tight\")",
  "output": "Italian  English (with markers)\n0.50      5.0                     7.0\n0.90      8.0                    10.0\n0.95      9.0                    11.0\n0.99     12.0                    14.0\nItalian sentences longer than 20 tokens: 0.11%\nEnglish sentences longer than 20 tokens: 0.12%\n[figure]"
 },
 {
  "id": "vocab",
  "first": "from collections import Counter",
  "code": "from collections import Counter\n\nitalian_words = Counter()\nfor sentence in data[\"italian\"]:\n    italian_words.update(clean(sentence).split())\n\ntotal_words = sum(italian_words.values())\nprint(\"Distinct Italian words:\", len(italian_words))\nfor size in [10000, 15000, 16000, 20000]:\n    covered = sum(count for word, count in italian_words.most_common(size))\n    print(f\"Top {size:,} words cover {covered / total_words:.2%} of all Italian words\")\nprint(\"Most common Italian words:\", italian_words.most_common(5))",
  "output": "Distinct Italian words: 30227\nTop 10,000 words cover 97.61% of all Italian words\nTop 15,000 words cover 98.82% of all Italian words\nTop 16,000 words cover 98.97% of all Italian words\nTop 20,000 words cover 99.42% of all Italian words\nMost common Italian words: [('tom', 100188), ('non', 72816), ('è', 60026), ('di', 51768), ('a', 49567)]"
 },
 {
  "id": "leak",
  "first": "from sklearn.model_selection import train_test_split",
  "code": "from sklearn.model_selection import train_test_split\n\nnaive_train, naive_temp = train_test_split(data, test_size=0.30, random_state=config.seed)\nnaive_valid, naive_test = train_test_split(naive_temp, test_size=0.50, random_state=config.seed)\n\nleaked = naive_test[\"italian\"].isin(set(naive_train[\"italian\"]))\nprint(f\"Test pairs whose Italian sentence is also in training: {leaked.sum():,} ({leaked.mean():.2%})\")",
  "output": "Test pairs whose Italian sentence is also in training: 5,904 (9.76%)"
 },
 {
  "id": "split",
  "first": "# SPLIT CELL",
  "code": "# SPLIT CELL\n\nholdout = config.validation_split + config.test_split # 0.30 held out in total\n                                                                              \n# Step 1: 70% train / 30% held out, grouped so each Italian sentence stays in one split\ngss = GroupShuffleSplit(n_splits=1, test_size=holdout, random_state=config.seed)\ntrain_idx, temp_idx = next(gss.split(data, groups=data[\"italian\"]))\ntrain, temp = data.iloc[train_idx], data.iloc[temp_idx]\n\n# Step 2: halve the 30% -> 15% valid / 15% test (still grouped)\ngss2 = GroupShuffleSplit(n_splits=1, test_size=config.test_split / holdout, random_state=config.seed)\nvalid_idx, test_idx = next(gss2.split(temp, groups=temp[\"italian\"]))\nvalid, test = temp.iloc[valid_idx], temp.iloc[test_idx]\n\n# Leakage check: both lines should print 0\ntrain_italian = set(train[\"italian\"])\nprint(\"valid Italian also in train:\", valid[\"italian\"].isin(train_italian).sum())\nprint(\"test Italian also in train:\", test[\"italian\"].isin(train_italian).sum())\n\ntrain.shape, valid.shape, test.shape",
  "output": "valid Italian also in train: 0\ntest Italian also in train: 0\n((282444, 2), (60504, 2), (60530, 2))"
 },
 {
  "id": "vectorize",
  "first": "# VECTORIZATION CELL",
  "code": "# VECTORIZATION CELL\n\nstrip_chars = string.punctuation\nstrip_chars = strip_chars.replace(\"[\", \"\").replace(\"]\", \"\") # keep [ ] so [start]/[end] survive\nprint(strip_chars)\n\ndef english_standardize(input_string):\n    lowercase = tf.strings.lower(input_string)\n    return tf.strings.regex_replace(lowercase, \"[%s]\" % re.escape(strip_chars), \"\")\n\nenglish_vectorization = TextVectorization( # TARGET: custom standardize, +1 length\n    max_tokens = config.vocab_size,\n    output_mode=\"int\",\n    output_sequence_length=config.sequence_length + 1,\n    standardize=english_standardize\n)\n\nitalian_vectorization = TextVectorization( # SOURCE: default standardize\n    max_tokens=config.vocab_size,\n    output_mode=\"int\",\n    output_sequence_length=config.sequence_length\n)\n\nenglish_vectorization.adapt(list(train[\"english\"])) # train only: no peeking at valid/test words\nitalian_vectorization.adapt(list(train[\"italian\"]))\n\neng_vocab = english_vectorization.get_vocabulary()\nita_vocab = italian_vectorization.get_vocabulary()\n\nprint(\" '[start]' in English vocab:\", \"[start]\" in eng_vocab, \"| '[end]' in English vocab:\", \"[end]\" in eng_vocab)\nprint(\"English vocab size:\", len(eng_vocab), \"| Italian vocab size:\", len(ita_vocab))\nprint(\"English vocab[:8]\", eng_vocab[:8])\nprint(\"Italian vocab[:8]:\", ita_vocab[:8])",
  "output": "!\"#$%&'()*+,-./:;<=>?@\\^_`{|}~\n'[start]' in English vocab: True | '[end]' in English vocab: True\nEnglish vocab size: 13760 | Italian vocab size: 15000\nEnglish vocab[:8] ['', '[UNK]', np.str_('[start]'), np.str_('[end]'), np.str_('you'), np.str_('tom'), np.str_('i'), np.str_('to')]\nItalian vocab[:8]: ['', '[UNK]', np.str_('tom'), np.str_('non'), np.str_('di'), np.str_('a'), np.str_('è'), np.str_('che')]"
 },
 {
  "id": "dataset",
  "first": "# MAKE DATASET CELL",
  "code": "# MAKE DATASET CELL\n\ndef preprocess(italian, english):\n    italian = italian_vectorization(italian)\n    english = english_vectorization(english)\n    return ({\"encoder_inputs\": italian, \"decoder_inputs\": english[:, :-1]}, english[:, 1:])\n\ndef make_dataset(df, batch_size, mode):\n    dataset = tf.data.Dataset.from_tensor_slices((list(df[\"italian\"]), list(df[\"english\"])))\n    dataset = dataset.cache() # store the raw pairs once\n    if mode == \"train\":\n        dataset = dataset.shuffle(len(df)) # full shuffle, new order every epoch\n    dataset = dataset.batch(batch_size)\n    dataset = dataset.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)\n    # dataset = dataset.prefetch(tf.data.AUTOTUNE).cache()\n    return dataset.prefetch(tf.data.AUTOTUNE)",
  "output": ""
 },
 {
  "id": "dscheck",
  "first": "train_ds = make_dataset(",
  "code": "train_ds = make_dataset(train, batch_size=config.batch_size, mode=\"train\")\nvalid_ds = make_dataset(valid, batch_size=config.batch_size, mode=\"valid\")\ntest_ds = make_dataset(test, config.batch_size, \"test\")\n\ninputs, targets = next(iter(train_ds))\nprint(\"shapes:\", inputs[\"encoder_inputs\"].shape, inputs[\"decoder_inputs\"].shape, targets.shape)\n\ndef to_words(ids, vocab):\n    return [vocab[i] for i in ids if i != 0] #drop padding (index 0)\n\nprint(\"encoder_inputs[0]:\", to_words(inputs[\"encoder_inputs\"][0].numpy(), ita_vocab))\nprint(\"decoder_inputs[0]:\", to_words(inputs[\"decoder_inputs\"][0].numpy(), eng_vocab))\nprint(\"targets[0]:       \", to_words(targets[0].numpy(), eng_vocab))",
  "output": "shapes: (512, 20) (512, 20) (512, 20)\nencoder_inputs[0]: [np.str_('se'), np.str_('qualcosa'), np.str_('va'), np.str_('storto'), np.str_('chiama'), np.str_('tom')]\ndecoder_inputs[0]: [np.str_('[start]'), np.str_('if'), np.str_('something'), np.str_('goes'), np.str_('wrong'), np.str_('call'), np.str_('tom'), np.str_('[end]')]\ntargets[0]:        [np.str_('if'), np.str_('something'), np.str_('goes'), np.str_('wrong'), np.str_('call'), np.str_('tom'), np.str_('[end]')]"
 },
 {
  "id": "batchprint",
  "first": "for batch in train_ds.take(1):",
  "code": "for batch in train_ds.take(1):\n    print(batch)",
  "output": "({'encoder_inputs': <tf.Tensor: shape=(512, 20), dtype=int64, numpy=\narray([[ 224, 3646,    0, ...,    0,    0,    0],\n       [ 429,   14,   22, ...,    0,    0,    0],\n       [  15,  421, 3136, ...,    0,    0,    0],\n       ...,\n       [  58,   47,  360, ...,    0,    0,    0],\n       [1108,    7,   37, ...,    0,    0,    0],\n       [  30,   13, 8694, ...,    0,    0,    0]], shape=(512, 20))>, 'decoder_inputs': <tf.Tensor: shape=(512, 20), dtype=int64, numpy=\narray([[  2,  91,  23, ...,   0,   0,   0],\n       [  2, 724,  27, ...,   0,   0,   0],\n       [  2,  12,  52, ...,   0,   0,   0],\n       ...,\n       [  2,  23,   4, ...,   0,   0,   0],\n       [  2, 112, 153, ...,   0,   0,   0],\n       [  2,  55, 581, ...,   0,   0,   0]], shape=(512, 20))>}, <tf.Tensor: shape=(512, 20), dtype=int64, numpy=\narray([[ 91,  23,   4, ...,   0,   0,   0],\n       [724,  27,   8, ...,   0,   0,   0]\n…"
 },
 {
  "id": "encoder",
  "first": "class TransformerEncoder",
  "code": "class TransformerEncoder(layers.Layer):\n    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):\n        super(TransformerEncoder, self).__init__(**kwargs)\n        self.att = keras.layers.MultiHeadAttention(\n            num_heads=num_heads, key_dim=embed_dim\n        )\n        self.ffn = keras.Sequential(\n            [\n                keras.layers.Dense(ff_dim, activation=\"relu\"),\n                keras.layers.Dense(embed_dim)\n            ]\n        )\n        self.layernorm1 = keras.layers.LayerNormalization(epsilon=1e-6)\n        self.layernorm_2 = keras.layers.LayerNormalization(epsilon=1e-6)\n        self.dropout1 = keras.layers.Dropout(rate)\n        self.dropout2 = keras.layers.Dropout(rate)\n        self.supports_masking = True # M1c-1: pass the Italian padding mask on to cross-attention\n\n    def call(self, inputs, training=False):\n        attn_output = self.att(inputs, inputs)\n        attn_output = self.dropout1(attn_output, training=training)\n        out1 = self.layernorm1(inputs + attn_output)\n        ffn_output = self.ffn(out1)\n        ffn_output = self.dropout2(ffn_output, training=training)\n        return self.layernorm_2(out1 + ffn_output)",
  "output": ""
 },
 {
  "id": "posemb",
  "first": "class PositionalEmbedding",
  "code": "class PositionalEmbedding(layers.Layer): \n    def __init__(self, sequence_length, vocab_size, embed_dim, **kwargs):\n        super(PositionalEmbedding, self).__init__(**kwargs)\n        self.token_embeddings = layers.Embedding(\n            input_dim=vocab_size,\n            output_dim=embed_dim,\n            mask_zero=True\n        )\n        self.position_embeddings = layers.Embedding(\n            input_dim=sequence_length,\n            output_dim=embed_dim,\n            mask_zero=True\n        )\n        self.sequence_length = sequence_length\n        self.vocab_size = vocab_size\n        self.embed_dim = embed_dim\n\n    def call(self, inputs):\n        length = tf.shape(inputs)[-1]\n        positions = tf.range(start=0, limit=length, delta=1)\n        embedded_tokens = self.token_embeddings(inputs)\n        embedded_positions = self.position_embeddings(positions)\n        return embedded_tokens + embedded_positions\n\n    def compute_mask(self, inputs, mask=None):\n        return keras.ops.not_equal(inputs, 0) # changed from tf.math.not_equal (keras.ops can accept placeholders)",
  "output": ""
 },
 {
  "id": "decoder",
  "first": "class TransformerDecoder",
  "code": "class TransformerDecoder(layers.Layer):\n    def __init__(self, embed_dim, latent_dim, num_heads, **kwargs):\n        super(TransformerDecoder, self).__init__(**kwargs)\n        self.embed_dim = embed_dim\n        self.latent_dim = latent_dim\n        self.num_heads = num_heads\n        self.attention_1 = layers.MultiHeadAttention(\n            num_heads=num_heads,\n            key_dim=embed_dim\n        )\n        self.attention_2 = layers.MultiHeadAttention(\n            num_heads=num_heads,\n            key_dim=embed_dim\n        )\n        self.dense_proj = keras.Sequential([\n            layers.Dense(latent_dim, activation=\"relu\"),\n            layers.Dense(embed_dim),\n        ])\n        self.layernorm_1 = layers.LayerNormalization()\n        self.layernorm_2 = layers.LayerNormalization()\n        self.layernorm_3 = layers.LayerNormalization()\n        self.supports_masking = True\n\n    def call(self, inputs, encoder_outputs, mask = None):\n        causal_mask = self.get_causal_attention_mask(inputs)\n        if mask is not None:\n            padding_mask = tf.cast(mask[:, tf.newaxis, :], dtype=\"int32\")\n            padding_mask = tf.minimum(padding_mask, causal_mask)\n        else:\n            padding_mask = None\n        attention_output1 = self.attention_1(\n            query=inputs,\n            value=inputs,\n            key=inputs,\n            attention_mask=causal_mask\n        )\n\n        out_1 = self.layernorm_1(inputs + attention_output1)\n\n        attention_output_2 = self.attention_2(\n            query=out_1,\n            value=encoder_outputs,\n            key=encoder_outputs,\n            attention_mask=padding_mask\n        )\n\n        out_2 = self.layernorm_2(out_1 + attention_output_2)\n\n        proj_output = self.dense_proj(out_2)\n        out = self.layernorm_3(out_2 + proj_output)\n\n        return out\n\n    def get_causal_attention_mask(self, inputs):\n        input_shape = tf.shape(inputs)\n        batch_size, sequence_length = input_shape[0], input_shape[1]\n        i = tf.range(sequence_length)[:, tf.newaxis]\n        j = tf.range(sequence_length)\n        mask = tf.cast( i >= j, dtype=\"int32\")\n        mask = tf.reshape(mask, (1, input_shape[1], input_shape[1]))\n        mult = tf.concat(\n            [tf.expand_dims(batch_size, -1), tf.constant([1, 1], dtype=tf.int32)],\n            axis=0\n        )\n        return tf.tile(mask, mult)",
  "output": ""
 },
 {
  "id": "model",
  "first": "def edit_distance",
  "code": "def edit_distance(y_true, y_pred):\n    y_true = tf.cast(y_true, tf.int32)\n    y_pred = tf.argmax(y_pred, axis=-1, output_type=y_true.dtype)\n    y_true_tensor = tf.sparse.from_dense(\n        y_true\n    )\n    y_pred_tensor = tf.sparse.from_dense(\n        y_pred\n    )\n\n    metric = 1 - tf.edit_distance(y_true_tensor, y_pred_tensor, normalize=True)\n    return metric\n\ndef get_transformer(config):\n    encoder_inputs = keras.Input(shape=(None,), dtype=\"int64\", name=\"encoder_inputs\")\n    x = PositionalEmbedding(config.sequence_length, config.vocab_size, config.embed_dim)(encoder_inputs)\n    encoder_outputs = TransformerEncoder(config.embed_dim, config.num_heads, config.latent_dim)(x)\n    encoder = keras.Model(encoder_inputs, encoder_outputs)\n\n    decoder_inputs = keras.Input(shape=(None,), dtype=\"int64\", name=\"decoder_inputs\")\n    encoded_seq_inputs = keras.Input(shape=(None, config. embed_dim), name=\"decoder_state_inputs\")\n    x = PositionalEmbedding(config.sequence_length, config.vocab_size, config.embed_dim)(decoder_inputs)\n    x = TransformerDecoder(config.embed_dim, config.latent_dim, config.num_heads)(x, encoded_seq_inputs)\n    x = layers.Dropout(0.5)(x)\n    decoder_outputs = layers.Dense(config.vocab_size, activation=\"softmax\")(x)\n    decoder = keras.Model([decoder_inputs, encoded_seq_inputs], decoder_outputs)\n\n    decoder_outputs = decoder([decoder_inputs, encoder_outputs])\n    transformer = keras.Model(\n        [encoder_inputs, decoder_inputs], decoder_outputs, name=\"transformer\"\n    )\n    transformer.compile(\n        \"adam\", loss=\"sparse_categorical_crossentropy\", metrics=[\"accuracy\"]\n    )\n    return transformer\n\ntransformer = get_transformer(config)\ntransformer.summary()\nkeras.utils.plot_model(transformer, show_shapes=True)",
  "output": "Total params: 14,966,680 (57.09 MB)\nTrainable params: 14,966,680 (57.09 MB)\nNon-trainable params: 0 (0.00 B)\n[figure]"
 },
 {
  "id": "train",
  "first": "class EpochTimer",
  "code": "class EpochTimer(keras.callbacks.Callback):\n    def on_epoch_begin(self, epoch, logs = None):\n        self.t0 = time.perf_counter() # stopwatch unaffected by system clock changes\n    def on_epoch_end(self, epoch, logs = None):\n        logs[\"epoch_seconds\"] = round(time.perf_counter() - self.t0, 1)     \n\nckpt_path = f\"italian-english-mt/results/{config.run_name}.weights.h5\"\nlog_path = f\"italian-english-mt/results/{config.run_name}_history.csv\"\n\nif config.is_training:\n    checkpoints = tf.keras.callbacks.ModelCheckpoint(\n        ckpt_path,\n        monitor=\"val_loss\",\n        mode=\"min\",\n        save_best_only=True,\n        save_weights_only=True\n    )\n    early_stop = tf.keras.callbacks.EarlyStopping(\n        patience=10,\n        monitor=\"val_loss\",\n        mode=\"min\",\n        restore_best_weights=True\n    )\n    csv_log = keras.callbacks.CSVLogger(log_path) # one row per epoch; survives kernel crash\n\n    start = time.perf_counter()\n    history = transformer.fit(\n        train_ds, epochs=config.epochs, validation_data=valid_ds, \n        callbacks=[EpochTimer(), checkpoints, early_stop, csv_log])\n    print(f\"Training time: {(time.perf_counter() - start) / 60:.1f} min\")\ntransformer.load_weights(ckpt_path)",
  "output": ""
 },
 {
  "id": "curves",
  "first": "hist = pd.read_csv(log_path)",
  "code": "hist = pd.read_csv(log_path)\nfig, ax = plt.subplots(1, 2, figsize=(11, 4))\nfor col, title, a in [(\"loss\", \"Loss\", ax[0]), (\"accuracy\", \"Token accuracy (masked)\", ax[1])]:\n    a.plot(hist[\"epoch\"] + 1, hist[col], label=\"train\")\n    a.plot(hist[\"epoch\"] + 1, hist[\"val_\" + col], label=\"validation\")\n    a.set(title=title, xlabel=\"epoch\"); a.legend()\nfig.savefig(f\"italian-english-mt/figures/{config.run_name}_curves.png\", dpi=150, bbox_inches=\"tight\")",
  "output": "[figure]"
 },
 {
  "id": "evaluate",
  "first": "transformer.evaluate(valid_ds)",
  "code": "transformer.evaluate(valid_ds)",
  "output": "[0.42463502287864685, 0.90919429063797]"
 },
 {
  "id": "decode",
  "first": "english_vocab = english_vectorization.get_vocabulary()",
  "code": "english_vocab = english_vectorization.get_vocabulary()\nenglish_index_lookup = dict(zip(range(len(english_vocab)), english_vocab))\n\ndef remove_start_and_end_token(sentence):\n    return sentence.replace(\"[start] \", \"\").replace(\" [end]\", \"\")\n\ndef decode_sequence(transformer, input_sequence):\n    tokenized_input_sentence = italian_vectorization([input_sequence])\n    decoded_sentence = \"[start]\"\n    for i in range(config.sequence_length):\n        tokenized_target_sentence = english_vectorization([decoded_sentence])[:, :-1]\n        predictions = transformer([tokenized_input_sentence, tokenized_target_sentence])\n\n        sampled_token_index = np.argmax(predictions[0, i, :])\n        sampled_token = english_index_lookup[sampled_token_index]\n        decoded_sentence += \" \" + sampled_token\n\n        if sampled_token == \"[end]\":\n            break\n    return remove_start_and_end_token(decoded_sentence)",
  "output": ""
 },
 {
  "id": "samples",
  "first": "rng = np.random.default_rng(config.seed)",
  "code": "rng = np.random.default_rng(config.seed)\nfor i in rng.choice(len(test), 20, replace=False):\n    item = test.iloc[i]\n    print(\"Italian:\", item[\"italian\"])\n    print(\"Reference:\", remove_start_and_end_token(item[\"english\"]))    \n    print(\"Model:\", decode_sequence(transformer, item[\"italian\"]))\n    print()",
  "output": "Italian: Hai finito di lavare i piatti?\nReference: Have you finished washing the dishes?\nModel: have you finished washing the dishes\n\nItalian: Per favore, dicci della tua famiglia.\nReference: Please tell us about your family.\nModel: please tell us about your family\n\nItalian: Ci siamo veramente divertite molto.\nReference: We really had a lot of fun.\nModel: we really had a lot of fun\n\nItalian: Sei barbaro.\nReference: You're barbaric.\nModel: youre barbaric\n\nItalian: I due fratelli morirono.\nReference: The two brothers died.\nModel: the two brothers died\n\nItalian: Per favore, dimmi che è una barzelletta.\nReference: Please tell me it's a joke.\nModel: please tell me its a joke\n\nItalian: Quanti ne hai presi?\nReference: How many did you get?\nModel: how many did you get\n\nItalian: Per lui finirla in un giorno sarebbe impossibile.\nReference: For him to finish it in a day would be impossible.\nModel: to finish it in a day it would be impossible\n\nItalian: Quando arriveremo?\nReference: When will we arrive?\nModel: when will we arrive\n\nItalian: Pensavo che non avevo nulla da perdere.\nReference: I thought I had nothing to lose.\nModel: i thought i had nothing to lose\n\nItalian: Ha chiesto pietà al giudice.\nReference: He pleaded with the judge for mercy.\nModel: he pleaded with the judge for mercy\n\nItalian: Vi piace la pizza vegetariana?\nReference: Do you like vegetarian pizza?\nModel: do you like vegetarian pizza\n\nItalian: Studia il prossimo capitolo.\nReference: Study the next chapter.\nModel: study the next chapter\n\nItalian: Loro hanno pranzato assieme.\nReference: They ate lunch together.\nModel: they had lunch together\n\nItalian: Do sempre qualcosa ai mendicanti.\nReference: I always give something to the beggars.\nModel: i always give something to the beggars\n\nItalian: Grazie per essere venuta a trovarmi.\nReference: Thank you very much for coming to see me.\nModel: thank you for coming to see me\n\nItalian: Nessuno capì.\nReference: No one understood.\nModel: no one understood\n\nItalian: Tom non vuole fare niente di nuovo.\nReference: Tom doesn't want to do anything new.\nModel: tom doesnt want to do anything new\n\nItalian: Vado a scuola in autobus e in treno.\nReference: I go to school by bus and train.\nModel: i go to school by bus and train\n\nItalian: Sapete com'è capitato?\nReference: Do you know how it happened?\nModel: do you know how it happened"
 },
 {
  "id": "subset",
  "first": "# a fixed set of test sentences",
  "code": "# a fixed set of test sentences\n# Pick 5,000 test sentences tos core every model on (one row per Italian sentence)\n\ntest_unique = test.drop_duplicates(subset=\"italian\")\ntest_subset = test_unique.sample(n=5000, random_state=config.seed)\ntest_subset.to_csv(\"italian-english-mt/results/test_subset.csv\", index=False)\n\nitalian_list = list(test_subset[\"italian\"])\nprint(test_subset.shape)",
  "output": "(5000, 2)"
 },
 {
  "id": "batchdecode",
  "first": "# translate many sentences simultaneously",
  "code": "# translate many sentences simultaneously\n\nstart_id = eng_vocab.index(\"[start]\")\nend_id = eng_vocab.index(\"[end]\")\n\ndef translate_batch(italian_sentences):\n    # Turn the Italian sentences into token IDs\n    source = italian_vectorization(italian_sentences).numpy()\n\n    # Every English sentence starts as [start] followed by padding\n    target = np.zeros((len(italian_sentences), config.sequence_length), dtype=\"int64\")\n    target[:, 0] = start_id\n\n    # Add one word per step, for every sentence at the same time\n    for i in range(config.sequence_length - 1):\n        predictions = transformer([source, target], training=False)\n        next_ids = tf.argmax(predictions[:, i, :], axis=-1).numpy()\n        target[:, i + 1] = next_ids\n\n    # Turn the IDs back into words, stopping at [end]\n    sentences = []\n    for row in target:\n        words = []\n        for token_id in row [1:]:\n            if token_id == end_id or token_id == 0:\n                break\n            words.append(eng_vocab[token_id])\n        sentences.append(\" \".join(words))\n    return sentences\n\ndef translate_all(italian_sentences, batch_size=500):\n    # Split the list into batches so the GPU doesn't run out of memory\n    translations = []\n    for start in range(0, len(italian_sentences), batch_size):\n        translations += translate_batch(italian_sentences[start:start + batch_size])\n    return translations\n\n# Check: Ensures batch verison matches decode_sequence exactly\nsample = italian_list[:20]\none_at_a_time = [decode_sequence(transformer, s) for s in sample]\nbatched = translate_batch(sample)\nprint(\"Matching translations:\", sum(a == b for a, b in zip(one_at_a_time, batched)), \"out of 20\")",
  "output": "Matching translations: 20 out of 20"
 },
 {
  "id": "score",
  "first": "import sacrebleu",
  "code": "import sacrebleu\n\ndef normalize(sentence):\n    # Same cleanup the model's output has: no markers, lowercase, no punctuation\n    sentence = remove_start_and_end_token(sentence).lower()\n    for ch in string.punctuation:\n        sentence = sentence.replace(ch, \"\")\n    return \" \".join(sentence.split())\n\nreference_list = [normalize(s) for s in test_subset[\"english\"]]\n\nstart_time = time.perf_counter()\nm1b_translations = translate_all(italian_list)\nprint(f\"Translated {len(m1b_translations)} sentences in {time.perf_counter() - start_time:.1f} s\")\n\nchrf = sacrebleu.corpus_chrf(m1b_translations, [reference_list]).score\nbleu = sacrebleu.corpus_bleu(m1b_translations, [reference_list]).score\nprint(f\"{config.run_name} chrF: {chrf:.1f} | BLEU: {bleu:.1f}\")\n\ntest_subset.assign(translation=m1b_translations).to_csv(f\"italian-english-mt/results/{config.run_name}_test_outputs.csv\", index=False)",
  "output": "Translated 5000 sentences in 14.3 s\nm1c1 chrF: 83.1 | BLEU: 74.7"
 }
];
